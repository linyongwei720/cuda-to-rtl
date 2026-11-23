"""SSA/affine-checked packed matrix programs with one dynamic GPU K loop."""
from dataclasses import dataclass,field,replace
import math
import re

from .triton_matrix import Tensor,MatrixConverter,tensor_type


@dataclass
class TileValue(Tensor):
    coeffs: dict=field(default_factory=dict)
    accumulator: bool=False


class TiledMatrixConverter(MatrixConverter):
    def __init__(self,graph,data_words,error_type):
        super().__init__(graph,data_words,error_type)
        self.phase='outer';self.capacity=None;self.loop_count=0;self.loop_acc=None
        self.used={}
        def uses(ops):
            for op in ops:
                for value in op['inputs']:self.used[value]=self.used.get(value,0)+1
                if 'body' in op:uses(op['body'])
        uses(graph['operations'])
        self.b.lines.append('entry:')

    def access(self,pointer,access):
        start,item_bytes,count=super().access(pointer,access)
        if start!=0:self.fail('packed program tiles require zero local offset')
        coeffs={key:value for key,value in pointer.coeffs.items() if value}
        if pointer.dtype=='!tt.ptr<i8>':
            if self.phase!='body' or pointer.shape not in ((16,32),(32,8)) or access!='read':
                self.fail('INT8 packed loads must occur inside the K loop')
            tile_bytes=512 if pointer.shape==(16,32) else 256
            if coeffs.get('iv')!=tile_bytes or set(coeffs)!={'pid','iv'}:
                self.fail('matrix K addresses require pid slab + induction tile')
            capacity=coeffs['pid']//tile_bytes
            if capacity<=0 or capacity&(capacity-1) or coeffs['pid']!=capacity*tile_bytes:
                self.fail('matrix K capacity must be a power of two')
            if self.capacity is not None and self.capacity!=capacity:self.fail('A/B K capacities differ')
            self.capacity=capacity
            stride=capacity*tile_bytes
        else:
            if self.phase!='outer' or pointer.shape!=(16,8) or coeffs!={'pid':128}:
                self.fail('C/D addresses require one row-major tile per program')
            stride=512
        if stride>self.data_words*4:self.fail('matrix program stride exceeds device memory')
        param=self.params[pointer.parameter]
        if param.get('program_stride_bytes',stride)!=stride:self.fail('inconsistent pointer program stride')
        param.update(program_stride_bytes=stride,required_bytes=stride)
        return start,item_bytes,count

    def pointer_chunk(self,tensor,start,item_bytes,chunk):
        index='0'
        for symbol,coefficient in sorted(tensor.coeffs.items()):
            byte_coefficient=coefficient*item_bytes
            if byte_coefficient%4:self.fail('packed affine pointer requires word alignment')
            factor=byte_coefficient//4
            if factor<=0 or factor&(factor-1):self.fail('packed address scaling must be a power of two')
            value=self.pid if symbol=='pid' else '%matmul.iv' if symbol=='iv' else None
            if value is None:self.fail('unsupported dynamic address source')
            term=value if factor==1 else self.b.emit(f'mul i32 {value}, {factor}')
            index=self.b.uniform_binary('add',index,term)
        index=self.b.uniform_binary('add',index,str(chunk*32))
        return self.b.emit(f'getelementptr i32, ptr addrspace(1) %arg{tensor.parameter}, i32 {index}')

    def arithmetic(self,kind,a,b,typ,shape,dtype):
        if dtype!='i32' or a.type!=typ or b.type!=typ or a.values is None or b.values is None or a.parameter is not None or b.parameter is not None:
            self.fail('packed matrix arithmetic requires affine index values')
        if kind=='arith.muli':
            if a.coeffs and b.coeffs:self.fail('non-affine dynamic matrix multiplication')
            dynamic,constant=(a,b) if a.coeffs else (b,a)
            if dynamic.coeffs and len(set(constant.values))!=1:self.fail('lane-dependent dynamic matrix stride')
            factor=constant.values[0]
            coeffs={key:value*factor for key,value in dynamic.coeffs.items()}
            values=tuple(x*y for x,y in zip(a.values,b.values))
        else:
            sign=1 if kind=='arith.addi' else -1
            coeffs=dict(a.coeffs)
            for key,value in b.coeffs.items():coeffs[key]=coeffs.get(key,0)+sign*value
            values=tuple(x+sign*y for x,y in zip(a.values,b.values))
        if any(not -(1<<31)<=n<1<<31 for n in values):self.fail('matrix index arithmetic may not wrap')
        return TileValue(typ,shape,dtype,values,coeffs={k:v for k,v in coeffs.items() if v})

    def lower_loop(self,op,args):
        if self.phase!='outer' or self.loop_count or len(args)!=4 or len(op['results'])!=1:
            self.fail('exactly one matrix K loop with one accumulator required')
        lower,upper,step,initial=args
        if lower.type!='i32' or lower.values!=(0,) or lower.coeffs or step.type!='i32' or step.values!=(1,) or step.coeffs:
            self.fail('matrix loop requires lower=0 and step=1')
        if upper.type!='i32' or upper.values!=(0,) or len(upper.coeffs)!=1:
            self.fail('matrix loop bound must be a uniform runtime parameter')
        symbol,coefficient=next(iter(upper.coeffs.items()))
        if not symbol.startswith('arg') or coefficient!=1:self.fail('invalid matrix loop bound')
        slot=int(symbol[3:])
        if self.params[slot]['kind']!='i32':self.fail('matrix loop bound must be INT32')
        names=r'%[\w.$-]+'
        pattern=names+r' = '+names+r' to '+names+r' step '+names+r' iter_args\('+names+r' = '+names+r'\) -> \(tensor<16x8xi32>\)\s*: i32 \{'
        if not re.fullmatch(pattern,op['assembly']):self.fail('unsupported K loop attributes/signature')
        block_args=op.get('body_arguments',[]);body=op.get('body',[])
        dots=[node for node in body if node['op']=='tt.dot']
        if len(block_args)!=2 or [a['type'] for a in block_args]!=['i32','tensor<16x8xi32>'] or len(dots)!=1:
            self.fail('matrix loop requires induction and one INT32 tile accumulator')
        dot=dots[0]
        if len(dot['inputs'])!=3 or dot['inputs'][2]!=block_args[1]['id'] or not body or body[-1]['op']!='scf.yield' or body[-1]['inputs']!=[dot['results'][0]['id']]:
            self.fail('matrix loop must yield the dot of its carried accumulator')
        if self.used.get(block_args[1]['id'])!=1:self.fail('loop accumulator may only feed its dot')
        if initial.type!='tensor<16x8xi32>':self.fail('invalid initial matrix accumulator')
        if initial.chunks is not None:
            self.layout(initial,(16,8),'i32','c')
            for chunk,value in enumerate(initial.chunks):self.b.intrinsic('llvm.warp32.mma.load.c','void',[('<32 x i32>',value),('i32',str(chunk))])
        elif initial.values is not None and set(initial.values)=={0} and not initial.coeffs:
            self.b.intrinsic('llvm.warp32.mma.zero','void',[])
        else:self.fail('initial accumulator must be loaded C or zero')
        condition=self.b.emit(f'icmp ne i32 %arg{slot}, 0')
        self.b.lines.extend([f'  br i1 {condition}, label %matmul.loop, label %matmul.exit','matmul.loop:',
            '  %matmul.iv = phi i32 [0, %entry], [%matmul.next, %matmul.loop]'])
        outer=dict(self.env);self.phase='body';self.loop_acc=block_args[1]['id']
        self.assign(block_args[0],TileValue('i32',(),'i32',(0,),coeffs={'iv':1}))
        self.assign(block_args[1],TileValue('tensor<16x8xi32>',(16,8),'i32',accumulator=True))
        for node in body[:-1]:self.operation(node)
        yielded=self.env.get(body[-1]['inputs'][0])
        if yielded is None or not yielded.accumulator:self.fail('loop yield must preserve matrix state')
        self.b.lines.append('  %matmul.next = add i32 %matmul.iv, 1')
        condition=self.b.emit(f'icmp ne i32 %matmul.next, %arg{slot}')
        self.b.lines.extend([f'  br i1 {condition}, label %matmul.loop, label %matmul.exit','matmul.exit:'])
        self.phase='outer';self.env=outer;self.loop_count+=1
        if self.capacity is None:self.fail('matrix loop requires packed A/B loads')
        self.params[slot].update(min_value=0,max_value=self.capacity)
        chunks=tuple(self.b.intrinsic('llvm.warp32.mma.read','<32 x i32>',[('i32',str(chunk))]) for chunk in range(4))
        self.assign(op['results'][0],TileValue('tensor<16x8xi32>',(16,8),'i32',chunks=chunks,order=tuple(range(128))))

    def operation(self,op):
        self.opcode=op['op']
        if any(i not in self.env for i in op['inputs']):self.fail('undefined/out-of-scope matrix SSA')
        args=[self.env[i] for i in op['inputs']];results=op['results'];tail=op['assembly']
        if self.opcode=='scf.for':self.lower_loop(op,args);return
        if len(results)>1:self.fail('multiple matrix SSA results unsupported')
        typ=results[0]['type'] if results else None
        shape,dtype=tensor_type(typ,self.fail) if typ else (None,None)
        item=None
        if self.opcode=='arith.constant':
            match=re.fullmatch(r'(?:dense<(-?\d+)>|(-?\d+)) : '+re.escape(typ),tail)
            if args or not match or dtype!='i32':self.fail('matrix constants must be defined INT32 splats')
            number=int(match[1] or match[2])
            if not -(1<<31)<=number<1<<31:self.fail('matrix index constant exceeds INT32')
            item=TileValue(typ,shape,dtype,(number,)*math.prod(shape))
        elif self.opcode=='ub.poison':
            if args or typ!='i32' or tail!=': i32' or self.used.get(results[0]['id'],0):self.fail('used poison is unsupported')
            item=TileValue(typ,shape,dtype)
        elif self.opcode=='arith.bitcast':
            if len(args)!=1 or typ!='i32' or args[0].type!='i32':self.fail('only identity INT32 bound casts supported')
            self.signature(tail,args,r' : i32 to i32');item=replace(args[0])
        elif self.opcode=='tt.get_program_id':
            if args or typ!='i32' or tail!='x : i32' or self.phase!='outer':self.fail('matrix programs require axis x')
            self.pid=self.b.intrinsic('llvm.warp32.blockid','i32',[])
            item=TileValue(typ,shape,dtype,(0,),coeffs={'pid':1})
        elif self.opcode=='tt.make_range':
            match=re.fullmatch(r'\{end = (8|16|32) : i32, start = 0 : i32\} : '+re.escape(typ),tail)
            if args or not match or shape!=(int(match[1]),) or dtype!='i32':self.fail('invalid matrix range')
            item=TileValue(typ,shape,dtype,tuple(range(shape[0])))
        elif self.opcode=='tt.expand_dims':
            if len(args)!=1 or args[0].chunks is not None or args[0].accumulator:self.fail('expand_dims requires index/pointer')
            match=re.fullmatch(r'%[\w.$-]+ \{axis = ([01]) : i32\} : '+re.escape(args[0].type)+r' -> '+re.escape(typ),tail)
            axis=int(match[1]) if match else -1
            if axis<0 or axis>len(args[0].shape) or shape!=args[0].shape[:axis]+(1,)+args[0].shape[axis:] or dtype!=args[0].dtype:self.fail('invalid matrix expand_dims')
            item=replace(args[0],type=typ,shape=shape)
        elif self.opcode in ('tt.splat','tt.broadcast'):
            if len(args)!=1:self.fail('matrix broadcast requires one operand')
            self.signature(tail,args,' : '+re.escape(args[0].type)+r' -> '+re.escape(typ))
            source=args[0]
            if self.opcode=='tt.splat':
                if source.shape or source.values is None or dtype!=source.dtype:self.fail('matrix splat requires scalar index/pointer')
                item=replace(source,type=typ,shape=shape,values=source.values*math.prod(shape))
            else:item=self.broadcast(source,typ,shape,dtype)
        elif self.opcode in ('arith.addi','arith.subi','arith.muli'):
            if len(args)!=2:self.fail('index arithmetic requires two operands')
            self.signature(tail,args,' : '+re.escape(typ))
            item=self.arithmetic(self.opcode,*args,typ,shape,dtype)
        elif self.opcode=='tt.addptr':
            if len(args)!=2 or args[0].parameter is None or args[0].type!=typ or args[1].shape!=shape or args[1].dtype!='i32' or args[1].values is None:self.fail('matrix pointers require affine tensor offsets')
            self.signature(tail,args,' : '+re.escape(typ)+', '+re.escape(args[1].type))
            coeffs=dict(args[0].coeffs)
            for key,value in args[1].coeffs.items():coeffs[key]=coeffs.get(key,0)+value
            item=replace(args[0],values=tuple(a+b for a,b in zip(args[0].values,args[1].values)),coeffs=coeffs)
        elif self.opcode=='tt.load':
            if len(args)!=1:self.fail('packed LOAD requires a complete unmasked tile')
            pointer=args[0];self.signature(tail,args,' : '+re.escape(pointer.type))
            if shape!=pointer.shape or pointer.dtype!='!tt.ptr<'+dtype+'>':self.fail('matrix load type mismatch')
            start,size,count=self.access(pointer,'read')
            chunks=tuple(self.b.intrinsic('llvm.warp32.load.global.masked.v32i32.p1','<32 x i32>',
                [('ptr addrspace(1)',self.pointer_chunk(pointer,start,size,chunk)),('<32 x i32>',self.b.mask.text)]) for chunk in range(count))
            item=TileValue(typ,shape,dtype,chunks=chunks,order=pointer.values)
        elif self.opcode=='tt.dot':
            if self.phase!='body' or len(args)!=3 or shape!=(16,8) or dtype!='i32' or not args[2].accumulator or op['inputs'][2]!=self.loop_acc:self.fail('dot must update the loop-carried accumulator')
            self.signature(tail,args,' : '+re.escape(args[0].type)+r' \* '+re.escape(args[1].type)+r' -> '+re.escape(typ))
            self.layout(args[0],(16,32),'i8','a');self.layout(args[1],(32,8),'i8','b')
            for kind,value in zip(('a','b'),args[:2]):
                for chunk,data in enumerate(value.chunks):self.b.intrinsic('llvm.warp32.mma.load.'+kind,'void',[('<32 x i32>',data),('i32',str(chunk))])
            self.b.intrinsic('llvm.warp32.mma.s8','void',[]);self.dots+=1
            item=TileValue(typ,shape,dtype,accumulator=True)
        elif self.opcode=='tt.store':
            if self.phase!='outer' or len(args)!=2 or results or args[0].type!='tensor<16x8x!tt.ptr<i32>>':self.fail('matrix output must be stored after the loop')
            pointer,value=args;self.signature(tail,args,' : '+re.escape(pointer.type));self.layout(value,(16,8),'i32','d')
            start,size,count=self.access(pointer,'write')
            if pointer.values!=tuple(range(128)):self.fail('matrix output must be row-major')
            for chunk in range(count):self.b.intrinsic('llvm.warp32.store.global.masked.v32i32.p1','void',
                [('<32 x i32>',value.chunks[chunk]),('ptr addrspace(1)',self.pointer_chunk(pointer,start,size,chunk)),('<32 x i32>',self.b.mask.text)])
            return
        else:self.fail('unsupported packed matrix operation')
        if len(results)!=1 or item is None:self.fail('expected one matrix SSA result')
        self.assign(results[0],item)

    def translate(self):
        name=self.graph.get('kernel','')
        if not re.fullmatch(r'[A-Za-z_.$][\w.$]*',name):self.fail('invalid matrix kernel name')
        arguments=self.graph['arguments']
        if [arg['type'] for arg in arguments]!=['!tt.ptr<i8>','!tt.ptr<i8>','!tt.ptr<i32>','!tt.ptr<i32>','i32']:
            self.fail('packed matrix ABI requires four typed pointers and INT32 rounds')
        for slot,arg in enumerate(arguments):
            dtype=arg['type'];pointer=slot<4
            self.params.append({'name':'arg'+str(slot),'kind':'pointer' if pointer else 'i32',
                **({'element_type':'i8' if slot<2 else 'i32','required_bytes':0,'accesses':set()} if pointer else {})})
            self.assign(arg,TileValue(dtype,(),dtype,(0,),slot if pointer else None,coeffs={} if pointer else {'arg'+str(slot):1}))
        ops=self.graph['operations']
        if not ops or ops[-1]['op']!='tt.return' or ops[-1]['inputs'] or ops[-1]['results'] or ops[-1]['assembly']:self.fail('packed matrix requires final void return')
        for op in ops[:-1]:self.operation(op)
        if self.loop_count!=1 or self.dots!=1:self.fail('packed matrix requires one dot in one K loop')
        params=[]
        for slot,p in enumerate(self.params):
            if p['kind']=='pointer':
                expected='write' if slot==3 else 'read'
                if p['accesses']!={expected}:self.fail('matrix pointer roles must be read A/B/C and write D')
                params.append({**{k:v for k,v in p.items() if k!='accesses'},'access':expected})
            else:params.append(p)
        signature=', '.join(('ptr addrspace(1)' if p['kind']=='pointer' else 'i32')+' %arg'+str(i) for i,p in enumerate(params))
        text='\n'.join(sorted(self.b.declarations))+'\n\ndefine void @'+name+'('+signature+') #0 {\n'+'\n'.join(self.b.lines)+'\n  ret void\n}\nattributes #0={"warp32-kernel"="v2" "warp32-uniform-loops"="v1"}\n'
        return text,{'kernel':name,'parameters':params,'subset':'warp32-triton-matmul-v1','block_size':32,'num_warps':1,
            'matrix':{'shape':[16,8,32],'input':'signed-int8','accumulator':'int32-wrap','grid_policy':'output-tiles',
                'k_capacity':self.capacity,'rounds_arg':4,'loop':'uniform-k','dots_per_iteration':1,
                'a_layout':'packed-row-major','b_layout':'packed-column-major','output_layout':'tile-row-major'}}
