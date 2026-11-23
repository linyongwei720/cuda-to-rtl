"""Verified Triton TTIR object graph -> restricted Warp32 ABI v2 vector IR."""
from dataclasses import dataclass,replace
import re
if __package__:from .cuda_frontend import Converter,Value,CUDAError
else:from cuda_frontend import Converter,Value,CUDAError

class TritonError(ValueError):pass

def export_module(module,shuffle_mode='none'):
    """Read SSA edges/types through libtriton; read printed attributes unavailable in its API."""
    if module.verify() is False:raise TritonError('Triton MLIR verification failed')
    kinds=[]
    module.walk(lambda op:kinds.append(op.get_name()))
    if shuffle_mode=='idx-v1' and 'tt.reduce' in kinds:
        if __package__:from .triton_reduce_frontend import export_reduction_regions
        else:from tools.triton_reduce_frontend import export_reduction_regions
        return export_reduction_regions(module,TritonError)
    if 'scf.for' in kinds and 'tt.dot' in kinds:
        if __package__:from .triton_regions import export_matrix_regions
        else:from tools.triton_regions import export_matrix_regions
        return export_matrix_regions(module,TritonError)
    name=module.get_entry_func_name();fn=module.get_function(name)
    graph={'kernel':name,'arguments':[{'id':fn.args(i).id(),'type':str(fn.args(i).get_type())} for i in range(fn.get_num_args())],'operations':[]}
    functions=[]
    def visit(op):
        opcode=op.get_name()
        if opcode=='builtin.module':return
        if opcode=='tt.func':
            functions.append(op.get_str_attr('sym_name'))
            if op.get_region(0).size()!=1:raise TritonError('Triton CFG/loops are outside the first subset')
            return
        if op.get_num_regions():raise TritonError('Triton regions/loops are unsupported: '+opcode)
        graph['operations'].append({'op':opcode,'inputs':[op.get_operand(i).id() for i in range(op.get_num_operands())],
            'results':[{'id':op.get_result(i).id(),'type':str(op.get_result(i).get_type())} for i in range(op.get_num_results())]})
    module.walk(visit)
    if functions!=[name]:raise TritonError('Exactly one Triton kernel definition required')
    statements=[]
    for line in module.str().splitlines():
        match=re.match(r'\s*(?:%[\w.$-]+\s*=\s*)?([\w]+\.[\w.]+)\b(.*)',line)
        if match and match[1]!='tt.func':statements.append((match[1],match[2].split(' loc(',1)[0].strip()))
    if [x[0] for x in statements]!=[x['op'] for x in graph['operations']]:raise TritonError('Unsupported multiline or nested TTIR assembly')
    for op,(_,tail) in zip(graph['operations'],statements):op['assembly']=tail
    # libtriton value IDs are process-local pointers; persist deterministic SSA IDs.
    ids={}
    for arg in graph['arguments']:
        if arg['id'] in ids:raise TritonError('Duplicate function argument')
        ids[arg['id']]=len(ids);arg['id']=ids[arg['id']]
    for op in graph['operations']:
        if any(i not in ids for i in op['inputs']):raise TritonError('Undefined TTIR SSA operand')
        op['inputs']=[ids[i] for i in op['inputs']]
        for result in op['results']:
            if result['id'] in ids:raise TritonError('Duplicate TTIR SSA result')
            ids[result['id']]=len(ids);result['id']=ids[result['id']]
    return graph

@dataclass
class Item:
    value:Value|None
    type:str
    bounds:tuple|None=None
    parameter:int|None=None
    index:Value|None=None

class TTIRConverter:
    def __init__(self,graph,data_words=1024):
        if type(data_words) is not int or not 32<=data_words<=1048576 or data_words%32:raise TritonError('Invalid Warp32 data_words')
        self.graph=graph;self.data_words=data_words;self.b=Converter({'inner':[]});self.env={};self.params=[];self.opcode='module'
    def fail(self,message):raise TritonError(self.opcode+': '+message)
    def node(self):return {'kind':'TTIR '+self.opcode}
    def read(self,key):
        if key not in self.env:self.fail('undefined SSA operand')
        return self.env[key]
    def assign(self,result,item):
        if result['id'] in self.env:self.fail('duplicate SSA result')
        if result['type']!=item.type:self.fail('result type mismatch')
        self.env[result['id']]=item
    def pointer(self,item):return item.parameter is not None
    def value(self,item):
        if self.pointer(item) or item.value is None:self.fail('integer value required')
        return item.value
    def binary(self,op,a,b,typ):
        if a.type!=b.type or a.type not in ('i32','tensor<32xi32>'):self.fail('arithmetic requires matching i32 or tensor<32xi32>')
        value=self.b.binary(self.node(),op,self.value(a),self.value(b));bounds=None
        if a.bounds is not None and b.bounds is not None:
            lo,hi=a.bounds;bl,bh=b.bounds
            if op=='+':bounds=(lo+bl,hi+bh)
            elif op=='-':bounds=(lo-bh,hi-bl)
            elif op=='*':bounds=(min(lo*bl,lo*bh,hi*bl,hi*bh),max(lo*bl,lo*bh,hi*bl,hi*bh))
            if bounds and not -(1<<31)<=bounds[0]<=bounds[1]<1<<31:bounds=None
        return Item(value,typ,bounds)
    def address(self,item,access):
        if item.type not in ('tensor<32x!tt.ptr<i32>>','tensor<32x!tt.ptr<f32>>') or item.parameter is None:self.fail('expected 32 contiguous global pointers')
        index=item.index
        if index.coefficient!=1 or index.base is None:self.fail('address must be uniform_base + lane (no gather/scatter)')
        if item.bounds is None or item.bounds[0]<0 or 4*(item.bounds[1]+self.data_words)>=1<<32:self.fail('unbounded or truncating device address')
        self.params[item.parameter]['accesses'].add(access)
        element='float' if item.type=='tensor<32x!tt.ptr<f32>>' else 'i32'
        return self.b.emit(f'getelementptr {element}, ptr addrspace(1) %arg{item.parameter}, i32 {index.base}')
    def custom_operation(self,op,a):return False
    def finish_parameters(self):
        parameters=[];signature=[]
        for slot,p in enumerate(self.params):
            q={k:v for k,v in p.items() if k!='accesses'}
            if q['kind']=='pointer':
                if len(p['accesses'])!=1:self.fail('pointer arguments must be exclusively read or written')
                q['access']=next(iter(p['accesses']))
            parameters.append(q);signature.append(('ptr addrspace(1)' if q['kind']=='pointer' else 'i32')+' %arg'+str(slot))
        if not any(p.get('access')=='write' for p in parameters):self.fail('kernel requires an output')
        return signature,parameters
    def attributes(self):return '"warp32-kernel"="v2"'+(' "warp32-memory"="elastic-v1" "warp32-fp"="fp32-rne-v1"' if self.b.uses_fp else '')
    def metadata(self,name,parameters):return {'kernel':name,'parameters':parameters,'subset':'warp32-triton-v1','block_size':32,'num_warps':1}
    def translate(self):
        b=self.b;name=self.graph.get('kernel','')
        if not re.fullmatch(r'[A-Za-z_.$][\w.$]*',name):self.fail('invalid kernel name')
        for slot,arg in enumerate(self.graph['arguments']):
            if slot>=8 or arg['type'] not in ('i32','!tt.ptr<i32>','!tt.ptr<f32>'):self.fail('ABI requires at most 8 i32/pointer arguments')
            pointer=arg['type'].startswith('!tt.ptr')
            self.params.append({'name':'arg'+str(slot),'kind':'pointer' if pointer else 'i32','accesses':set()})
            if arg['type']=='!tt.ptr<f32>':self.params[-1]['element_type']='f32';b.uses_fp=True
            item=Item(None,arg['type'],(0,0),slot,b.literal(0)) if pointer else Item(Value('%arg'+str(slot),base='%arg'+str(slot),coefficient=0),'i32')
            self.assign(arg,item)
        operations=self.graph['operations']
        if not operations or operations[-1]['op']!='tt.return':self.fail('kernel must end in tt.return')
        for position,op in enumerate(operations):
            self.opcode=op['op'];a=[self.read(i) for i in op['inputs']];results=op['results'];tail=op['assembly']
            if any(r['type'] not in ('i32','i1','tensor<32xi32>','tensor<32xi1>','!tt.ptr<i32>','tensor<32x!tt.ptr<i32>>','f32','tensor<32xf32>','!tt.ptr<f32>','tensor<32x!tt.ptr<f32>>') for r in results):self.fail('unsupported result type')
            if self.opcode=='tt.return':
                if a or results or position!=len(operations)-1 or tail:self.fail('only final void return supported')
                continue
            if len(results)>1:self.fail('multiple results unsupported')
            typ=results[0]['type'] if results else None;item=None
            if self.custom_operation(op,a):continue
            if self.opcode=='arith.constant':
                if typ in ('f32','tensor<32xf32>'):
                    m=re.fullmatch(r'(?:dense<([^<>]+)>|([^<>]+))\s*:\s*(f32|tensor<32xf32>)',tail)
                    if a or not m or m[3]!=typ:self.fail('only defined FP32 splat constants supported')
                    token=(m[1] or m[2]).strip()
                    if re.fullmatch(r'0[xX][0-9a-fA-F]{8}',token):
                        bits=int(token,16);value=b.float_bits(bits)
                    elif re.fullmatch(r'[+-]?(?:[0-9]+\.[0-9]*|[0-9]*\.[0-9]+)(?:[eE][+-]?[0-9]+)?',token):
                        value=b.float_literal(token)
                        import struct
                        bits=struct.unpack('<I',struct.pack('<f',float(token)))[0]
                    else:self.fail('unsupported FP32 constant representation')
                    item=Item(value,typ,(0,0) if bits==0 else None);self.assign(results[0],item);continue
                m=re.fullmatch(r'(?:dense<(-?\d+|true|false)>|(-?\d+|true|false))\s*:\s*(i32|i1|tensor<32xi32>|tensor<32xi1>)',tail)
                if a or not m or m[3]!=typ:self.fail('only defined splat i32/bool constants supported')
                token=m[1] or m[2];n=1 if token=='true' else 0 if token=='false' else int(token)
                if not -(1<<31)<=n<1<<32:self.fail('constant out of range')
                n=n if n<1<<31 else n-(1<<32)
                value=b.literal(n)
                if typ.startswith('tensor'):value=b.vector(value)
                if typ.endswith('i1>') or typ=='i1':
                    if n not in (0,1):self.fail('invalid bool constant')
                    value=b.boolean(value)
                item=Item(value,typ,(n,n))
            elif self.opcode in ('tt.get_program_id','tt.get_num_programs'):
                if a or tail!='x : i32' or typ!='i32':self.fail('one-dimensional program axis x required')
                intrinsic='blockid' if self.opcode=='tt.get_program_id' else 'griddim'
                v=b.intrinsic('llvm.warp32.'+intrinsic,'i32',[])
                item=Item(Value(v,base=v,coefficient=0,builtin=intrinsic),'i32',(0,32767) if intrinsic=='blockid' else (1,32768))
            elif self.opcode=='tt.make_range':
                if a or not re.fullmatch(r'\{end = 32 : i32, start = 0 : i32\} : tensor<32xi32>',tail):self.fail('only arange(0,32) supported')
                v=b.intrinsic('llvm.warp32.laneid.v32i32','<32 x i32>',[])
                item=Item(Value(v,varying=True,base='0',coefficient=1,uniform=False),typ,(0,31))
            elif self.opcode=='tt.splat':
                if len(a)!=1 or a[0].type not in ('i32','i1','!tt.ptr<i32>','f32','!tt.ptr<f32>') or typ!='tensor<32x'+a[0].type+'>':self.fail('invalid 32-element splat')
                if not re.fullmatch(r'%[\w.$-]+ : '+re.escape(a[0].type)+r' -> '+re.escape(typ),tail):self.fail('splat attributes unsupported')
                item=replace(a[0],type=typ,value=None if self.pointer(a[0]) else b.vector(a[0].value) if a[0].type in ('i32','f32') else a[0].value)
            elif self.opcode in ('arith.addf','arith.subf','arith.mulf'):
                if len(a)!=2 or any(x.type!='tensor<32xf32>' for x in a) or typ!='tensor<32xf32>':self.fail('FP32 arithmetic requires matching 32-lane tensors')
                if not re.fullmatch(r'%[\w.$-]+, %[\w.$-]+ : tensor<32xf32>',tail):self.fail('FP32 arithmetic flags/fastmath unsupported')
                operator={'arith.addf':'+','arith.subf':'-','arith.mulf':'*'}[self.opcode]
                item=Item(b.binary(self.node(),operator,self.value(a[0]),self.value(a[1])),typ)
            elif self.opcode=='math.fma':
                if len(a)!=3 or any(x.type!='tensor<32xf32>' for x in a) or typ!='tensor<32xf32>':self.fail('fma requires three FP32 tensors')
                if not re.fullmatch(r'%[\w.$-]+, %[\w.$-]+, %[\w.$-]+ : tensor<32xf32>',tail):self.fail('FMA flags/fastmath unsupported')
                b.uses_fp=True;value=b.intrinsic('llvm.fma.v32f32','<32 x float>',[('<32 x float>',self.value(x).text) for x in a])
                item=Item(Value(value,kind='float',varying=True,uniform=all(self.value(x).uniform for x in a)),typ)
            elif self.opcode=='arith.negf':
                if len(a)!=1 or a[0].type!=typ or typ!='tensor<32xf32>' or not re.fullmatch(r'%[\w.$-]+ : tensor<32xf32>',tail):self.fail('unsupported FP32 negation')
                item=Item(replace(self.value(a[0]),text=b.emit('fneg <32 x float> '+self.value(a[0]).text)),typ)
            elif self.opcode in ('arith.addi','arith.subi','arith.muli','arith.andi','arith.ori','arith.xori','arith.shli','arith.shrsi','arith.shrui'):
                if len(a)!=2 or not re.fullmatch(r'%[\w.$-]+, %[\w.$-]+ : (?:i32|tensor<32xi32>)',tail):self.fail('integer operation flags/type unsupported')
                operator={'arith.addi':'+','arith.subi':'-','arith.muli':'*','arith.andi':'&','arith.ori':'|','arith.xori':'^','arith.shli':'<<','arith.shrsi':'>>','arith.shrui':'>>'}[self.opcode]
                if self.opcode in ('arith.shrsi','arith.shrui'):
                    a=[replace(a[0],value=replace(self.value(a[0]),unsigned=self.opcode=='arith.shrui')),a[1]]
                item=self.binary(operator,*a,typ)
            elif self.opcode=='arith.bitcast':
                if len(a)==1 and (a[0].type,typ) in (('tensor<32xi32>','tensor<32xf32>'),('tensor<32xf32>','tensor<32xi32>')):
                    if not re.fullmatch(r'%[\w.$-]+ : '+re.escape(a[0].type)+r' to '+re.escape(typ),tail):self.fail('bitcast modifiers unsupported')
                    b.uses_fp=True;floating=typ=='tensor<32xf32>';src='<32 x i32>' if floating else '<32 x float>';dst='<32 x float>' if floating else '<32 x i32>'
                    value=Value(b.emit('bitcast '+src+' '+self.value(a[0]).text+' to '+dst),kind='float' if floating else 'int',varying=True,uniform=self.value(a[0]).uniform)
                    item=Item(value,typ);self.assign(results[0],item);continue
                if len(a)!=1 or a[0].type not in ('i32','tensor<32xi32>') or typ!=a[0].type or not re.fullmatch(
                    r'%[\w.$-]+ : '+re.escape(a[0].type)+r' to '+re.escape(typ),tail):
                    self.fail('bitcast supports identical i32 element widths and shapes only')
                item=replace(a[0],type=typ)
            elif self.opcode=='arith.cmpi':
                match=re.fullmatch(r'(eq|ne|slt|sle|sgt|sge|ult|ule|ugt|uge), %[\w.$-]+, %[\w.$-]+ : tensor<32xi32>',tail)
                if len(a)!=2 or not match or any(x.type!='tensor<32xi32>' for x in a) or typ!='tensor<32xi1>':self.fail('comparison must be 32-element i32')
                cc=match[1];operator={'eq':'==','ne':'!=','lt':'<','le':'<=','gt':'>','ge':'>='}[cc if cc in ('eq','ne') else cc[1:]]
                item=Item(b.binary(self.node(),operator,*[replace(self.value(x),unsigned=cc.startswith('u')) for x in a]),typ)
            elif self.opcode=='arith.select':
                if len(a)!=3 or a[0].type!='tensor<32xi1>' or a[1].type!=a[2].type or a[1].type not in ('tensor<32xi32>','tensor<32xf32>'):self.fail('select requires vector bool and matching i32/FP32 operands')
                if not re.fullmatch(r'%[\w.$-]+, %[\w.$-]+, %[\w.$-]+ : tensor<32xi1>, '+re.escape(a[1].type),tail):self.fail('select modifiers unsupported')
                item=Item(b.merge_local(a[0].value,self.value(a[1]),self.value(a[2])),typ)
            elif self.opcode=='tt.addptr':
                if len(a)!=2 or a[0].parameter is None or a[0].type not in ('tensor<32x!tt.ptr<i32>>','tensor<32x!tt.ptr<f32>>') or a[1].type!='tensor<32xi32>':self.fail('unsupported pointer arithmetic')
                if not re.fullmatch(r'%[\w.$-]+, %[\w.$-]+ : '+re.escape(a[0].type)+r', tensor<32xi32>',tail):self.fail('pointer modifiers unsupported')
                index=b.binary(self.node(),'+',a[0].index,self.value(a[1]))
                bounds=None if a[0].bounds is None or a[1].bounds is None else (a[0].bounds[0]+a[1].bounds[0],a[0].bounds[1]+a[1].bounds[1])
                item=Item(None,typ,bounds,a[0].parameter,index)
            elif self.opcode=='tt.load':
                if len(a)!=3 or a[1].type!='tensor<32xi1>' or a[2].type not in ('tensor<32xi32>','tensor<32xf32>') or a[2].bounds!=(0,0):self.fail('load requires vector mask and other=0 (positive zero for FP32)')
                if not re.fullmatch(r'%[\w.$-]+, %[\w.$-]+, %[\w.$-]+ : '+re.escape(a[0].type),tail):self.fail('load modifiers unsupported')
                floating=a[0].type=='tensor<32x!tt.ptr<f32>>'
                if typ!=('tensor<32xf32>' if floating else 'tensor<32xi32>') or a[2].type!=typ:self.fail('load data/pointer type mismatch')
                ptr=self.address(a[0],'read');mask=b.condition_mask(a[1].value)
                v=b.intrinsic('llvm.warp32.load.global.masked.v32i32.p1','<32 x i32>',[('ptr addrspace(1)',ptr),('<32 x i32>',mask.text)])
                if floating:v=b.emit('bitcast <32 x i32> '+v+' to <32 x float>');b.uses_fp=True
                item=Item(Value(v,kind='float' if floating else 'int',varying=True,uniform=False),typ)
            elif self.opcode=='tt.store':
                if len(a)!=3 or a[1].type not in ('tensor<32xi32>','tensor<32xf32>') or a[2].type!='tensor<32xi1>' or results:self.fail('store requires vector i32/FP32 and bool mask')
                if not re.fullmatch(r'%[\w.$-]+, %[\w.$-]+, %[\w.$-]+ : '+re.escape(a[0].type),tail):self.fail('store modifiers unsupported')
                floating=a[0].type=='tensor<32x!tt.ptr<f32>>'
                if a[1].type!=('tensor<32xf32>' if floating else 'tensor<32xi32>'):self.fail('store pointer/data type mismatch')
                ptr=self.address(a[0],'write');mask=b.condition_mask(a[2].value)
                value=a[1].value.text
                if floating:value=b.emit('bitcast <32 x float> '+value+' to <32 x i32>');b.uses_fp=True
                b.intrinsic('llvm.warp32.store.global.masked.v32i32.p1','void',[('<32 x i32>',value),('ptr addrspace(1)',ptr),('<32 x i32>',mask.text)]);continue
            else:self.fail('unsupported operation')
            if len(results)!=1 or item is None:self.fail('expected one SSA result')
            self.assign(results[0],item)
        signature,parameters=self.finish_parameters();attributes=self.attributes()
        ir='\n'.join(sorted(b.declarations))+'\n\ndefine void @'+name+'('+', '.join(signature)+') #0 {\n'+'\n'.join(b.lines)+'\n  ret void\n}\nattributes #0={'+attributes+'}\n'
        return ir,self.metadata(name,parameters)

def convert_graph(graph,data_words=1024,num_warps=1,atomic_mode='none',shuffle_mode='none'):
    try:
        if type(num_warps) is not int or num_warps not in (1,2):raise TritonError('num_warps must be1 or2')
        if shuffle_mode!='none':
            if shuffle_mode!='idx-v1' or num_warps!=1 or atomic_mode!='none' or graph.get('structured')!='reduce-i32-v1':
                raise TritonError('Triton shuffle requires one-warp integer reduction profile with no atomics')
            if __package__:from .triton_reduce_frontend import TritonReductionConverter
            else:from tools.triton_reduce_frontend import TritonReductionConverter
            return TritonReductionConverter(graph,data_words).translate()
        if atomic_mode!='none':
            if atomic_mode!='global-add-v1' or num_warps!=1:raise TritonError('Triton atomics require global-add-v1 and num_warps=1')
            if graph.get('structured') or any(o.get('op')=='tt.dot' for o in graph.get('operations',[])):raise TritonError('Triton atomic domain requires a straight-line integer tensor kernel')
            if __package__:from .triton_atomic_frontend import TritonAtomicConverter
            else:from tools.triton_atomic_frontend import TritonAtomicConverter
            return TritonAtomicConverter(graph,data_words).translate()
        if graph.get('structured')=='matrix-for-v1':
            if num_warps!=1:raise TritonError('Cooperative matrix K loops are not implemented')
            if type(data_words) is not int or not 32<=data_words<=1048576 or data_words%32:raise TritonError('Invalid Warp32 data_words')
            if __package__:from .triton_matmul import TiledMatrixConverter
            else:from tools.triton_matmul import TiledMatrixConverter
            return TiledMatrixConverter(graph,data_words,TritonError).translate()
        if any(op.get('op')=='tt.dot' for op in graph.get('operations',[])):
            if type(data_words) is not int or not 32<=data_words<=1048576 or data_words%32:raise TritonError('Invalid Warp32 data_words')
            if __package__:from .triton_matrix import MatrixConverter
            else:from tools.triton_matrix import MatrixConverter
            return MatrixConverter(graph,data_words,TritonError,cooperative=num_warps==2).translate()
        if num_warps!=1:raise TritonError('num_warps=2 currently requires a32x8x32 INT8 dot kernel')
        return TTIRConverter(graph,data_words).translate()
    except CUDAError as error:raise TritonError(str(error)) from error
