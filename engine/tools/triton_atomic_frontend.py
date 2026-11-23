"""Triton vector global i32 add, explicit GPU fences and SSA spatial proof."""
from dataclasses import replace
import re
if __package__:
    from .triton_frontend import TTIRConverter,Item
    from .cuda_frontend import Value
    from .ptx_atomic_frontend import CertificateBuilder
    from .cuda_atomic_bounds import const,unknown,cast,inverse,pointer_sum
    from .triton_atomic_ordering import operation,contract
else:
    from triton_frontend import TTIRConverter,Item
    from cuda_frontend import Value
    from ptx_atomic_frontend import CertificateBuilder
    from cuda_atomic_bounds import const,unknown,cast,inverse,pointer_sum
    from triton_atomic_ordering import operation,contract

class TritonAtomicConverter(TTIRConverter):
    def __init__(self,graph,data_words):
        super().__init__(graph,data_words);self.b=CertificateBuilder();self.access_bounds={};self.atomic_operations=[]
        self.argument_slots={p['id']:i for i,p in enumerate(graph['arguments'])}
    def assign(self,result,item):
        if item.value is not None and item.value.kind in ('int','bool') and item.value.domain is None:
            v=item.value;domain=unknown(v.text,v.unsigned)
            if result['id'] in self.argument_slots:domain=dict(op='arg',slot=self.argument_slots[result['id']],unsigned=v.unsigned)
            elif v.builtin in ('blockid','griddim'):domain=dict(op='builtin',name='blockIdx' if v.builtin=='blockid' else 'gridDim',unsigned=True)
            elif self.opcode=='tt.make_range':domain=dict(op='builtin',name='threadIdx',unsigned=True)
            item=replace(item,value=replace(v,domain=domain))
        super().assign(result,item)
    def record(self,item,kind,mask):
        if item.parameter is None or item.type!='tensor<32x!tt.ptr<i32>>':self.fail('atomic domain requires32 global i32 pointers')
        self.params[item.parameter]['accesses'].update(('read','write') if kind=='atomic' else (kind,))
        self.access_bounds.setdefault(item.parameter,[]).append(dict(kind=kind,index=item.index.domain or self.b.domain(item.index),guards=list(mask.guards)))
    def byte_address(self,item):
        b=self.b;bits=b.emit(f'ptrtoint ptr addrspace(1) %arg{item.parameter} to i32');base=b.intrinsic('llvm.warp32.splat.v32i32','<32 x i32>',[('i32',bits)])
        index=b.vector(item.index);scaled=b.emit('mul <32 x i32> '+index.text+', '+b.splat_literal(4))
        return b.emit('add <32 x i32> '+base+', '+scaled)
    def custom_operation(self,op,a):
        opcode=op['op'];tail=op['assembly'];results=op['results'];b=self.b;typ=results[0]['type'] if results else None
        if opcode=='arith.cmpi' and typ=='i1':
            match=re.fullmatch(r'(eq|ne|slt|sle|sgt|sge|ult|ule|ugt|uge), %[\w.$-]+, %[\w.$-]+ : i32',tail)
            if len(a)!=2 or any(x.type!='i32' for x in a) or not match:self.fail('invalid uniform scalar comparison')
            cc=match[1];operator={'eq':'==','ne':'!=','lt':'<','le':'<=','gt':'>','ge':'>='}[cc if cc in ('eq','ne') else cc[1:]]
            self.assign(results[0],Item(b.binary(self.node(),operator,*[replace(self.value(x),unsigned=cc.startswith('u')) for x in a]),typ));return True
        if opcode in ('arith.andi','arith.ori','arith.xori') and typ in ('i1','tensor<32xi1>'):
            if len(a)!=2 or any(x.type!=typ for x in a) or not re.fullmatch(r'%[\w.$-]+, %[\w.$-]+ : '+re.escape(typ),tail):self.fail('invalid boolean mask arithmetic')
            operator={'arith.andi':'&','arith.ori':'|','arith.xori':'^'}[opcode];left,right=(self.value(x) for x in a)
            # The current LLVM ABI admits comparisons through mask extension or
            # SELECT. Compose canonical0/-1 integer masks, not raw i1 algebra.
            bits=b.binary(self.node(),operator,b.condition_mask(left),b.condition_mask(right));value=b.boolean(bits)
            guards=left.guards+right.guards if opcode=='arith.andi' else ()
            # OR/XOR must never turn two alternatives into conjunctive bounds.
            self.assign(results[0],Item(replace(value,guards=guards),typ));return True
        if opcode=='tt.addptr':
            pairs={('!tt.ptr<i32>','i32'),('tensor<32x!tt.ptr<i32>>','tensor<32xi32>')}
            if len(a)!=2 or (a[0].type,a[1].type) not in pairs or a[0].parameter is None or typ!=a[0].type or not re.fullmatch(r'%[\w.$-]+, %[\w.$-]+ : '+re.escape(a[0].type)+', '+re.escape(a[1].type),tail):self.fail('atomic pointer arithmetic requires global i32 pointer/signed i32 offset with matching shapes')
            offset=replace(self.value(a[1]),unsigned=False);index=b.binary(self.node(),'+',a[0].index,offset)
            index=replace(index,domain=pointer_sum(a[0].index.domain or b.domain(a[0].index),b.domain(offset),index.unsigned))
            self.assign(results[0],Item(None,typ,parameter=a[0].parameter,index=index));return True
        if opcode in ('tt.load','tt.store'):
            load=opcode=='tt.load'
            if len(a)!=3 or a[0].type!='tensor<32x!tt.ptr<i32>>':self.fail('atomic global memory requires tensor32 i32 pointers')
            mask=a[1] if load else a[2]
            if mask.type!='tensor<32xi1>' or not re.fullmatch(r'%[\w.$-]+, %[\w.$-]+, %[\w.$-]+ : tensor<32x!tt.ptr<i32>>',tail):self.fail('unsupported atomic memory mask/modifiers')
            if load and (typ!='tensor<32xi32>' or a[2].type!=typ or a[2].bounds!=(0,0)):self.fail('atomic gather requires i32 other=0')
            if not load and (results or a[1].type!='tensor<32xi32>'):self.fail('atomic scatter requires i32 values and no result')
            self.record(a[0],'read' if load else 'write',mask.value);address=self.byte_address(a[0]);mask_value=b.condition_mask(mask.value)
            if load:
                text=b.intrinsic('llvm.warp32.gather.global.masked','<32 x i32>',[('<32 x i32>',address),('<32 x i32>',mask_value.text)])
                self.assign(results[0],Item(Value(text,varying=True,uniform=False,domain=unknown(text,False)),typ))
            else:b.intrinsic('llvm.warp32.scatter.global.masked','void',[('<32 x i32>',self.value(a[1]).text),('<32 x i32>',address),('<32 x i32>',mask_value.text)])
            return True
        if opcode=='tt.atomic_rmw':
            match=re.fullmatch(r'add, (relaxed|acquire|release|acq_rel), gpu, %[\w.$-]+, %[\w.$-]+, %[\w.$-]+ : \(tensor<32x!tt.ptr<i32>>, tensor<32xi32>, tensor<32xi1>\) -> tensor<32xi32>',tail)
            if len(a)!=3 or [x.type for x in a]!=['tensor<32x!tt.ptr<i32>>','tensor<32xi32>','tensor<32xi1>'] or len(results)!=1 or typ!='tensor<32xi32>' or not match:self.fail('atomic_add supports tensor32 global i32 add at gpu scope with checked ordering; scalar/other operations are unsupported')
            ordered=operation(match[1]);self.atomic_operations.append(ordered);self.record(a[0],'atomic',a[2].value)
            address=self.byte_address(a[0]);mask=b.condition_mask(a[2].value)
            if ordered['before']:b.intrinsic('llvm.warp32.fence.device','void',[])
            text=b.intrinsic('llvm.warp32.atomic.add.global.masked','<32 x i32>',[('<32 x i32>',address),('<32 x i32>',self.value(a[1]).text),('<32 x i32>',mask.text)])
            if ordered['after']:b.intrinsic('llvm.warp32.fence.device','void',[])
            self.assign(results[0],Item(Value(text,varying=True,uniform=False,domain=unknown(text,False)),typ));return True
        return False
    def finish_parameters(self):
        if self.b.uses_fp:self.fail('Triton atomic execution currently requires integer data')
        parameters=[];signature=[]
        for slot,p in enumerate(self.params):
            q={k:v for k,v in p.items() if k!='accesses'}
            if p['kind']=='pointer':
                if not p['accesses']:self.fail('atomic pointer argument must be used')
                q['access']='readwrite' if p['accesses']=={'read','write'} else next(iter(p['accesses']))
                q['access_bounds']=self.access_bounds[slot]
            parameters.append(q);signature.append(('ptr addrspace(1)' if q['kind']=='pointer' else 'i32')+' %arg'+str(slot))
        if not any(p.get('access') in ('write','readwrite') for p in parameters):self.fail('atomic kernel requires an output')
        return signature,parameters
    def attributes(self):return '"warp32-kernel"="v2" "warp32-memory"="elastic-v1" "warp32-atomic"="global-add-v1"'
    def metadata(self,name,parameters):return {**super().metadata(name,parameters),'atomic_mode':'global-add-v1','memory_mode':'elastic-v1','atomic_source':'triton-tensor-i32-v1','bounds_contract':'index-interval-v3','atomic_ordering':contract(self.atomic_operations)}
