"""Strict PTX global i32 add, symbolic wide addresses and independent certificates."""
from dataclasses import replace
import re
if __package__:
    from .ptx_frontend import PTXConverter,Operand,REGISTER
    from .cuda_frontend import Converter,Value
    from .cuda_atomic_bounds import const,unknown,cast,binary,inverse,interval
else:
    from ptx_frontend import PTXConverter,Operand,REGISTER
    from cuda_frontend import Converter,Value
    from cuda_atomic_bounds import const,unknown,cast,binary,inverse,interval

class CertificateBuilder(Converter):
    def __init__(self):super().__init__({'inner':[]})
    def domain(self,v):return cast(v.domain or unknown(v.text,v.unsigned),v.unsigned)
    def literal(self,n,unsigned=False):return replace(super().literal(n,unsigned),domain=const(n,unsigned))
    def integer(self,v):
        result=super().integer(v)
        return replace(result,domain=binary('and',unknown(v.text,True),const(1,True),result.unsigned)) if v.kind=='bool' else result
    def boolean(self,v):
        result=super().boolean(v)
        return result if v.kind=='bool' else replace(result,guards=(dict(op='!=',a=self.domain(v),b=const(0,v.unsigned),unsigned=v.unsigned),))
    def binary(self,node,op,a,b):
        result=super().binary(node,op,a,b)
        if result.kind=='float':return result
        a=self.integer(a);b=self.integer(b)
        if op in ('<','<=','>','>=','==','!='):return replace(result,guards=(dict(op=op,a=self.domain(a),b=self.domain(b),unsigned=a.unsigned),))
        mapping={'+':'add','-':'sub','*':'mul','&':'and','|':'or','^':'xor','<<':'shl','>>':'lshr' if a.unsigned else 'ashr'}
        return replace(result,domain=binary(mapping[op],self.domain(a),self.domain(b),result.unsigned))
    def merge_local(self,condition,a,b):
        result=super().merge_local(condition,a,b)
        return result if result.domain is not None else replace(result,domain=unknown(result.text,result.unsigned))

class PTXAtomicConverter(PTXConverter):
    def __init__(self,text,data_words):
        super().__init__(text,data_words);self.builder=CertificateBuilder();self.active_guards=();self.access_bounds={}
    def special(self,token):
        result=super().special(token)
        if result:
            names={'%tid.x':'threadIdx','%laneid':'threadIdx','%ctaid.x':'blockIdx','%ntid.x':'blockDim','%nctaid.x':'gridDim'}
            result.value=replace(result.value,domain=dict(op='builtin',name=names[token],unsigned=True))
        return result
    def write(self,token,value,predicate=None):
        if value.value is not None and value.value.kind in ('int','bool') and value.value.domain is None:
            v=value.value;m=re.fullmatch(r'%arg([0-7])',v.text)
            value=replace(value,value=replace(v,domain=dict(op='arg',slot=int(m[1]),unsigned=v.unsigned) if m else unknown(v.text,v.unsigned)))
        super().write(token,value,predicate)
    def pred(self,token):
        if not token.startswith('!'):return super().pred(token)
        original=self.builder.boolean(self.read(token[1:],'pred').value)
        return replace(super().pred(token),guards=inverse(original.guards))
    def address_add(self,a,b):
        if a.kind=='offset' and b.kind=='pointer':a,b=b,a
        if a.kind!='pointer' or b.kind!='offset' or b.scale!=4:self.fail('atomic PTX address must be parameter pointer + four-byte element offset')
        # Index expressions are mathematical sums of zero-extended u32 offsets.
        # Keep overflow visible in the certificate rather than wrapping it like
        # the eventual low32 machine address. Runtime proves the live access.
        index=self.builder.binary(self.node(),'+',a.index,b.index)
        left=a.index.domain or self.builder.domain(a.index);right=b.index.domain or self.builder.domain(b.index)
        expression=right if left==const(0,True) else left if right==const(0,True) else dict(op='wide-add',args=[left,right],unsigned=True)
        return Operand('pointer',parameter=a.parameter,index=replace(index,domain=expression))
    def address(self,token):
        m=re.fullmatch(r'\[\s*('+REGISTER+r')(?:\s*\+\s*([0-9a-fA-FxXuU]+))?\s*\]',token)
        if not m:self.fail('atomic PTX memory operand requires [pointer] or [pointer+aligned constant]')
        a=self.read(m[1],'pointer')
        if m[2]:
            n=self.integer(m[2])
            if n<0 or n>0xffffffff or n%4:self.fail('atomic PTX constant address offset must be nonnegative/aligned u32')
            a=self.address_add(a,Operand('offset',index=self.builder.literal(n//4,True),scale=4))
        return a
    def record(self,address,kind,predicate):
        i=address.parameter
        if i is None:self.fail('atomic PTX address has no global parameter provenance')
        guards=self.active_guards+(self.pred(predicate).guards if predicate else ())
        self.access_bounds.setdefault(i,[]).append(dict(kind=kind,index=address.index.domain or self.builder.domain(address.index),guards=list(guards)))
        self.parameters[i]['accesses'].update(('read','write') if kind=='atomic' else (kind,))
    def byte_address(self,address):
        b=self.builder;bits=b.emit(f'ptrtoint ptr addrspace(1) %arg{address.parameter} to i32')
        base=b.intrinsic('llvm.warp32.splat.v32i32','<32 x i32>',[('i32',bits)])
        index=b.vector(address.index);scaled=b.emit('mul <32 x i32> '+index.text+', '+b.splat_literal(4))
        return b.emit('add <32 x i32> '+base+', '+scaled)
    def custom_instruction(self,ins,position):
        op,a,p=ins.opcode,ins.args,ins.predicate;b=self.builder
        if op in ('bra','bra.uni','ret'):
            if p:
                kept=p[1:] if p.startswith('!') else '!'+p
                self.active_guards+=self.pred(kept).guards
            elif op!='ret':self.active_guards+=(dict(op='!=',a=const(0),b=const(0),unsigned=False),)
            return False
        if op in ('mul.wide.u32','cvt.u64.u32','shl.b64'):
            if p:self.fail('predicated wide arithmetic unsupported')
            if op=='cvt.u64.u32' and len(a)==2:
                v=self.read(a[1],'int');result=Operand('offset',index=replace(v.value,unsigned=True),scale=1)
            elif op=='mul.wide.u32' and len(a)==3:
                v=self.read(a[1],'int')
                if self.integer(a[2])!=4:self.fail('mul.wide supports four-byte unsigned indexing only')
                result=Operand('offset',index=replace(v.value,unsigned=True),scale=4)
            elif op=='shl.b64' and len(a)==3:
                v=self.read(a[1],'offset')
                if self.integer(a[2])!=2 or v.scale!=1:self.fail('shl.b64 supports conversion to four-byte indexing only')
                result=replace(v,scale=4)
            else:self.fail('invalid atomic PTX wide address instruction')
            # A wide offset zero-extends its source bits, even if a preceding
            # mad.lo.s32 instruction described the same32-bit result as signed.
            result.index=replace(result.index,domain=b.domain(result.index))
            self.write(a[0],result);return True
        if op.startswith(('atom.','red.')):
            returning=op.startswith('atom.')
            if op not in ('atom.global.add.u32','atom.global.add.s32','red.global.add.u32','red.global.add.s32'):self.fail('unsupported atomic instruction/modifier '+op)
            if len(a)!=(3 if returning else 2):self.fail('atomic add operand count differs')
            if returning and a[0]=='_':self.fail('use red.global.add for a nonreturning atomic')
            address=self.address(a[1 if returning else 0]);value=b.vector(self.read(a[2 if returning else 1],'int').value)
            self.record(address,'atomic',p);mask=self.effective_mask(p)
            result=b.intrinsic('llvm.warp32.atomic.add.global.masked','<32 x i32>',[('<32 x i32>',self.byte_address(address)),('<32 x i32>',value.text),('<32 x i32>',mask.text)])
            if returning:self.write(a[0],Operand('int',Value(result,varying=True,unsigned=op.endswith('u32'),uniform=False,domain=unknown(result,op.endswith('u32')))),p)
            return True
        if op.startswith(('ld.global','st.global')):
            load=op.startswith('ld.')
            allowed=('ld.global.u32','ld.global.s32','ld.global.b32','ld.global.nc.u32','ld.global.nc.s32','ld.global.nc.b32') if load else ('st.global.u32','st.global.s32','st.global.b32')
            if op not in allowed or len(a)!=2:self.fail('unsupported atomic-mode global memory instruction '+op)
            address=self.address(a[1 if load else 0]);self.record(address,'read' if load else 'write',p);mask=self.effective_mask(p);bits=self.byte_address(address)
            if load:
                result=b.intrinsic('llvm.warp32.gather.global.masked','<32 x i32>',[('<32 x i32>',bits),('<32 x i32>',mask.text)])
                self.write(a[0],Operand('int',Value(result,varying=True,unsigned=not op.endswith('s32'),uniform=False,domain=unknown(result,not op.endswith('s32')))),p)
            else:
                value=b.vector(self.read(a[1],'int').value);b.intrinsic('llvm.warp32.scatter.global.masked','void',[('<32 x i32>',value.text),('<32 x i32>',bits),('<32 x i32>',mask.text)])
            return True
        return False
    def finish_parameters(self):
        if self.builder.uses_fp:self.fail('PTX atomic mode requires integer execution')
        parameters=[];signature=[]
        for i,p in enumerate(self.parameters):
            q={k:v for k,v in p.items() if k!='accesses'}
            if p['kind']=='pointer':
                if not p['accesses']:self.fail('atomic pointer parameter must be used')
                q['access']='readwrite' if p['accesses']=={'read','write'} else next(iter(p['accesses']))
                q['access_bounds']=self.access_bounds[i];q['cuda_type']=('const ' if q['access']=='read' else '')+'unsigned int *'
            else:q['cuda_type']='int' if q['ptx_type']=='s32' else 'unsigned int'
            parameters.append(q);signature.append(('ptr addrspace(1)' if p['kind']=='pointer' else 'i32')+' %arg'+str(i))
        if not any(q.get('access') in ('write','readwrite') for q in parameters):self.fail('atomic PTX requires an output')
        return signature,parameters
    def attributes(self):return '"warp32-kernel"="v2" "warp32-memory"="elastic-v1" "warp32-atomic"="global-add-v1"'
    def metadata(self,parameters):return {**super().metadata(parameters),'atomic_mode':'global-add-v1','memory_mode':'elastic-v1','atomic_source':'ptx-i32-v1','bounds_contract':'index-interval-v2'}
