"""Strict PTX integer/coalesced-memory subset -> Warp32 ABI v2 vector IR.

64-bit values are symbolic device pointers or bounded byte offsets, never
general i64 data. No PTX operation is implemented by running a CPU kernel.
"""
from dataclasses import dataclass,replace
import re
if __package__:from .cuda_frontend import Converter,Value,CUDAError
else:from cuda_frontend import Converter,Value,CUDAError

class PTXError(ValueError):pass
SYMBOL=r'[A-Za-z_.$][A-Za-z0-9_.$]*'
REGISTER=r'%[A-Za-z_$][A-Za-z0-9_.$]*'

@dataclass
class Operand:
    kind:str
    value:Value|None=None
    bounds:tuple|None=None
    parameter:int|None=None
    index:Value|None=None
    scale:int=1

@dataclass
class Instruction:
    opcode:str
    args:list
    predicate:str|None
    line:int

class PTXConverter:
    def __init__(self,text,data_words=1024):
        if type(data_words) is not int or not 32<=data_words<=1048576 or data_words%32:
            raise PTXError('PTX data_words must be a multiple of 32 in [32,1048576]')
        self.source=text;self.data_words=data_words;self.builder=Converter({'inner':[]})
        self.declared={};self.reg_types={};self.registers={};self.parameters=[];self.labels={};self.instructions=[];self.line=1
    def fail(self,message):raise PTXError(f'PTX line {self.line}: {message}')
    def node(self):return {'kind':'PTX','loc':{'line':self.line}}
    def parse(self):
        text=re.sub(r'/\*.*?\*/',lambda m:' '+ '\n'*m[0].count('\n'),self.source,flags=re.S)
        text=re.sub(r'//[^\n]*','',text)
        entry=re.search(r'(?:\.visible\s+)?\.entry\s+('+SYMBOL+r')\s*\((.*?)\)\s*(.*?)\{',text,re.S)
        if not entry:self.fail('requires one .entry definition with a parameter list')
        header=text[:entry.start()].strip()
        m=re.fullmatch(r'\.version\s+(\d+\.\d+)\s+\.target\s+(sm_\d+)\s+\.address_size\s+(\d+)',header)
        if not m:self.fail('unsupported module directives; require .version/.target/.address_size')
        self.version,self.target,address=m.groups()
        if self.version!='6.0' or self.target!='sm_50' or address!='64':
            self.fail('first PTX subset requires .version 6.0, .target sm_50, .address_size 64')
        self.kernel=entry[1]
        if entry[3].strip():self.fail('entry launch directives are outside this subset')
        params=entry[2].strip()
        for item in params.split(',') if params else []:
            m=re.fullmatch(r'\s*\.param\s+\.(u32|s32|b32|u64|b64)(\s+\.ptr(?:\s+\.global)?(?:\s+\.align\s+([0-9]+))?)?\s+('+SYMBOL+r')\s*',item)
            if not m:self.fail('parameters must be scalar .u32/.s32/.b32 or device pointer .u64/.b64 with optional .ptr [.global] [.align 1/2/4]')
            typ,attributes,alignment,name=m.groups()
            if attributes and (not typ.endswith('64') or alignment and int(alignment) not in (1,2,4)):
                self.fail('pointer attributes require a 64-bit parameter and supported alignment 1/2/4')
            if len(self.parameters)>=8 or any(p['name']==name for p in self.parameters):self.fail('duplicate parameter or more than 8 ABI slots')
            self.parameters.append({'name':name,'kind':'pointer' if typ.endswith('64') else 'i32','ptx_type':typ,'accesses':set()})
        end=text.rfind('}')
        if end<entry.end() or text[end+1:].strip():self.fail('multiple entries or trailing declarations are unsupported')
        body=text[entry.end():end]
        if '{' in body or '}' in body:self.fail('nested PTX scopes are unsupported')
        pos=0
        for match in re.finditer(r'([^;]*);',body):
            chunk=match[1].strip();self.line=text[:entry.end()+match.start()].count('\n')+1;pos=match.end()
            while True:
                label=re.match(r'('+SYMBOL+r')\s*:\s*',chunk)
                if not label:break
                if label[1] in self.labels:self.fail('duplicate label '+label[1])
                self.labels[label[1]]=len(self.instructions);chunk=chunk[label.end():].strip()
            if chunk.startswith('.reg'):
                if self.instructions:self.fail('register declarations must precede instructions')
                reg=re.fullmatch(r'\.reg\s+\.(pred|b32|u32|s32|f32|b64|u64|s64)\s+(.+)',chunk,re.S)
                if not reg:self.fail('unsupported .reg declaration')
                typ,names=reg.groups();bits=1 if typ=='pred' else int(typ[-2:])
                for name in names.split(','):
                    m=re.fullmatch(r'\s*('+REGISTER+r')(?:<(\d+)>)?\s*',name)
                    if not m:self.fail('invalid register declaration')
                    count=int(m[2]) if m[2] else None
                    if count is not None and not 1<=count<=4096:self.fail('register range must be 1..4096')
                    for key in [m[1]+str(i) for i in range(count)] if count is not None else [m[1]]:
                        if key in ('%tid.x','%laneid','%ctaid.x','%ntid.x','%nctaid.x'):self.fail('cannot redeclare a special register '+key)
                        if key in self.declared:self.fail('duplicate register '+key)
                        self.declared[key]=bits;self.reg_types[key]=typ
                continue
            ins=re.fullmatch(r'(?:@(!?'+REGISTER+r')\s+)?([a-z][a-z0-9]*(?:\.[a-z0-9]+)*)\s*(.*?)',chunk,re.S)
            if not ins:self.fail('invalid instruction or unsupported directive: '+chunk[:80])
            pred,opcode,args=ins.groups()
            self.instructions.append(Instruction(opcode,[a.strip() for a in args.split(',')] if args.strip() else [],pred,self.line))
        if body[pos:].strip():self.fail('unterminated PTX statement')
        if not self.instructions or self.instructions[-1].opcode!='ret' or self.instructions[-1].predicate:
            self.fail('entry must end with unconditional ret')

    def integer(self,token):
        m=re.fullmatch(r'([+-]?)(0[xX][0-9a-fA-F]+|0[bB][01]+|0[0-7]*|[1-9][0-9]*)([uU]?)',token)
        if not m:self.fail('expected PTX integer immediate: '+token)
        digits=m[2];base=16 if digits.lower().startswith('0x') else 2 if digits.lower().startswith('0b') else 8 if digits.startswith('0') else 10
        return (-1 if m[1]=='-' else 1)*int(digits,base)
    def special(self,token):
        b=self.builder
        if token in ('%tid.x','%laneid'):
            return Operand('int',Value(b.intrinsic('llvm.warp32.laneid.v32i32','<32 x i32>',[]),varying=True,unsigned=True,base='0',coefficient=1,uniform=False),(0,31))
        names={'%ctaid.x':('blockid',(0,32767)),'%ntid.x':('blockdim',(32,32)),'%nctaid.x':('griddim',(1,32768))}
        if token not in names:return None
        name,bounds=names[token];v=b.intrinsic('llvm.warp32.'+name,'i32',[])
        return Operand('int',Value(v,unsigned=True,base=v,coefficient=0,builtin=name),bounds)
    def read(self,token,kind=None):
        if token.startswith('%'):
            result=self.special(token)
            if result is None:
                if token not in self.declared:self.fail('undeclared/unsupported register '+token)
                if token not in self.registers:self.fail('undefined register '+token)
                result=self.registers[token]
        else:
            n=self.integer(token)
            if not -(1<<31)<=n<1<<32:self.fail('32-bit immediate out of range')
            bits=n&0xffffffff;signed=bits if bits<1<<31 else bits-(1<<32)
            result=Operand('int',self.builder.literal(signed,True),(bits,bits))
        if kind and result.kind!=kind:self.fail('operand type mismatch: expected '+kind+' for '+token)
        return result
    def pred(self,token):
        negate=token.startswith('!');value=self.builder.boolean(self.read(token[1:] if negate else token,'pred').value)
        if negate:
            mask=self.builder.condition_mask(value)
            inverse=self.builder.binary(self.node(),'^',mask,Value(self.builder.splat_literal(-1),varying=True))
            value=self.builder.boolean(inverse)
        return value
    def read_float(self,token):
        if re.fullmatch(r'0[fF][0-9a-fA-F]{8}',token):return Operand('float',self.builder.float_bits(int(token[2:],16)))
        if not token.startswith('%') or self.declared.get(token)!=32:self.fail('FP32 operand requires a 32-bit register or exact 0fXXXXXXXX literal')
        value=self.read(token)
        if value.kind=='float':return value
        if value.kind=='int' and self.reg_types.get(token) in ('b32','f32'):
            bits=self.builder.vector(value.value);self.builder.uses_fp=True
            return Operand('float',Value(self.builder.emit('bitcast <32 x i32> '+bits.text+' to <32 x float>'),kind='float',varying=True,uniform=bits.uniform))
        self.fail('incompatible FP32 register operand')
    def effective_mask(self,predicate):
        if not predicate:return self.builder.mask
        return self.builder.binary(self.node(),'&',self.builder.mask,self.builder.condition_mask(self.pred(predicate)))
    def write(self,token,value,predicate=None):
        bits={'int':32,'float':32,'pred':1,'pointer':64,'offset':64}[value.kind]
        if self.declared.get(token)!=bits:self.fail('destination register width mismatch: '+token)
        if predicate:
            if value.kind not in ('int','float','pred'):self.fail('predicated address writes unsupported')
            if token not in self.registers:self.fail('predicated write requires a previously defined destination')
            old=self.registers[token]
            if old.kind!=value.kind:self.fail('predicated write changes register type')
            condition=self.builder.boolean(self.effective_mask(predicate))
            value=Operand(value.kind,self.builder.merge_local(condition,value.value,old.value),None)
        self.registers[token]=value
    def binary(self,op,left,right,unsigned=True):
        a=self.read(left,'int');b=self.read(right,'int')
        av=replace(a.value,unsigned=unsigned);bv=replace(b.value,unsigned=unsigned)
        if op in ('<<','>>'):
            # PTX shifts clamp the complete unsigned count to32. LLVM shifts
            # require counts<32: mask the computed shift and select the total
            # PTX result separately, keeping poison out of every evaluated op.
            constant=(int(bv.text)&0xffffffff) if re.fullmatch('-?[0-9]+',bv.text) else None
            if constant is not None and constant<32:value=self.builder.binary(self.node(),op,av,bv)
            else:
                fallback=self.builder.binary(self.node(),'>>',av,self.builder.literal(31)) if op=='>>' and not unsigned else self.builder.literal(0)
                if constant is not None:value=fallback
                else:
                    safe=self.builder.binary(self.node(),'&',bv,self.builder.literal(31,True))
                    shifted=self.builder.binary(self.node(),op,av,safe)
                    valid=self.builder.binary(self.node(),'<',replace(bv,unsigned=True),self.builder.literal(32,True))
                    value=self.builder.merge_local(valid,shifted,fallback)
        else:value=self.builder.binary(self.node(),op,av,bv)
        bounds=None
        if a.bounds is not None and b.bounds is not None:
            lo,hi=a.bounds;bl,bh=b.bounds
            if op=='+':bounds=(lo+bl,hi+bh)
            elif op=='-' and lo>=bh:bounds=(lo-bh,hi-bl)
            elif op=='*':bounds=(lo*bl,hi*bh)
            elif op=='<<' and bl==bh and 0<=bl<32:bounds=(lo<<bl,hi<<bl)
            if bounds is not None and not 0<=bounds[0]<=bounds[1]<1<<32:bounds=None
        return Operand('int',value,bounds)
    def address_add(self,a,b):
        if a.kind=='offset' and b.kind=='pointer':a,b=b,a
        if a.kind!='pointer' or b.kind!='offset' or b.scale!=4:self.fail('64-bit add must be pointer + bounded four-byte element offset')
        if a.bounds is None or b.bounds is None:self.fail('unbounded address arithmetic is unsupported')
        bounds=(a.bounds[0]+b.bounds[0],a.bounds[1]+b.bounds[1])
        if bounds[0]<0 or 4*(bounds[1]+self.data_words)>=1<<32:self.fail('64-bit address cannot be represented without truncation')
        index=self.builder.binary(self.node(),'+',a.index,b.index)
        return Operand('pointer',parameter=a.parameter,index=index,bounds=bounds)
    def memory(self,token):
        m=re.fullmatch(r'\[\s*('+REGISTER+r')(?:\s*\+\s*([0-9a-fA-FxXuU]+))?\s*\]',token)
        if not m:self.fail('memory operand must be [pointer] or [pointer+constant]')
        address=self.read(m[1],'pointer')
        if m[2]:
            offset=self.integer(m[2])
            if offset<0 or offset%4:self.fail('memory byte offset must be nonnegative and four-byte aligned')
            address=self.address_add(address,Operand('offset',index=self.builder.literal(offset//4,True),bounds=(offset//4,offset//4),scale=4))
        index=address.index
        if index.coefficient!=1 or index.base is None:self.fail('global address must be contiguous uniform_base + lane (no gather/scatter)')
        if address.bounds is None or 4*(address.bounds[1]+self.data_words)>=1<<32:self.fail('global address may truncate 64-bit arithmetic')
        ptr=self.builder.emit(f'getelementptr i32, ptr addrspace(1) %arg{address.parameter}, i32 {index.base}')
        return ptr,address.parameter
    def custom_instruction(self,ins,position):return False
    def finish_parameters(self):
        signature=[];parameters=[]
        for i,param in enumerate(self.parameters):
            p={k:v for k,v in param.items() if k!='accesses'}
            if p['kind']=='pointer':
                if len(param['accesses'])!=1:self.fail('pointer parameters must be exclusively read or written')
                p['access']=next(iter(param['accesses']));p['cuda_type']=('const ' if p['access']=='read' else '')+('float *' if param.get('data_type')=='f32' else 'unsigned int *')
            else:p['cuda_type']='int' if p['ptx_type']=='s32' else 'unsigned int'
            parameters.append(p);signature.append(('ptr addrspace(1)' if p['kind']=='pointer' else 'i32')+' %arg'+str(i))
        if not any(p.get('access')=='write' for p in parameters):self.fail('kernel must have an array output')
        return signature,parameters
    def attributes(self):return '"warp32-kernel"="v2"'+(' "warp32-memory"="elastic-v1" "warp32-fp"="fp32-rne-v1"' if self.builder.uses_fp else '')
    def metadata(self,parameters):
        return {'kernel':self.kernel,'mangled_name':self.kernel,'parameters':parameters,'subset':'warp32-ptx-v1',
                'ptx_version':self.version,'ptx_target':self.target,'ptx_address_bits':64,'device_pointer_bits':32}
    def translate(self):
        self.parse();b=self.builder
        for position,ins in enumerate(self.instructions):
            self.line=ins.line;op=ins.opcode;a=ins.args;p=ins.predicate
            if self.custom_instruction(ins,position):continue
            if op in ('bra','bra.uni'):
                if len(a)!=1 or self.labels.get(a[0])!=len(self.instructions)-1 or self.labels[a[0]]<=position:
                    self.fail('only forward branches to the final ret are supported')
                if op=='bra.uni' and p and not self.pred(p).uniform:self.fail('bra.uni predicate must be lane-uniform')
                if p:b.mask=b.binary(self.node(),'&',b.mask,b.condition_mask(self.pred(('' if p.startswith('!') else '!')+p.lstrip('!'))))
                else:b.mask=Value(b.splat_literal(0),varying=True)
                continue
            if op=='ret':
                if a:self.fail('ret takes no operands')
                if p:b.mask=b.binary(self.node(),'&',b.mask,b.condition_mask(self.pred(('' if p.startswith('!') else '!')+p.lstrip('!'))))
                elif position!=len(self.instructions)-1:self.fail('unconditional early ret unsupported')
                continue
            if op in ('ld.param.u32','ld.param.s32','ld.param.b32','ld.param.u64','ld.param.b64'):
                if p or len(a)!=2:self.fail('ld.param requires two operands and no predicate')
                symbol=re.fullmatch(r'\[('+SYMBOL+r')\]',a[1])
                names=[x['name'] for x in self.parameters]
                if not symbol or symbol[1] not in names:self.fail('unknown parameter or unsupported parameter offset')
                slot=names.index(symbol[1]);param=self.parameters[slot]
                if op[-2:]!=param['ptx_type'][-2:]:self.fail('parameter load width mismatch')
                v=Operand('pointer',parameter=slot,index=b.literal(0,True),bounds=(0,0)) if param['kind']=='pointer' else Operand('int',Value('%arg'+str(slot),unsigned=not op.endswith('s32'),base='%arg'+str(slot),coefficient=0),(0,(1<<32)-1))
                self.write(a[0],v);continue
            if op in ('mov.u32','mov.b32','mov.s32','mov.u64','mov.b64'):
                if len(a)!=2:self.fail('mov requires two operands')
                v=self.read(a[1]);wide=op.endswith('64')
                if op=='mov.b32' and v.kind=='float':
                    value=b.data(v.value);v=Operand('int',Value(b.emit('bitcast <32 x float> '+value.text+' to <32 x i32>'),varying=True,uniform=value.uniform))
                if wide and v.kind=='int':
                    if v.bounds is None or v.bounds[0]!=v.bounds[1]:self.fail('64-bit mov supports symbolic pointers or constant offsets')
                    v=Operand('offset',index=v.value,bounds=v.bounds,scale=1)
                if not wide and v.kind!='int':self.fail('32-bit mov requires integer value')
                self.write(a[0],v,p);continue
            if op=='mov.f32':
                if len(a)!=2:self.fail('mov.f32 requires two operands')
                self.write(a[0],self.read_float(a[1]),p);continue
            if op in ('add.f32','add.rn.f32','sub.f32','sub.rn.f32','mul.f32','mul.rn.f32'):
                if len(a)!=3:self.fail('FP32 arithmetic requires three operands')
                left=self.read_float(a[1]);right=self.read_float(a[2]);operator={'add':'+','sub':'-','mul':'*'}[op.split('.')[0]]
                self.write(a[0],Operand('float',b.binary(self.node(),operator,left.value,right.value)),p);continue
            if op=='fma.rn.f32':
                if len(a)!=4:self.fail('fma.rn.f32 requires four operands')
                values=[b.data(self.read_float(x).value) for x in a[1:]];b.uses_fp=True
                result=b.intrinsic('llvm.fma.v32f32','<32 x float>',[('<32 x float>',v.text) for v in values])
                self.write(a[0],Operand('float',Value(result,kind='float',varying=True,uniform=all(v.uniform for v in values))),p);continue
            if op=='neg.f32':
                if len(a)!=2:self.fail('neg.f32 requires two operands')
                value=b.data(self.read_float(a[1]).value);b.uses_fp=True
                self.write(a[0],Operand('float',replace(value,text=b.emit('fneg <32 x float> '+value.text))),p);continue
            if op=='cvta.to.global.u64':
                if len(a)!=2 or p:self.fail('cvta requires two operands, no predicate')
                self.write(a[0],self.read(a[1],'pointer'));continue
            if op in ('mul.wide.u32','cvt.u64.u32','shl.b64'):
                if p:self.fail('predicated wide arithmetic unsupported')
                if op=='cvt.u64.u32' and len(a)==2:
                    v=self.read(a[1],'int');result=Operand('offset',index=v.value,bounds=v.bounds,scale=1)
                elif op=='mul.wide.u32' and len(a)==3:
                    v=self.read(a[1],'int');scale=self.integer(a[2])
                    if scale!=4:self.fail('mul.wide currently supports four-byte indexing only')
                    result=Operand('offset',index=v.value,bounds=v.bounds,scale=scale)
                elif op=='shl.b64' and len(a)==3:
                    v=self.read(a[1],'offset');shift=self.integer(a[2])
                    if shift!=2 or v.scale!=1:self.fail('shl.b64 supports conversion to four-byte element offsets only')
                    result=replace(v,scale=4)
                else:self.fail('invalid wide address instruction')
                if result.bounds is None or result.bounds[1]*result.scale>=1<<32:self.fail('wide offset is unbounded or would truncate')
                self.write(a[0],result);continue
            if op in ('add.s64','add.u64'):
                if len(a)!=3 or p:self.fail('64-bit address add requires three operands, no predicate')
                self.write(a[0],self.address_add(self.read(a[1]),self.read(a[2])));continue
            simple={'add':'+','sub':'-','and':'&','or':'|','xor':'^','mul':'*','shl':'<<','shr':'>>'}
            match=re.fullmatch(r'(add|sub|and|or|xor|shl|shr)\.(u32|s32|b32)|mul\.lo\.(u32|s32)',op)
            if match:
                if len(a)!=3:self.fail('integer binary instruction requires three operands')
                name=op.split('.')[0]
                if name!='shr' and (name in ('and','or','xor','shl'))!=op.endswith('b32'):self.fail('invalid integer instruction type suffix')
                self.write(a[0],self.binary(simple[name],a[1],a[2],not op.endswith('s32')),p);continue
            if op in ('mad.lo.u32','mad.lo.s32'):
                if len(a)!=4:self.fail('mad.lo requires four operands')
                temp=self.binary('*',a[1],a[2],not op.endswith('s32'));name='%__ptx_product'
                if name in self.declared:self.fail('reserved register collision')
                self.declared[name]=32;self.registers[name]=temp
                result=self.binary('+',name,a[3],not op.endswith('s32'));del self.registers[name];del self.declared[name]
                self.write(a[0],result,p);continue
            match=re.fullmatch(r'setp\.(eq|ne|lt|le|gt|ge)\.(u32|s32|b32)',op)
            if match:
                if len(a)!=3:self.fail('setp requires three operands')
                if match[2]=='b32' and match[1] not in ('eq','ne'):self.fail('b32 setp supports eq/ne only')
                cc={'eq':'==','ne':'!=','lt':'<','le':'<=','gt':'>','ge':'>='}[match[1]]
                v=self.binary(cc,a[1],a[2],match[2]!='s32');self.write(a[0],Operand('pred',v.value),p);continue
            if op in ('selp.u32','selp.s32','selp.b32','selp.f32'):
                if len(a)!=4:self.fail('selp requires four operands')
                c=self.pred(a[3]);floating=op.endswith('f32')
                yes=self.read_float(a[1]) if floating else self.read(a[1],'int');no=self.read_float(a[2]) if floating else self.read(a[2],'int')
                self.write(a[0],Operand('float' if floating else 'int',b.merge_local(c,yes.value,no.value)),p);continue
            if op in ('ld.global.u32','ld.global.s32','ld.global.b32','ld.global.nc.u32','ld.global.nc.s32','ld.global.nc.b32','ld.global.f32','ld.global.nc.f32'):
                if len(a)!=2:self.fail('global load requires two operands')
                ptr,param=self.memory(a[1]);mask=self.effective_mask(p);self.parameters[param]['accesses'].add('read')
                v=b.intrinsic('llvm.warp32.load.global.masked.v32i32.p1','<32 x i32>',[('ptr addrspace(1)',ptr),('<32 x i32>',mask.text)])
                floating=op.endswith('f32')
                if floating:
                    b.uses_fp=True;self.parameters[param]['data_type']='f32';v=b.emit('bitcast <32 x i32> '+v+' to <32 x float>')
                self.write(a[0],Operand('float' if floating else 'int',Value(v,kind='float' if floating else 'int',varying=True,unsigned=not floating and not op.endswith('s32'),uniform=False)),p);continue
            if op in ('st.global.u32','st.global.s32','st.global.b32','st.global.f32'):
                if len(a)!=2:self.fail('global store requires two operands')
                ptr,param=self.memory(a[0]);floating=op.endswith('f32');value=b.data(self.read_float(a[1]).value) if floating else b.vector(self.read(a[1],'int').value);mask=self.effective_mask(p)
                if floating:
                    b.uses_fp=True;self.parameters[param]['data_type']='f32';value=Value(b.emit('bitcast <32 x float> '+value.text+' to <32 x i32>'),varying=True,uniform=value.uniform)
                self.parameters[param]['accesses'].add('write')
                b.intrinsic('llvm.warp32.store.global.masked.v32i32.p1','void',[('<32 x i32>',value.text),('ptr addrspace(1)',ptr),('<32 x i32>',mask.text)]);continue
            self.fail('unsupported instruction/modifier '+op)
        signature,parameters=self.finish_parameters();attributes=self.attributes()
        ir='\n'.join(sorted(b.declarations))+'\n\ndefine void @'+self.kernel+'('+', '.join(signature)+') #0 {\n'+'\n'.join(b.lines)+'\n  ret void\n}\nattributes #0={'+attributes+'}\n'
        return ir,self.metadata(parameters)

def convert_ptx(text,data_words=1024,atomic_mode='none'):
    try:
        if atomic_mode=='none':converter=PTXConverter(text,data_words)
        elif atomic_mode=='global-add-v1':
            if __package__:from .ptx_atomic_frontend import PTXAtomicConverter
            else:from ptx_atomic_frontend import PTXAtomicConverter
            converter=PTXAtomicConverter(text,data_words)
        else:raise PTXError('Unknown PTX atomic execution mode')
        return converter.translate()
    except CUDAError as error:raise PTXError(str(error)) from error
