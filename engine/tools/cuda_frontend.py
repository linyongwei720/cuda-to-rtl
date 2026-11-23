"""Typed Clang CUDA AST to the explicit Warp32 v2 vector IR subset."""
from dataclasses import dataclass,replace
import re,struct

class CUDAError(ValueError):pass

@dataclass
class Value:
    text:str
    kind:str='int'
    varying:bool=False
    unsigned:bool=False
    base:str|None=None
    coefficient:int|None=None
    parameter:int|None=None
    builtin:str|None=None
    # Semantic lane uniformity is independent of scalar/vector IR storage.
    uniform:bool=True
    address_space:int=1
    domain:object=None
    guards:tuple=()
    pointer_offset:object=None

class Converter:
    def __init__(self,ast,block_threads=32,simt_mode='none'):
        if type(block_threads) is not int or block_threads not in (32,64):raise CUDAError('block_threads must be32 or64')
        self.block_threads=block_threads;self.shared_words=0;self.uses_fp=False
        self.ast=ast;self.lines=[];self.declarations=set();self.counter=0;self.env={};self.parameters=[];self.access={}
        self.mask=Value(self.splat_literal(-1),varying=True)
        self.local_types={};self.block=None;self.block_counter=0
        self.simt_mode=simt_mode;self.structured_regions=0;self.structured_open=False;self.uses_uniform_loops=False
        self.uses_predicate_reduction=False
        self.builtins={n['id']:n['name'] for n in ast.get('inner',[]) if n.get('kind')=='VarDecl' and
            n.get('name') in ('threadIdx','blockIdx','blockDim','gridDim') and any(x.get('kind')=='CUDADeviceAttr' for x in n.get('inner',[]))}
        self.barriers={n['id'] for n in ast.get('inner',[]) if n.get('kind')=='FunctionDecl' and n.get('name')=='__syncthreads' and
            n.get('type',{}).get('qualType')=='void ()' and
            {'BuiltinAttr','CUDADeviceAttr'}<={x.get('kind') for x in n.get('inner',[])} and
            not any(x.get('kind')=='CompoundStmt' for x in n.get('inner',[]))}

    @staticmethod
    def splat_literal(x):return '<'+', '.join(['i32 '+str(x)]*32)+'>'
    def fail(self,node,message):
        loc=node.get('range',{}).get('begin',{});line=loc.get('line') or node.get('loc',{}).get('line')
        raise CUDAError(('line '+str(line)+': ' if line else '')+message+' ['+node.get('kind','AST')+']')
    def emit(self,text):
        name='%w'+str(self.counter);self.counter+=1;self.lines.append('  '+name+' = '+text);return name
    def intrinsic(self,name,result,args):
        types=','.join(t for t,v in args);self.declarations.add(f'declare {result} @{name}({types})')
        call=f'call {result} @{name}('+', '.join(t+' '+v for t,v in args)+')'
        if result=='void':self.lines.append('  '+call);return None
        return self.emit(call)
    def literal(self,n,unsigned=False):return Value(str(n),unsigned=unsigned,base=str(n),coefficient=0)
    def float_bits(self,bits):
        self.uses_fp=True;bits&=0xffffffff;signed=bits if bits<0x80000000 else bits-(1<<32)
        return Value(self.emit('bitcast <32 x i32> '+self.splat_literal(signed)+' to <32 x float>'),kind='float',varying=True)
    def float_literal(self,value):
        bits=struct.unpack('<I',struct.pack('<f',float(value)))[0]
        return self.float_bits(bits)
    def data(self,v):
        return self.vector(v if v.kind=='float' else self.integer(v))
    @staticmethod
    def data_type(v):return '<32 x float>' if v.kind=='float' else '<32 x i32>'
    def vector(self,v):
        if v.varying:return v
        if v.kind!='int':raise CUDAError('Only uniform i32 values can be broadcast')
        if re.fullmatch('-?[0-9]+',v.text):return replace(v,text=self.splat_literal(int(v.text)),varying=True,base=v.text,coefficient=0)
        text=self.intrinsic('llvm.warp32.splat.v32i32','<32 x i32>',[('i32',v.text)])
        return replace(v,text=text,varying=True)
    def integer(self,v):
        if v.kind=='int':return v
        if v.kind!='bool':raise CUDAError('Pointer/data type mismatch')
        return Value(self.emit('zext <32 x i1> '+v.text+' to <32 x i32>'),varying=True,uniform=v.uniform)
    def boolean(self,v):
        if v.kind=='bool':return v
        v=self.vector(self.integer(v))
        return Value(self.emit('icmp ne <32 x i32> '+v.text+', zeroinitializer'),kind='bool',varying=True,uniform=v.uniform)
    def condition_mask(self,v):
        b=self.boolean(v)
        return Value(self.emit('sext <32 x i1> '+b.text+' to <32 x i32>'),varying=True,uniform=b.uniform)
    def uniform_binary(self,op,a,b):
        if op=='add' and b=='0':return a
        if op in ('add','sub') and b=='0':return a
        if op=='add' and a=='0':return b
        return self.emit(op+' i32 '+a+', '+b)
    def binary(self,node,op,a,b):
        if a.kind=='float' or b.kind=='float':
            if a.kind!=b.kind or op not in ('+','-','*'):self.fail(node,'FP32 supports same-type add/subtract/multiply; comparisons and numeric conversions are unsupported')
            self.uses_fp=True;a=self.data(a);b=self.data(b)
            if op=='-':b=replace(b,text=self.emit('fneg <32 x float> '+b.text))
            operation='fmul' if op=='*' else 'fadd'
            return Value(self.emit(operation+' <32 x float> '+a.text+', '+b.text),kind='float',varying=True,uniform=a.uniform and b.uniform)
        a=self.integer(a);b=self.integer(b)
        if op in ('&&','||'):
            # Memory under the RHS of short circuit expressions is outside the subset.
            self.fail(node,'short-circuit expressions are unsupported; use nested if')
        comparisons={'==':'eq','!=':'ne','<':'lt','<=':'le','>':'gt','>=':'ge'}
        if op in comparisons:
            va,vb=self.vector(a),self.vector(b);cc=comparisons[op]
            if cc not in ('eq','ne'):cc=('u' if a.unsigned else 's')+cc
            return Value(self.emit(f'icmp {cc} <32 x i32> {va.text}, {vb.text}'),kind='bool',varying=True,uniform=a.uniform and b.uniform)
        mapping={'+':'add','-':'sub','&':'and','|':'or','^':'xor','<<':'shl','>>':'lshr' if a.unsigned else 'ashr','*':'mul'}
        if op not in mapping:self.fail(node,'unsupported integer operation '+op)
        operation=mapping[op];varying=a.varying or b.varying
        if operation in ('shl','mul'):
            if operation=='mul' and a.builtin=='blockdim':a,b=b,a
            if operation=='mul' and re.fullmatch('[0-9]+',a.text):a,b=b,a
        if operation in ('shl','lshr','ashr') and re.fullmatch('-?[0-9]+',b.text) and not 0<=int(b.text)<32:
            self.fail(node,'constant shift count must be0..31')
        if varying:
            va,vb=self.vector(a),self.vector(b);text=self.emit(operation+' <32 x i32> '+va.text+', '+vb.text)
            base=coefficient=None
            if operation in ('add','sub') and a.coefficient is not None and b.coefficient is not None:
                base=self.uniform_binary(operation,a.base,b.base);coefficient=a.coefficient+(b.coefficient if operation=='add' else -b.coefficient)
            return Value(text,varying=True,unsigned=a.unsigned,base=base,coefficient=coefficient,uniform=a.uniform and b.uniform)
        text=self.uniform_binary(operation,a.text,b.text)
        return Value(text,unsigned=a.unsigned,base=text,coefficient=0)

    def unwrap(self,node):
        while node.get('kind') in ('ParenExpr','ExprWithCleanups','ConstantExpr'):
            node=node['inner'][0]
        return node
    def address(self,node):
        node=self.unwrap(node)
        if node.get('kind')!='ArraySubscriptExpr':self.fail(node,'only array element stores/loads are supported')
        pointer=self.expr(node['inner'][0]);index=self.integer(self.expr(node['inner'][1]))
        if pointer.kind!='pointer' or (pointer.parameter is None and pointer.address_space!=3):self.fail(node,'memory base must be a kernel pointer parameter or shared array')
        if index.coefficient!=1 or index.base is None:self.fail(node,'memory index must be uniform_base + threadIdx.x (no gather/scatter)')
        result=self.emit(f'getelementptr i32, ptr addrspace({pointer.address_space}) {pointer.text}, i32 {index.base}')
        return result,pointer.parameter
    def expr(self,node):
        node=self.unwrap(node);kind=node.get('kind');children=node.get('inner',[])
        if kind in ('ImplicitCastExpr','CStyleCastExpr','CXXStaticCastExpr'):
            cast=node.get('castKind');v=self.expr(children[0]);typ=node.get('type',{}).get('qualType','')
            if cast=='ArrayToPointerDecay' and v.kind=='pointer' and v.address_space==3:return v
            if cast in ('LValueToRValue','NoOp'):
                if typ in ('unsigned int','unsigned'):v=replace(v,unsigned=True)
                elif typ=='int':v=replace(v,unsigned=False)
                return v
            if cast=='IntegralCast' and typ in ('int','unsigned int','unsigned'):
                return replace(self.integer(v),unsigned=typ!='int')
            if cast=='IntegralToBoolean':return self.boolean(v)
            if cast=='IntegralToFloating' and typ=='float' and v.kind=='int' and re.fullmatch('-?[0-9]+',v.text):
                n=int(v.text);return self.float_literal(n&0xffffffff if v.unsigned else n)
            self.fail(node,'unsupported cast '+str(cast))
        if kind=='FloatingLiteral':
            if node.get('type',{}).get('qualType')!='float':self.fail(node,'FP32 literals require float type (use the f suffix); double is unsupported')
            return self.float_literal(node['value'])
        if kind=='IntegerLiteral':
            typ=node.get('type',{}).get('qualType')
            if typ not in ('int','unsigned int'):self.fail(node,'only 32-bit integer literals are supported')
            n=int(node['value']);n=n if n<=0x7fffffff else n-0x100000000
            return self.literal(n,typ=='unsigned int')
        if kind=='CXXBoolLiteralExpr':
            return Value('<'+', '.join(['i1 '+str(node['value']).lower()]*32)+'>',kind='bool',varying=True)
        if kind=='DeclRefExpr':
            key=node['referencedDecl']['id']
            if key not in self.env:self.fail(node,'reference is not a supported kernel parameter/local')
            return self.env[key]
        if kind=='MemberExpr':
            if node.get('name')!='x':self.fail(node,'only one-dimensional builtin .x is supported')
            base=self.unwrap(children[0])
            while base.get('kind')=='ImplicitCastExpr':base=self.unwrap(base['inner'][0])
            ref=base.get('referencedDecl',{});name=ref.get('name')
            if base.get('kind')!='DeclRefExpr' or ref.get('id') in self.env or self.builtins.get(ref.get('id'))!=name:
                self.fail(node,'member access must refer to a CUDA builtin')
            if name=='threadIdx':
                text=self.intrinsic('llvm.warp32.laneid.v32i32','<32 x i32>',[])
                base='0'
                if self.block_threads==64:
                    warp=self.intrinsic('llvm.warp32.warpid','i32',[])
                    base=self.emit('shl i32 '+warp+', 5')
                    broadcast=self.intrinsic('llvm.warp32.splat.v32i32','<32 x i32>',[('i32',base)])
                    text=self.emit('add <32 x i32> '+text+', '+broadcast)
                return Value(text,varying=True,unsigned=True,base=base,coefficient=1,uniform=False)
            intrinsic={'blockIdx':'blockid','blockDim':'blockdim','gridDim':'griddim'}[name]
            text=self.intrinsic('llvm.warp32.'+intrinsic,'i32',[])
            return Value(text,unsigned=True,base=text,coefficient=0,builtin=intrinsic)
        if kind=='BinaryOperator':
            if node.get('opcode')=='=':self.fail(node,'assignment is only supported as an array store statement')
            return self.binary(node,node['opcode'],self.expr(children[0]),self.expr(children[1]))
        if kind=='UnaryOperator':
            v=self.expr(children[0]);op=node.get('opcode')
            if v.kind=='float':
                if op=='+':return v
                if op=='-':return replace(v,text=self.emit('fneg <32 x float> '+self.data(v).text))
                self.fail(node,'unsupported FP32 unary operator')
            v=self.integer(v)
            if op=='!':
                v=self.vector(v);return Value(self.emit('icmp eq <32 x i32> '+v.text+', zeroinitializer'),kind='bool',varying=True,uniform=v.uniform)
            if op=='+':return v
            if op=='-':return self.binary(node,'-',self.literal(0,v.unsigned),v)
            if op=='~':return self.binary(node,'^',v,self.literal(-1,v.unsigned))
            self.fail(node,'unsupported unary operator '+str(op))
        if kind=='ConditionalOperator':
            c=self.boolean(self.expr(children[0]));parent=self.mask
            # CUDA evaluates only the selected operand. Predication must also
            # cover loads in each operand, not just the final SELECT result.
            condition=self.condition_mask(c)
            try:
                self.mask=self.binary(node,'&',parent,condition)
                a=self.data(self.expr(children[1]))
                inverse=self.binary(node,'^',condition,Value(self.splat_literal(-1),varying=True))
                self.mask=self.binary(node,'&',parent,inverse)
                b=self.data(self.expr(children[2]))
            finally:
                self.mask=parent
            if a.kind!=b.kind:self.fail(node,'conditional operands must have the same data type')
            typ=self.data_type(a)
            return Value(self.emit(f'select <32 x i1> {c.text}, {typ} {a.text}, {typ} {b.text}'),kind=a.kind,varying=True,unsigned=a.unsigned,uniform=c.uniform and a.uniform and b.uniform)
        if kind=='ArraySubscriptExpr':
            pointer,param=self.address(node)
            if param is not None:self.access[param].add('read')
            space=3 if param is None else 1;memory='shared' if space==3 else 'global'
            text=self.intrinsic(f'llvm.warp32.load.{memory}.masked.v32i32.p{space}','<32 x i32>',[(f'ptr addrspace({space})',pointer),('<32 x i32>',self.mask.text)])
            if node['type']['qualType'].replace('const ','')=='float':
                self.uses_fp=True
                return Value(self.emit('bitcast <32 x i32> '+text+' to <32 x float>'),kind='float',varying=True,uniform=False)
            return Value(text,varying=True,unsigned='unsigned' in node['type']['qualType'],uniform=False)
        self.fail(node,'unsupported CUDA expression')

    def local_target(self,node):
        node=self.unwrap(node)
        if node.get('kind')!='DeclRefExpr':self.fail(node,'updates require a local integer variable')
        key=node['referencedDecl']['id']
        if key not in self.env or key not in self.local_types:self.fail(node,'updates require a local integer variable, not a kernel parameter')
        if 'const' in self.local_types[key]:self.fail(node,'cannot update const local')
        return key

    def coerce_local(self,key,value):
        typ=self.local_types[key]
        if 'bool' in typ:return self.boolean(value)
        if typ.replace('const ','')=='float':
            if value.kind!='float':raise CUDAError('FP32 local requires a float value; numeric conversions are unsupported')
            return value
        return replace(self.integer(value),unsigned='unsigned' in typ)

    def merge_local(self,condition,a,b):
        if a==b:return a
        a=self.data(a);b=self.data(b)
        if a.kind!=b.kind:raise CUDAError('Local merge data type mismatch')
        typ=self.data_type(a)
        return Value(self.emit(f'select <32 x i1> {condition.text}, {typ} {a.text}, {typ} {b.text}'),
                     kind=a.kind,varying=True,unsigned=a.unsigned,uniform=condition.uniform and a.uniform and b.uniform)

    def uniform_expr(self,node,flags):
        """Side-effect-free conservative analysis, used before emitting loop PHIs."""
        node=self.unwrap(node);kind=node.get('kind');children=node.get('inner',[])
        if kind in ('IntegerLiteral','FloatingLiteral','CXXBoolLiteralExpr'):return True
        if kind=='DeclRefExpr':return flags.get(node['referencedDecl']['id'],False)
        if kind=='MemberExpr':
            base=self.unwrap(children[0])
            while base.get('kind')=='ImplicitCastExpr':base=self.unwrap(base['inner'][0])
            return self.builtins.get(base.get('referencedDecl',{}).get('id')) in ('blockIdx','blockDim','gridDim')
        if kind in ('ImplicitCastExpr','CStyleCastExpr','CXXStaticCastExpr','UnaryOperator'):
            return bool(children) and self.uniform_expr(children[0],flags)
        if kind in ('BinaryOperator','ConditionalOperator'):
            return all(self.uniform_expr(c,flags) for c in children)
        return False

    def updated_locals(self,node):
        result=set();kind=node.get('kind');children=node.get('inner',[])
        if (kind=='BinaryOperator' and node.get('opcode')=='=') or kind=='CompoundAssignOperator' or (kind=='UnaryOperator' and node.get('opcode') in ('++','--')):
            target=self.unwrap(children[0])
            if target.get('kind')=='DeclRefExpr':result.add(target['referencedDecl']['id'])
        for child in children:result.update(self.updated_locals(child))
        return result

    def analyze_updates(self,node,flags,divergent=False):
        kind=node.get('kind');children=node.get('inner',[])
        if kind=='CompoundStmt':
            keys=set(flags)
            for child in children:self.analyze_updates(child,flags,divergent)
            for key in set(flags)-keys:del flags[key]
        elif kind=='DeclStmt':
            for decl in children:
                flags[decl['id']]=bool(decl.get('inner')) and self.uniform_expr(decl['inner'][-1],flags)
        elif kind=='IfStmt':
            branch_divergent=divergent or not self.uniform_expr(children[0],flags)
            before=flags.copy();yes=before.copy();no=before.copy()
            self.analyze_updates(children[1],yes,branch_divergent)
            if len(children)==3:self.analyze_updates(children[2],no,branch_divergent)
            for key in before:flags[key]=yes.get(key,False) and no.get(key,False)
        elif (kind=='BinaryOperator' and node.get('opcode')=='=') or kind=='CompoundAssignOperator':
            target=self.unwrap(children[0])
            if target.get('kind')=='DeclRefExpr':
                key=target['referencedDecl']['id'];value=self.uniform_expr(children[1],flags)
                if kind=='CompoundAssignOperator':value=value and flags.get(key,False)
                flags[key]=value and not divergent
        elif kind=='UnaryOperator' and node.get('opcode') in ('++','--'):
            target=self.unwrap(children[0])
            if target.get('kind')=='DeclRefExpr':
                key=target['referencedDecl']['id'];flags[key]=flags.get(key,False) and not divergent
        else:
            # Nested loop bodies participate in the enclosing fixed point too.
            for child in children:self.analyze_updates(child,flags,divergent)

    def new_block(self,prefix):
        name=prefix+str(self.block_counter);self.block_counter+=1;return name
    def label(self,name):self.lines.append(name+':');self.block=name
    def zero_literal(self,node):
        node=self.unwrap(node)
        while node.get('kind') in ('ImplicitCastExpr','CStyleCastExpr','CXXStaticCastExpr'):
            node=self.unwrap(node['inner'][0])
        return (node.get('kind')=='IntegerLiteral' and int(node['value'])==0) or (node.get('kind')=='CXXBoolLiteralExpr' and not node['value'])
    def loop_branch(self,node,yes,no):
        # Preserve a canonical zero test instead of materializing a vector
        # compare, zext, AND 1 and another scalar comparison.
        test=self.unwrap(node);predicate='ne'
        if test.get('kind')=='ImplicitCastExpr' and test.get('castKind')=='IntegralToBoolean':
            test=self.unwrap(test['inner'][0])
        if test.get('kind')=='BinaryOperator' and test.get('opcode') in ('==','!='):
            left,right=test['inner'];op=test['opcode']
            if self.zero_literal(right):test=left;predicate='eq' if op=='==' else 'ne'
            elif self.zero_literal(left):test=right;predicate='eq' if op=='==' else 'ne'
        value=self.expr(test)
        if not value.uniform:self.fail(node,'loop condition must be lane-uniform on every iteration (including backedge updates)')
        constant=None
        if value.kind=='int':
            if re.fullmatch('-?[0-9]+',value.text):constant=int(value.text)&0xffffffff
            elif value.coefficient==0 and value.base is not None and re.fullmatch('-?[0-9]+',value.base):constant=int(value.base)&0xffffffff
        elif value.kind=='bool' and value.text.startswith('<i1 '):
            elements=set(value.text[1:-1].split(', '))
            if elements=={'i1 true'}:constant=1
            elif elements=={'i1 false'}:constant=0
        if constant is not None:
            taken=(constant==0) if predicate=='eq' else (constant!=0)
            # Keep both CFG edges until LLVM folds the constant branch, so
            # loop/exit PHIs still have exactly their declared predecessors.
            self.lines.append(f'  br i1 {str(taken).lower()}, label %{yes}, label %{no}');return
        value=self.vector(self.integer(value))
        lane0=self.intrinsic('llvm.warp32.lane0.v32i32','i32',[('<32 x i32>',value.text)])
        condition=self.emit('icmp '+predicate+' i32 '+lane0+', 0')
        self.lines.append(f'  br i1 {condition}, label %{yes}, label %{no}')

    def loop(self,node):
        if self.structured_regions:self.fail(node,'uniform loops mixed with a structured SIMT region are outside the first source subset')
        if self.uses_predicate_reduction:self.fail(node,'only one lane-varying while loop without other loops is supported')
        kind=node['kind'];children=node.get('inner',[]);scope=set(self.env);step=None
        if kind=='ForStmt':
            if len(children)!=5 or children[1].get('kind') or not children[2].get('kind'):
                self.fail(node,'for requires an explicit condition and no condition declaration')
            if children[0].get('kind'):self.statement(children[0])
            condition,step,body=children[2],children[3],children[4]
        elif kind=='WhileStmt':
            if len(children)!=2:self.fail(node,'while condition declarations are unsupported')
            condition,body=children
        else:body,condition=children
        updated=self.updated_locals(body)
        if step:updated.update(self.updated_locals(step))
        keys=[key for key in self.env if key in updated]
        flags={key:value.uniform for key,value in self.env.items()}
        for _ in range(len(keys)+1):
            trial=flags.copy();self.analyze_updates(body,trial)
            if step:self.analyze_updates(step,trial)
            new={key:(flags[key] and trial.get(key,False)) if key in keys else flags[key] for key in flags}
            if new==flags:break
            flags=new
        if not self.uniform_expr(condition,flags):
            if self.simt_mode!='simt-v1':self.fail(condition,'loop condition must be lane-uniform on every iteration (including backedge updates)')
            if kind!='WhileStmt':self.fail(node,'lane-varying loops currently require while')
            self.varying_while(node,condition,body,keys,scope)
            return
        self.uses_uniform_loops=True
        if self.block is None:self.lines.insert(0,'entry:');self.block='entry'
        preheader=self.block
        initial={key:self.data(self.env[key]) for key in keys}
        initial_env=self.env.copy()
        header=self.new_block('loop');exit_label=self.new_block('exit')
        if kind=='DoStmt':self.lines.append('  br label %'+header)
        else:
            for key in keys:self.env[key]=initial[key]
            self.loop_branch(condition,header,exit_label)
        self.label(header)
        phis={}
        for key in keys:
            index=len(self.lines);name=self.emit('phi '+self.data_type(initial[key])+' zeroinitializer')
            phis[key]=(index,name)
            self.env[key]=Value(name,kind=initial[key].kind,varying=True,unsigned=initial[key].unsigned,uniform=flags[key])
        self.statement(body)
        if step and step.get('kind'):self.statement(step)
        back={key:self.data(self.env[key]) for key in keys}
        self.loop_branch(condition,header,exit_label)
        latch=self.block
        for key,(index,name) in phis.items():
            if flags[key] and not back[key].uniform:self.fail(node,'loop backedge lost lane-uniformity')
            if initial[key].kind!=back[key].kind:self.fail(node,'loop update changed data type')
            self.lines[index]=f'  {name} = phi {self.data_type(initial[key])} [ {initial[key].text}, %{preheader} ], [ {back[key].text}, %{latch} ]'
        end_env=self.env.copy()
        self.label(exit_label)
        if kind!='DoStmt':
            end_env=initial_env.copy()
            for key in keys:
                name=self.emit(f'phi {self.data_type(initial[key])} [ {initial[key].text}, %{preheader} ], [ {back[key].text}, %{latch} ]')
                end_env[key]=Value(name,kind=initial[key].kind,varying=True,unsigned=initial[key].unsigned,uniform=flags[key])
        self.env={key:value for key,value in end_env.items() if key in scope}

    def varying_while(self,node,condition,body,keys,scope):
        """Keep physical P full; scalar any(active) controls a predicated loop.

        Header PHIs define every lane. Each body update is SELECT-preserved for
        lanes which have exited. The live PHI is monotone, so an exited lane
        cannot re-enter even if another local changes its source condition.
        """
        if self.uses_uniform_loops or self.block_threads!=32 or self.uses_fp:
            self.fail(node,'lane-varying while requires integer32-thread SIMT without other loops')
        def inspect(part,in_condition=False):
            kind=part.get('kind');children=part.get('inner',[])
            if kind in ('WhileStmt','ForStmt','DoStmt','BreakStmt','ContinueStmt','ReturnStmt','CallExpr'):
                self.fail(part,'lane-varying while does not support nested loops, early exits or calls')
            if in_condition and (kind=='ArraySubscriptExpr' or kind=='CompoundAssignOperator' or
                (kind=='BinaryOperator' and part.get('opcode')=='=') or
                (kind=='UnaryOperator' and part.get('opcode') in ('++','--'))):
                self.fail(part,'lane-varying while condition must be side-effect-free without memory access')
            if kind=='IfStmt' and len(children)==3:
                self.fail(part,'lane-varying while does not yet support if/else regions')
            for child in children:inspect(child,in_condition)
        inspect(condition,True);inspect(body)
        for key in keys:
            if self.env[key].kind!='int' or 'bool' in self.local_types.get(key,''):
                self.fail(node,'lane-varying while updates require i32 locals')
        self.uses_predicate_reduction=True;self.uses_uniform_loops=True
        if self.block is None:self.lines.insert(0,'entry:');self.block='entry'
        parent=self.mask;preheader=self.block;initial_env=self.env.copy()
        initial={key:self.data(self.env[key]) for key in keys}
        header=self.new_block('varying_header');body_label=self.new_block('varying_body');exit_label=self.new_block('varying_exit')
        self.lines.append('  br label %'+header);self.label(header)
        phis={};header_values={}
        for key in keys:
            index=len(self.lines);name=self.emit('phi <32 x i32> zeroinitializer');phis[key]=(index,name)
            header_values[key]=Value(name,varying=True,unsigned=initial[key].unsigned,uniform=False)
            self.env[key]=header_values[key]
        live_index=len(self.lines);live=self.emit('phi <32 x i32> zeroinitializer')
        predicate=self.condition_mask(self.expr(condition))
        active=self.binary(node,'&',Value(live,varying=True,uniform=False),predicate)
        any_active=self.intrinsic('llvm.vector.reduce.or.v32i32','i32',[('<32 x i32>',active.text)])
        test=self.emit('icmp ne i32 '+any_active+', 0')
        self.lines.append(f'  br i1 {test}, label %{body_label}, label %{exit_label}')
        self.label(body_label);self.mask=active;self.statement(body)
        active_bool=self.boolean(active);back={}
        for key in keys:
            value=self.data(self.env[key])
            if value.kind!='int':self.fail(node,'lane-varying update changed local data type')
            text=self.emit(f'select <32 x i1> {active_bool.text}, <32 x i32> {value.text}, <32 x i32> {header_values[key].text}')
            back[key]=Value(text,varying=True,unsigned=initial[key].unsigned,uniform=False)
        latch=self.block;self.lines.append('  br label %'+header)
        for key,(index,name) in phis.items():
            self.lines[index]=f'  {name} = phi <32 x i32> [ {initial[key].text}, %{preheader} ], [ {back[key].text}, %{latch} ]'
        self.lines[live_index]=f'  {live} = phi <32 x i32> [ {parent.text}, %{preheader} ], [ {active.text}, %{latch} ]'
        self.label(exit_label);self.mask=parent
        self.env={key:header_values.get(key,value) for key,value in initial_env.items() if key in scope}

    def structured_if(self,node):
        if self.structured_regions or self.uses_uniform_loops or self.block_threads!=32:
            self.fail(node,'structured SIMT currently supports one finite if/else,32threads,without loops or nesting')
        self.structured_regions=1;self.structured_open=True
        condition=self.boolean(self.expr(node['inner'][0]));predicate=self.integer(condition)
        if self.block is None:self.lines.insert(0,'entry:');self.block='entry'
        header=self.block;before=self.env.copy()
        updated=self.updated_locals(node['inner'][1])|self.updated_locals(node['inner'][2])
        keys=[key for key in before if key in updated]
        for key in keys:
            if before[key].kind not in ('int','bool','float'):self.fail(node,'structured updates require integer/float locals')
        then=self.new_block('simt_then');otherwise=self.new_block('simt_else');false=self.new_block('simt_false')
        join=self.new_block('simt_join');continuation=self.new_block('simt_continue')
        any_true=self.intrinsic('llvm.warp32.simt.split','i32',[('<32 x i32>',predicate.text)])
        test=self.emit('icmp ne i32 '+any_true+', 0');self.lines.append(f'  br i1 {test}, label %{then}, label %{otherwise}')
        self.label(then);self.statement(node['inner'][1]);yes={key:self.data(self.env[key]) for key in keys}
        self.lines.append('  br label %'+otherwise);self.label(otherwise)
        true_phis={key:self.emit(f'phi {self.data_type(yes[key])} [ undef, %{header} ], [ {yes[key].text}, %{then} ]') for key in keys}
        any_false=self.intrinsic('llvm.warp32.simt.else','i32',[])
        test=self.emit('icmp ne i32 '+any_false+', 0');self.lines.append(f'  br i1 {test}, label %{false}, label %{join}')
        self.label(false);self.env=before.copy();self.statement(node['inner'][2]);no={key:self.data(self.env[key]) for key in keys}
        for key in keys:
            if no[key].kind!=yes[key].kind:self.fail(node,'structured update changed local data type')
        self.lines.append('  br label %'+join);self.label(join)
        false_phis={key:self.emit(f'phi {self.data_type(no[key])} [ undef, %{otherwise} ], [ {no[key].text}, %{false} ]') for key in keys}
        self.intrinsic('llvm.warp32.simt.join','void',[]);self.lines.append('  br label %'+continuation);self.label(continuation)
        self.env=before.copy()
        for key in keys:
            text=self.emit(f'select <32 x i1> {condition.text}, {self.data_type(yes[key])} {true_phis[key]}, {self.data_type(no[key])} {false_phis[key]}')
            self.env[key]=self.coerce_local(key,Value(text,kind=yes[key].kind,varying=True,unsigned=yes[key].unsigned,uniform=False))
        self.structured_open=False

    def statement(self,node):
        kind=node.get('kind');children=node.get('inner',[])
        if kind=='CompoundStmt':
            keys=set(self.env)
            for child in children:self.statement(child)
            self.env={key:value for key,value in self.env.items() if key in keys};return
        if kind=='DeclStmt':
            for decl in children:
                if any(n.get('kind')=='CUDASharedAttr' for n in decl.get('inner',[])):
                    if self.block_threads!=64:self.fail(decl,'shared arrays require cooperative64-thread mode')
                    match=re.fullmatch(r'(unsigned int|int)\s*\[([0-9]+)\]',decl.get('type',{}).get('qualType',''))
                    if not match or any(not n.get('kind','').endswith('Attr') for n in decl.get('inner',[])):
                        self.fail(decl,'shared declaration requires a fixed i32 array without an initializer')
                    count=int(match[2]);base=self.shared_words
                    if count<1 or base+count>4096:self.fail(decl,'shared allocation exceeds4096 words')
                    self.shared_words+=(count+31)//32*32
                    pointer='null' if base==0 else self.emit(f'getelementptr i32, ptr addrspace(3) null, i32 {base}')
                    self.env[decl['id']]=Value(pointer,kind='pointer',unsigned=match[1]=='unsigned int',address_space=3)
                    continue
                if decl.get('storageClass') or decl.get('tlsKind') or any(n.get('kind') in ('CUDASharedAttr','CUDADeviceAttr') for n in decl.get('inner',[])):
                    self.fail(decl,'static/shared/device locals are unsupported')
                if decl.get('kind')!='VarDecl' or decl.get('type',{}).get('qualType') not in ('int','unsigned int','const int','const unsigned int','bool','const bool','float','const float'):
                    self.fail(decl,'local variables must be i32, float or bool')
                if not decl.get('inner'):self.fail(decl,'uninitialized local variables are unsupported')
                self.local_types[decl['id']]=decl['type']['qualType']
                self.env[decl['id']]=self.coerce_local(decl['id'],self.expr(decl['inner'][-1]))
            return
        if kind=='IfStmt':
            if node.get('hasInit') or node.get('hasVar') or len(children) not in (2,3):self.fail(node,'unsupported if initializer/condition')
            if len(children)==3 and self.simt_mode=='simt-v1':self.structured_if(node);return
            condition_value=self.boolean(self.expr(children[0]));condition=self.condition_mask(condition_value);parent=self.mask
            before=self.env.copy()
            self.mask=self.binary(node,'&',parent,condition);self.statement(children[1])
            yes=self.env.copy();self.env=before.copy()
            if len(children)==3:
                inverse=self.binary(node,'^',condition,Value(self.splat_literal(-1),varying=True))
                self.mask=self.binary(node,'&',parent,inverse);self.statement(children[2])
            no=self.env.copy();self.mask=parent
            self.env={key:self.merge_local(condition_value,yes[key],no[key]) for key in before};return
        if kind in ('WhileStmt','DoStmt','ForStmt'):self.loop(node);return
        if kind=='CompoundAssignOperator':
            key=self.local_target(children[0]);op=node['opcode'][:-1]
            if op not in ('+','-','&','|','^','*','<<','>>'):self.fail(node,'unsupported local compound update')
            self.env[key]=self.coerce_local(key,self.binary(node,op,self.env[key],self.expr(children[1])));return
        if kind=='UnaryOperator' and node.get('opcode') in ('++','--'):
            key=self.local_target(children[0]);old=self.env[key]
            self.env[key]=self.coerce_local(key,self.binary(node,'+' if node['opcode']=='++' else '-',old,self.literal(1,old.unsigned)));return
        if kind=='BinaryOperator' and node.get('opcode')=='=':
            if self.unwrap(children[0]).get('kind')=='DeclRefExpr':
                key=self.local_target(children[0]);self.env[key]=self.coerce_local(key,self.expr(children[1]));return
            pointer,param=self.address(children[0]);value=self.data(self.expr(children[1]))
            target_float=self.unwrap(children[0]).get('type',{}).get('qualType','').replace('const ','')=='float'
            if target_float!=(value.kind=='float'):self.fail(node,'memory store data type mismatch')
            if target_float:value=Value(self.emit('bitcast <32 x float> '+value.text+' to <32 x i32>'),varying=True,uniform=value.uniform)
            if param is not None:self.access[param].add('write')
            space=3 if param is None else 1;memory='shared' if space==3 else 'global'
            self.intrinsic(f'llvm.warp32.store.{memory}.masked.v32i32.p{space}','void',[('<32 x i32>',value.text),(f'ptr addrspace({space})',pointer),('<32 x i32>',self.mask.text)]);return
        if kind=='CallExpr':
            callee=self.unwrap(children[0])
            while callee.get('kind')=='ImplicitCastExpr':callee=self.unwrap(callee['inner'][0])
            ref=callee.get('referencedDecl',{})
            if ref.get('id') not in self.barriers or ref.get('kind')!='FunctionDecl' or len(children)!=1 or self.block_threads!=64:
                self.fail(node,'only cooperative __syncthreads() calls are supported')
            if self.mask.text!=self.splat_literal(-1):self.fail(node,'__syncthreads must be reached by the full block outside predicated if statements')
            self.intrinsic('llvm.warp32.barrier','void',[]);return
        if kind=='NullStmt':return
        self.fail(node,'unsupported CUDA statement (break/continue, return and calls are outside this subset)')

    def convert(self):
        kernels=[]
        def visit(node,nested=False):
            if node.get('kind')=='FunctionDecl' and any(x.get('kind')=='CUDAGlobalAttr' for x in node.get('inner',[])) and any(x.get('kind')=='CompoundStmt' for x in node.get('inner',[])):
                if nested:self.fail(node,'namespace/template kernels are unsupported')
                kernels.append(node)
            for child in node.get('inner',[]):visit(child,nested or node.get('kind') in ('NamespaceDecl','FunctionTemplateDecl','CXXRecordDecl'))
        visit(self.ast)
        if len(kernels)!=1:raise CUDAError('exactly one __global__ kernel definition is required')
        kernel=kernels[0];name=kernel.get('name','')
        def check_fp_options(node):
            if node.get('fpoptions'):self.fail(node,'floating-point pragma overrides are unsupported; fixed RNE without fast-math is required')
            for child in node.get('inner',[]):check_fp_options(child)
        check_fp_options(kernel)
        if not re.fullmatch('[A-Za-z_][A-Za-z0-9_]*',name):self.fail(kernel,'unsupported kernel name')
        if kernel.get('type',{}).get('qualType','').split('(')[0].strip()!='void':self.fail(kernel,'kernel must return void')
        params=[n for n in kernel['inner'] if n.get('kind')=='ParmVarDecl']
        if len(params)>8:self.fail(kernel,'kernel supports at most eight arguments')
        signature=[]
        for i,param in enumerate(params):
            typ=param['type']['qualType'];pointer=bool(re.fullmatch(r'(?:const )?(?:unsigned int|int|float) \*',typ))
            if not pointer and typ not in ('int','unsigned int'):self.fail(param,'kernel arguments must be i32 or 32-bit integer/float pointers')
            if pointer and 'float' in typ:self.uses_fp=True
            kind='pointer' if pointer else 'i32';self.parameters.append({'name':param.get('name','arg'+str(i)),'kind':kind,'cuda_type':typ})
            self.access[i]=set();text='%arg'+str(i);signature.append(('ptr addrspace(1)' if pointer else 'i32')+' '+text)
            self.env[param['id']]=Value(text,kind='pointer' if pointer else 'int',unsigned='unsigned' in typ,base=text if not pointer else None,coefficient=0 if not pointer else None,parameter=i)
        body=next(n for n in kernel['inner'] if n.get('kind')=='CompoundStmt');self.statement(body)
        if hasattr(self,'finalize_pointer_roles'):self.finalize_pointer_roles()
        else:
            for i,p in enumerate(self.parameters):
                if p['kind']=='pointer':
                    if len(self.access[i])!=1:raise CUDAError('pointer parameters must be used only for reading or only for writing: '+p['name'])
                    p['access']=next(iter(self.access[i]))
        if not any(p.get('access') in ('write','readwrite') for p in self.parameters):raise CUDAError('kernel must have a supported array output')
        attributes='"warp32-kernel"="v2"'
        metadata={'kernel':name,'mangled_name':kernel.get('mangledName',name),'parameters':self.parameters,'subset':'warp32-cuda-v2'}
        if self.block_threads==64:
            self.shared_words=max(32,self.shared_words)
            attributes=f'"warp32-kernel"="v3" "warp32-shared-words"="{self.shared_words}"'
            metadata.update(subset='warp32-cuda-v3',block_dim=64,shared_words=self.shared_words)
        if self.uses_fp:
            if self.uses_predicate_reduction:self.fail(kernel,'FP32 mixed with lane-varying while is outside this source subset')
            attributes+=' "warp32-memory"="elastic-v1" "warp32-fp"="fp32-rne-v1"'
            metadata['fp_mode']='fp32-rne-v1'
        if self.structured_regions:
            attributes+=' optnone noinline';metadata['simt_control']='finite-if-v1'
        if self.uses_predicate_reduction:
            attributes+=' "warp32-predicate-reduction"="full-warp-v1"';metadata['simt_control']='varying-while-v1'
        if getattr(self,'atomic_mode','none')=='global-add-v1':
            attributes+=' "warp32-memory"="elastic-v1" "warp32-atomic"="global-add-v1"'
            metadata.update(atomic_mode='global-add-v1',atomic_source='clang-ast-i32-v2',bounds_contract='index-interval-v3')
        ir='\n'.join(sorted(self.declarations))+'\n\ndefine void @'+name+'('+', '.join(signature)+') #0 {\n'+ '\n'.join(self.lines)+'\n  ret void\n}\nattributes #0={'+attributes+'}\n'
        return ir,metadata

def convert_ast(ast,block_threads=32,simt_mode='none',atomic_mode='none',atomic_header=None):
    if atomic_mode!='none':
        if __package__:from .cuda_atomic_frontend import AtomicConverter
        else:from cuda_atomic_frontend import AtomicConverter
        converter=AtomicConverter(ast,block_threads,simt_mode,atomic_mode,atomic_header)
    else:converter=Converter(ast,block_threads,simt_mode)
    text,metadata=converter.convert()
    if __package__:from .simt_mode import annotate_generated_ir
    else:from simt_mode import annotate_generated_ir
    text=annotate_generated_ir(text,simt_mode,uniform_loops=converter.uses_uniform_loops)
    if simt_mode!='none':metadata['simt_mode']=simt_mode
    return text,metadata

def kernel_signature(ast):
    kernels=[]
    def visit(node):
        if node.get('kind')=='FunctionDecl' and any(x.get('kind')=='CUDAGlobalAttr' for x in node.get('inner',[])) and any(x.get('kind')=='CompoundStmt' for x in node.get('inner',[])):
            kernels.append(node)
        for child in node.get('inner',[]):visit(child)
    visit(ast)
    if len(kernels)!=1:raise CUDAError('host/device CUDA kernel definitions differ')
    kernel=kernels[0]
    return kernel['name'],[p['type']['qualType'] for p in kernel['inner'] if p.get('kind')=='ParmVarDecl']
