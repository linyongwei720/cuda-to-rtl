"""Typed Clang CUDA atomicAdd, masked lane addresses and spatial certificates."""
from dataclasses import replace
import re
if __package__:
    from .cuda_frontend import Converter,Value,CUDAError
    from .cuda_atomic_bounds import const,unknown,cast,binary,inverse,pointer_sum
else:
    from cuda_frontend import Converter,Value,CUDAError
    from cuda_atomic_bounds import const,unknown,cast,binary,inverse,pointer_sum

class AtomicConverter(Converter):
    def __init__(self,ast,block_threads,simt_mode,atomic_mode,atomic_header):
        super().__init__(ast,block_threads,simt_mode)
        if atomic_mode!='global-add-v1' or not isinstance(atomic_header,str) or not atomic_header:raise CUDAError('CUDA atomics require global-add-v1 and the verified owned builtin header')
        self.atomic_mode=atomic_mode;self.atomic_header=atomic_header.replace('\\','/');self.atomic_ids=set();self.active_guards=();self.access_bounds={};self.atomic_parameters=set();self.uses_atomic=False
        functions={};owned=set()
        def walk(n,nested=False):
            if n.get('kind')=='FunctionDecl':
                functions[n['id']]=n
                location=n.get('loc',{}).get('file','').replace('\\','/')
                if not nested and location==self.atomic_header and n.get('name')=='atomicAdd' and n.get('mangledName')=='_Z9atomicAddPii' and n.get('type',{}).get('qualType')=='int (int *, int)' and any(x.get('kind')=='CUDADeviceAttr' for x in n.get('inner',[])):
                    owned.add(n['id'])
            for c in n.get('inner',[]):walk(c,nested or n.get('kind') in ('NamespaceDecl','FunctionTemplateDecl','CXXRecordDecl'))
        walk(ast)
        def root(i):
            seen=set()
            while i in functions and functions[i].get('previousDecl'):
                if i in seen:raise CUDAError('Cyclic builtin declaration chain')
                seen.add(i);i=functions[i]['previousDecl']
            return i
        roots={root(i) for i in owned};poisoned={root(i) for i,n in functions.items() if any(c.get('kind')=='CompoundStmt' for c in n.get('inner',[]))}
        self.atomic_ids={i for i,n in functions.items() if root(i) in roots-poisoned and n.get('name')=='atomicAdd' and n.get('type',{}).get('qualType')=='int (int *, int)'}
    def domain(self,v):return cast(v.domain or unknown(v.text,v.unsigned),v.unsigned)
    def literal(self,n,unsigned=False):return replace(super().literal(n,unsigned),domain=const(n,unsigned))
    def integer(self,v):
        result=super().integer(v)
        if v.kind=='bool':return replace(result,domain=binary('and',unknown(v.text,True),const(1,True),result.unsigned))
        return result
    def binary(self,node,op,a,b):
        result=super().binary(node,op,a,b)
        if result.kind=='float':return result
        a=self.integer(a);b=self.integer(b)
        if op in ('<','<=','>','>=','==','!='):
            g=dict(op=op,a=self.domain(a),b=self.domain(b),unsigned=a.unsigned)
            return replace(result,guards=(g,))
        mapping={'+':'add','-':'sub','*':'mul','&':'and','|':'or','^':'xor','<<':'shl','>>':'lshr' if a.unsigned else 'ashr'}
        return replace(result,domain=binary(mapping[op],self.domain(a),self.domain(b),result.unsigned))
    def boolean(self,v):
        result=super().boolean(v)
        if v.kind=='bool':return result
        return replace(result,guards=(dict(op='!=',a=self.domain(v),b=const(0,v.unsigned),unsigned=v.unsigned),))
    def merge_local(self,condition,a,b):
        result=super().merge_local(condition,a,b)
        return result if result.domain is not None else replace(result,domain=unknown(result.text,result.unsigned))
    def _callee(self,node):
        child=self.unwrap(node.get('inner',[{}])[0])
        while child.get('kind')=='ImplicitCastExpr':child=self.unwrap(child['inner'][0])
        return child.get('referencedDecl',{})
    def _offset(self,pointer,index):
        if pointer.kind!='pointer' or pointer.parameter is None or pointer.address_space!=1:self.fail({},'atomic-mode global memory must derive from a kernel global pointer parameter')
        prior=pointer.pointer_offset
        result=index if prior is None else self.binary({},'+',prior,index)
        if prior is not None:result=replace(result,domain=pointer_sum(self.domain(prior),self.domain(index),result.unsigned))
        return replace(pointer,pointer_offset=result)
    def parts(self,node,pointer=None):
        node=self.unwrap(node)
        if node.get('kind')!='ArraySubscriptExpr':self.fail(node,'global array access requires a subscript')
        p=self.expr(node['inner'][0]) if pointer is None else pointer;index=self.integer(self.expr(node['inner'][1]))
        return self._offset(p,index)
    def record(self,pointer,kind):
        i=pointer.parameter;index=pointer.pointer_offset or self.literal(0)
        self.access_bounds.setdefault(i,[]).append(dict(kind=kind,index=self.domain(index),guards=list(self.active_guards)))
        self.access[i].update(('read','write') if kind=='atomic' else (kind,))
        if kind=='atomic':self.atomic_parameters.add(i)
    def byte_address(self,pointer):
        bits=self.emit('ptrtoint ptr addrspace(1) '+pointer.text+' to i32')
        base=self.intrinsic('llvm.warp32.splat.v32i32','<32 x i32>',[('i32',bits)])
        if pointer.pointer_offset is None:return base
        index=self.vector(self.integer(pointer.pointer_offset))
        scaled=self.emit('mul <32 x i32> '+index.text+', '+self.splat_literal(4))
        return self.emit('add <32 x i32> '+base+', '+scaled)
    def atomic_call(self,node):
        children=node.get('inner',[]);ref=self._callee(node)
        if ref.get('id') not in self.atomic_ids or ref.get('kind')!='FunctionDecl' or len(children)!=3:self.fail(node,'only the owned device int atomicAdd(int*,int) declaration is supported')
        pointer=self.expr(children[1]);value=self.expr(children[2])
        if pointer.kind!='pointer' or pointer.address_space!=1 or pointer.parameter is None or value.kind not in ('int','bool'):self.fail(node,'atomicAdd requires a global i32 pointer and integer operand')
        self.record(pointer,'atomic');self.uses_atomic=True
        address=self.byte_address(pointer);value=self.vector(self.integer(value))
        result=self.intrinsic('llvm.warp32.atomic.add.global.masked','<32 x i32>',[('<32 x i32>',address),('<32 x i32>',value.text),('<32 x i32>',self.mask.text)])
        return Value(result,varying=True,uniform=False,domain=unknown(result,False))
    def expr(self,node):
        n=self.unwrap(node);kind=n.get('kind');children=n.get('inner',[])
        if kind=='CXXFunctionalCastExpr':n={**n,'kind':'CXXStaticCastExpr'};kind='CXXStaticCastExpr'
        if kind=='CallExpr':return self.atomic_call(n)
        if kind=='UnaryOperator' and n.get('opcode')=='&':return self.parts(children[0])
        if kind=='BinaryOperator' and '*' in n.get('type',{}).get('qualType',''):
            a=self.expr(children[0]);b=self.expr(children[1]);op=n.get('opcode')
            if op=='+' and b.kind=='pointer':a,b=b,a
            if a.kind!='pointer' or b.kind not in ('int','bool') or op not in ('+','-'):self.fail(n,'unsupported atomic pointer arithmetic')
            if op=='-':b=self.binary(n,'-',self.literal(0,b.unsigned),b)
            return self._offset(a,self.integer(b))
        if kind=='ArraySubscriptExpr':
            p=self.expr(children[0])
            if p.address_space==3:return super().expr(n)
            pointer=self.parts(n,p);self.record(pointer,'read');address=self.byte_address(pointer)
            typ=n.get('type',{}).get('qualType','')
            if typ.replace('const ','') not in ('int','unsigned int'):self.fail(n,'atomic mode requires integer global memory')
            result=self.intrinsic('llvm.warp32.gather.global.masked','<32 x i32>',[('<32 x i32>',address),('<32 x i32>',self.mask.text)])
            u='unsigned' in typ
            return Value(result,varying=True,unsigned=u,uniform=False,domain=unknown(result,u))
        if kind=='ConditionalOperator':
            condition=self.boolean(self.expr(children[0]));parent=self.mask;guards=self.active_guards
            predicate=self.condition_mask(condition)
            try:
                self.mask=self.binary(n,'&',parent,predicate);self.active_guards=guards+condition.guards;a=self.data(self.expr(children[1]))
                opposite=self.binary(n,'^',predicate,Value(self.splat_literal(-1),varying=True))
                self.mask=self.binary(n,'&',parent,opposite);self.active_guards=guards+inverse(condition.guards);b=self.data(self.expr(children[2]))
            finally:self.mask=parent;self.active_guards=guards
            if a.kind!=b.kind:self.fail(n,'conditional operand types differ')
            result=self.emit(f'select <32 x i1> {condition.text}, {self.data_type(a)} {a.text}, {self.data_type(b)} {b.text}')
            return Value(result,kind=a.kind,varying=True,unsigned=a.unsigned,uniform=condition.uniform and a.uniform and b.uniform,domain=unknown(result,a.unsigned))
        result=super().expr(n)
        if result.kind in ('int','bool') and result.domain is None:
            if kind=='MemberExpr':
                base=self.unwrap(children[0])
                while base.get('kind')=='ImplicitCastExpr':base=self.unwrap(base['inner'][0])
                name=self.builtins.get(base.get('referencedDecl',{}).get('id'))
                if name:return replace(result,domain=dict(op='builtin',name=name,unsigned=True))
            if kind=='DeclRefExpr' and result.parameter is not None:return replace(result,domain=dict(op='arg',slot=result.parameter,unsigned=result.unsigned))
            result=replace(result,domain=unknown(result.text,result.unsigned))
            if kind=='DeclRefExpr':self.env[n['referencedDecl']['id']]=result
        return result
    def statement(self,node):
        kind=node.get('kind');children=node.get('inner',[])
        if kind=='CallExpr' and self._callee(node).get('name')=='atomicAdd':self.atomic_call(node);return
        if kind=='IfStmt':
            if node.get('hasInit') or node.get('hasVar') or len(children) not in (2,3):self.fail(node,'unsupported if initializer/condition')
            if len(children)==3 and self.simt_mode=='simt-v1':self.fail(node,'atomic compiler contract requires full physical paths, not structured SIMT if/else')
            condition_value=self.boolean(self.expr(children[0]));condition=self.condition_mask(condition_value);parent=self.mask;guards=self.active_guards;before=self.env.copy()
            try:
                self.mask=self.binary(node,'&',parent,condition);self.active_guards=guards+condition_value.guards;self.statement(children[1]);yes=self.env.copy();self.env=before.copy()
                if len(children)==3:
                    opposite=self.binary(node,'^',condition,Value(self.splat_literal(-1),varying=True))
                    self.mask=self.binary(node,'&',parent,opposite);self.active_guards=guards+inverse(condition_value.guards);self.statement(children[2])
                no=self.env.copy()
            finally:self.mask=parent;self.active_guards=guards
            self.env={key:self.merge_local(condition_value,yes[key],no[key]) for key in before};return
        if kind=='BinaryOperator' and node.get('opcode')=='=' and self.unwrap(children[0]).get('kind')=='ArraySubscriptExpr':
            # C++17 assignment evaluates the RHS before the LHS address. Both
            # may observe atomic memory, so preserve that sequence explicitly.
            value=self.data(self.expr(children[1]));target=self.unwrap(children[0]);p=self.expr(target['inner'][0])
            if value.kind!='int':self.fail(node,'atomic mode requires integer stores')
            if p.address_space==3:
                pointer,_=super().address(target)
                self.intrinsic('llvm.warp32.store.shared.masked.v32i32.p3','void',[('<32 x i32>',value.text),('ptr addrspace(3)',pointer),('<32 x i32>',self.mask.text)]);return
            pointer=self.parts(target,p)
            self.record(pointer,'write');address=self.byte_address(pointer)
            self.intrinsic('llvm.warp32.scatter.global.masked','void',[('<32 x i32>',value.text),('<32 x i32>',address),('<32 x i32>',self.mask.text)]);return
        super().statement(node)
    def finalize_pointer_roles(self):
        for i,p in enumerate(self.parameters):
            if p['kind']!='pointer':continue
            accesses=self.access[i]
            if not accesses:raise CUDAError('pointer parameter must be used: '+p['name'])
            p['access']='readwrite' if accesses=={'read','write'} else next(iter(accesses))
            p['access_bounds']=self.access_bounds.get(i,[])
            if not p['access_bounds']:raise CUDAError('missing atomic source access certificate')
        if self.uses_fp:raise CUDAError('CUDA atomic contract requires integer execution')
