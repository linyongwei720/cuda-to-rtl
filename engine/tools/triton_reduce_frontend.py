"""Checked tensor32 i32 sum region; no general PTX/CUDA shuffle admission."""
import re
if __package__:
    from .triton_frontend import TTIRConverter,Item
    from .cuda_frontend import Value
else:
    from triton_frontend import TTIRConverter,Item
    from cuda_frontend import Value


def validate_reduction_module(module):
    if __package__:from .shuffle_mode import shuffle_configuration,validate_shuffle_binding
    else:from shuffle_mode import shuffle_configuration,validate_shuffle_binding
    config=shuffle_configuration(module);sig=module.get('kernel_abi',{})
    if (module.get('source_language')!='triton' or module.get('shuffle_source')!='triton-reduce-i32-v1' or
        config!={'shuffle_mode':'idx-v1','integer_reduction':'full-warp-v1'} or module.get('atomic_mode','none')!='none' or
        sig.get('entry')!=module.get('kernel') or not module.get('kernel') or sig.get('abi')!='warp32-kernel-v2' or
        sig.get('pointer_bits')!=32 or sig.get('pointer_unit')!='byte' or sig.get('memory_mode')!='elastic-v1' or
        sig.get('block_dim')!=32 or any(sig.get(k,'none')!='none' for k in ('fp_mode','simt_mode','atomic_mode')) or
        module.get('matrix') is not None):raise ValueError('Triton integer reduction source module contract is not enabled for this configuration')
    validate_shuffle_binding(module,sig)
    parameters=module.get('parameters');recorded=sig.get('arguments')
    if not isinstance(parameters,list) or not isinstance(recorded,list) or len(parameters)!=len(recorded) or any(
        p.get('kind')!=q.get('kind') or q.get('slot')!=i or p.get('element_type','i32')!='i32' for i,(p,q) in enumerate(zip(parameters,recorded))):
        raise ValueError('Triton reduction parameter types differ from compiled ABI')
    return config


def export_reduction_regions(module,error):
    # Genuine frontend creates helper functions for tl.sum. Inline verified MLIR,
    # then inspect its SSA region, rather than trusting a Python helper's name.
    from triton._C.libtriton import ir,passes
    pm=ir.pass_manager(module.context)
    passes.common.add_inliner(pm);passes.common.add_canonicalizer(pm);passes.common.add_symbol_dce(pm)
    pm.run(module)
    if module.verify() is False:raise error('Inlined reduction MLIR verification failed')
    name=module.get_entry_func_name();fn=module.get_function(name)
    blocks={};objects=[];functions=[]
    def visit(op):
        kind=op.get_name()
        if kind=='builtin.module':return
        if kind=='tt.func':
            functions.append(op.get_str_attr('sym_name'))
            if op.get_region(0).size()!=1:raise error('Reduction requires one entry block')
            return
        if op.get_num_regions() and (kind!='tt.reduce' or op.get_num_regions()!=1 or op.get_region(0).size()!=1):
            raise error('Only one single-block tt.reduce region is supported')
        block=op.get_block();blocks[block.id()]=block;objects.append(op)
    module.walk(visit)
    reductions=[op for op in objects if op.get_name()=='tt.reduce']
    if functions!=[name] or len(reductions)!=1:raise error('Exactly one integer sum reduction required')
    reduction=reductions[0];entry=reduction.get_block()
    children=[b for b in blocks.values() if b.get_parent().id()==reduction.get_region(0).id()]
    if len(children)!=1 or set(blocks)!={entry.id(),children[0].id()}:raise error('Unsupported reduction CFG')
    body=children[0];grouped={key:[] for key in blocks}
    for op in objects:
        grouped[op.get_block().id()].append(dict(op=op.get_name(),inputs=[op.get_operand(i).id() for i in range(op.get_num_operands())],
            results=[dict(id=op.get_result(i).id(),type=str(op.get_result(i).get_type())) for i in range(op.get_num_results())]))
    parent=next(op for op in grouped[entry.id()] if op['op']=='tt.reduce')
    parent['body_arguments']=[dict(id=body.get_argument(i).id(),type=str(body.get_argument(i).get_type())) for i in range(body.get_num_arguments())]
    parent['body']=grouped[body.id()]
    ordered=[]
    for op in grouped[entry.id()]:
        ordered.append(op)
        if 'body' in op:ordered.extend(op['body'])
    statements=[]
    for line in module.str().splitlines():
        m=re.match(r'\s*(?:%[\w.$-]+\s*=\s*)?"?([\w]+\.[\w.]+)"?\b(.*)',line)
        # Quoted generic operations have a closing quote before their operands.
        if not m:
            m=re.match(r'\s*%[\w.$-]+\s*=\s*"([\w]+\.[\w.]+)"(.*)',line)
        if m and m[1]!='tt.func':statements.append((m[1],m[2].split(' loc(',1)[0].strip().lstrip('"')))
    if [op['op'] for op in ordered]!=[kind for kind,tail in statements]:raise error('Unsupported reduction TTIR printing/order')
    for op,(_,tail) in zip(ordered,statements):op['assembly']=tail
    if not re.fullmatch(r'\(%[\w.$-]+\) <\{axis = 0 : i32\}> \(\{',parent['assembly']):raise error('Reduction requires axis=0 without extra attributes')
    parent['axis']=0
    arguments=[dict(id=fn.args(i).id(),type=str(fn.args(i).get_type())) for i in range(fn.get_num_args())]
    counter=0;ids={}
    def define(value,scope):
        nonlocal counter
        old=value['id']
        if old in scope:raise error('Duplicate reduction SSA definition')
        scope[old]=counter;value['id']=counter;counter+=1
    for arg in arguments:define(arg,ids)
    def normalize(ops,scope):
        for op in ops:
            if any(i not in scope for i in op['inputs']):raise error('Undefined/out-of-scope reduction SSA operand')
            op['inputs']=[scope[i] for i in op['inputs']]
            if 'body' in op:
                inner=dict(scope)
                for arg in op['body_arguments']:define(arg,inner)
                normalize(op['body'],inner)
            for result in op['results']:define(result,scope)
    normalize(grouped[entry.id()],ids)
    return dict(kernel=name,arguments=arguments,operations=grouped[entry.id()],structured='reduce-i32-v1')


class TritonReductionConverter(TTIRConverter):
    def __init__(self,graph,data_words):
        super().__init__(graph,data_words);self.reductions=0
    def custom_operation(self,op,a):
        b=self.b;results=op['results'];tail=op['assembly'];kind=op['op']
        if kind=='tt.reduce':
            body=op.get('body',[]);args=op.get('body_arguments',[])
            if (self.reductions or type(op.get('axis')) is not int or op['axis']!=0 or len(a)!=1 or a[0].type!='tensor<32xi32>' or
                len(results)!=1 or results[0]['type']!='i32' or len(args)!=2 or any(x['type']!='i32' for x in args) or
                len(body)!=2 or body[0]['op']!='arith.addi' or body[0]['inputs']!=[x['id'] for x in args] or
                len(body[0]['results'])!=1 or body[0]['results'][0]['type']!='i32' or
                not re.fullmatch(r'%[\w.$-]+, %[\w.$-]+ : i32',body[0]['assembly']) or
                body[1]['op']!='tt.reduce.return' or body[1]['inputs']!=[body[0]['results'][0]['id']] or body[1]['results'] or
                not re.fullmatch(r'%[\w.$-]+ : i32',body[1]['assembly'])):
                self.fail('only one tensor32 i32 sum with exact add/return region is supported')
            self.reductions+=1
            total=b.intrinsic('llvm.vector.reduce.add.v32i32','i32',[('<32 x i32>',self.value(a[0]).text)])
            self.assign(results[0],Item(Value(total,base=total,coefficient=0,uniform=True),'i32'));return True
        if kind=='tt.addptr' and a and a[0].type=='!tt.ptr<i32>':
            if len(a)!=2 or a[1].type!='i32' or not self.value(a[1]).uniform or a[0].parameter is None or len(results)!=1 or results[0]['type']!='!tt.ptr<i32>' or not re.fullmatch(r'%[\w.$-]+, %[\w.$-]+ : !tt.ptr<i32>, i32',tail):self.fail('scalar output pointer requires a uniform i32 offset')
            index=b.binary(self.node(),'+',a[0].index,self.value(a[1]))
            bounds=None if a[0].bounds is None or a[1].bounds is None else (a[0].bounds[0]+a[1].bounds[0],a[0].bounds[1]+a[1].bounds[1])
            self.assign(results[0],Item(None,'!tt.ptr<i32>',bounds,a[0].parameter,index));return True
        if kind=='tt.store' and a and a[0].type=='!tt.ptr<i32>':
            if len(a)!=2 or a[1].type!='i32' or not self.value(a[1]).uniform or results or not re.fullmatch(r'%[\w.$-]+, %[\w.$-]+ : !tt.ptr<i32>',tail):self.fail('scalar store requires one uniform i32 result')
            ptritem=a[0]
            if ptritem.parameter is None or ptritem.bounds is None or ptritem.bounds[0]<0 or 4*(ptritem.bounds[1]+self.data_words)>=1<<32:self.fail('unbounded scalar output address')
            self.params[ptritem.parameter]['accesses'].add('write')
            ptr=b.emit(f'getelementptr i32, ptr addrspace(1) %arg{ptritem.parameter}, i32 {ptritem.index.text}')
            lane=b.intrinsic('llvm.warp32.laneid.v32i32','<32 x i32>',[])
            first=b.emit('icmp eq <32 x i32> '+lane+', zeroinitializer')
            mask=b.emit('sext <32 x i1> '+first+' to <32 x i32>');value=b.vector(self.value(a[1]))
            b.intrinsic('llvm.warp32.store.global.masked.v32i32.p1','void',[('<32 x i32>',value.text),('ptr addrspace(1)',ptr),('<32 x i32>',mask)]);return True
        return False
    def finish_parameters(self):
        if self.reductions!=1 or self.b.uses_fp:self.fail('integer reduction profile requires exactly one i32 sum and no FP32')
        return super().finish_parameters()
    def attributes(self):return '"warp32-kernel"="v2" "warp32-memory"="elastic-v1" "warp32-shuffle"="idx-v1" "warp32-int-reduction"="full-warp-v1"'
    def metadata(self,name,parameters):return {**super().metadata(name,parameters),'subset':'warp32-triton-reduce-i32-v1','shuffle_source':'triton-reduce-i32-v1','shuffle_mode':'idx-v1','integer_reduction':'full-warp-v1','memory_mode':'elastic-v1'}
    def translate(self):
        ir,metadata=super().translate()
        return 'target datalayout = "e-p:32:32-i32:32-i64:64-v1024:1024-n32-S1024"\ntarget triple = "warp32-unknown-none"\n'+ir,metadata
