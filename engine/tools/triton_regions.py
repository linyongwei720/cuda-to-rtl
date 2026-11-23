"""Export verified scf.for SSA regions through the pinned libtriton object API."""
import re


def export_matrix_regions(module, error):
    name=module.get_entry_func_name();fn=module.get_function(name)
    blocks,objects,functions={},[],[]
    def visit(op):
        kind=op.get_name()
        if kind=='builtin.module':return
        if kind=='tt.func':
            functions.append(op.get_str_attr('sym_name'))
            if op.get_region(0).size()!=1:raise error('Matrix function requires one entry block')
            return
        if op.get_num_regions() and (kind!='scf.for' or op.get_num_regions()!=1 or op.get_region(0).size()!=1):
            raise error('Only one single-block matrix scf.for region is supported')
        block=op.get_block();blocks[block.id()]=block
        objects.append(op)
    module.walk(visit)
    loops=[op for op in objects if op.get_name()=='scf.for']
    if functions!=[name] or len(loops)!=1:raise error('Exactly one matrix kernel and one K loop required')
    loop=loops[0]
    children=[b for b in blocks.values() if b.get_parent().id()==loop.get_region(0).id()]
    if len(children)!=1:raise error('Matrix K loop must have one body block')
    body=children[0]
    entry=loop.get_block()
    if set(blocks)!={body.id(),entry.id()}:raise error('Unsupported matrix CFG or nested regions')
    grouped={key:[] for key in blocks}
    for op in objects:
        record={'op':op.get_name(),'inputs':[op.get_operand(i).id() for i in range(op.get_num_operands())],
            'results':[{'id':op.get_result(i).id(),'type':str(op.get_result(i).get_type())} for i in range(op.get_num_results())]}
        grouped[op.get_block().id()].append(record)
    parent=next(op for op in grouped[entry.id()] if op['op']=='scf.for')
    parent['body_arguments']=[{'id':body.get_argument(i).id(),'type':str(body.get_argument(i).get_type())} for i in range(body.get_num_arguments())]
    parent['body']=grouped[body.id()]
    ordered=[]
    def flatten(ops):
        for op in ops:
            ordered.append(op)
            if 'body' in op:flatten(op['body'])
    flatten(grouped[entry.id()])
    statements=[]
    for line in module.str().splitlines():
        match=re.match(r'\s*(?:%[\w.$-]+\s*=\s*)?([\w]+\.[\w.]+)\b(.*)',line)
        if match and match[1]!='tt.func':statements.append((match[1],match[2].split(' loc(',1)[0].strip()))
    if [op['op'] for op in ordered]!=[kind for kind,tail in statements]:raise error('Unsupported matrix TTIR printing/order')
    for op,(_,tail) in zip(ordered,statements):op['assembly']=tail
    arguments=[{'id':fn.args(i).id(),'type':str(fn.args(i).get_type())} for i in range(fn.get_num_args())]
    counter=0;ids={}
    def define(value,scope):
        nonlocal counter
        original=value['id']
        if original in scope:raise error('Duplicate matrix SSA definition')
        scope[original]=counter;value['id']=counter;counter+=1
    for arg in arguments:define(arg,ids)
    def normalize(ops,scope):
        for op in ops:
            if any(i not in scope for i in op['inputs']):raise error('Undefined/out-of-scope matrix SSA operand')
            op['inputs']=[scope[i] for i in op['inputs']]
            if 'body' in op:
                inner=dict(scope)
                for arg in op['body_arguments']:define(arg,inner)
                normalize(op['body'],inner)
            for result in op['results']:define(result,scope)
    normalize(grouped[entry.id()],ids)
    return {'kernel':name,'arguments':arguments,'operations':grouped[entry.id()],'structured':'matrix-for-v1'}
