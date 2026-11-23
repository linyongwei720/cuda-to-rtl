"""Versioned memory execution contract, separate from the kernel argument ABI."""
if __package__:from .atomic_mode import add_atomic_arguments,selected_atomic,atomic_arguments
else:from atomic_mode import add_atomic_arguments,selected_atomic,atomic_arguments
LEGACY='legacy' 
ELASTIC='elastic-v1'
if __package__:from .fp_mode import NONE,add_fp_arguments,selected_fp,fp_arguments
else:from fp_mode import NONE,add_fp_arguments,selected_fp,fp_arguments
if __package__:from .simt_mode import add_simt_arguments,selected_simt,simt_arguments
else:from simt_mode import add_simt_arguments,selected_simt,simt_arguments
if __package__:from .shuffle_mode import add_shuffle_arguments,selected_shuffle,shuffle_arguments
else:from shuffle_mode import add_shuffle_arguments,selected_shuffle,shuffle_arguments

def validate_memory_mode(value=LEGACY):
    if type(value) is not str or value not in (LEGACY,ELASTIC):
        raise ValueError('memory_mode must be legacy or elastic-v1')
    return value

def memory_configuration(manifest):
    mode=validate_memory_mode(manifest.get('memory_mode',LEGACY))
    backend=manifest.get('memory_backend','bram')
    seed=manifest.get('memory_seed',0x13ace123)
    if type(backend) is not str or backend not in ('bram','random'):
        raise ValueError('memory_backend must be bram or random')
    if type(seed) is not int or not 1<=seed<=0xffffffff:
        raise ValueError('memory_seed must be a nonzero unsigned32 integer')
    if mode==LEGACY and any(k in manifest for k in ('memory_backend','memory_seed')):
        raise ValueError('memory backend/seed requires elastic-v1 mode')
    result={'memory_mode':mode,'memory_backend':backend,'memory_seed':seed}
    if 'memory_slots' in manifest:
        slots=manifest['memory_slots']
        if type(slots) is not int or slots not in (1,2,4):raise ValueError('memory_slots must be an integer in 1,2,4')
        if mode!=ELASTIC:raise ValueError('memory_slots requires elastic-v1 mode')
        result['memory_slots']=slots
    return result

def add_memory_arguments(parser):
    parser.add_argument('--memory-mode',choices=(LEGACY,ELASTIC),default=LEGACY)
    parser.add_argument('--memory-backend',choices=('bram','random'))
    parser.add_argument('--memory-seed',type=lambda text:int(text,0))
    parser.add_argument('--memory-slots',type=int,choices=(1,2,4),help='explicit elastic vector transaction capacity; omitted defaults to one')
    add_fp_arguments(parser)
    add_simt_arguments(parser)
    add_atomic_arguments(parser)
    add_shuffle_arguments(parser)

def selected_memory(args):
    selected_fp(args)
    selected_simt(args)
    selected_atomic(args)
    selected_shuffle(args)
    value={'memory_mode':args.memory_mode}
    for key in ('memory_backend','memory_seed','memory_slots'):
        setting=getattr(args,key,None)
        if setting is not None:value[key]=setting
    return memory_configuration(value)

def memory_arguments(args):
    value=selected_memory(args)
    result=['--memory-mode',value['memory_mode']]
    if value['memory_mode']==ELASTIC:
        for key in ('memory_backend','memory_seed','memory_slots'):
            if getattr(args,key,None) is not None:result+=['--'+key.replace('_','-'),str(value[key])]
    if selected_fp(args)['fp_mode']!=NONE:result+=fp_arguments(args)
    if selected_simt(args)['simt_mode']!=NONE:result+=simt_arguments(args)
    if selected_atomic(args)['atomic_mode']!='none':result+=atomic_arguments(args)
    if selected_shuffle(args)['shuffle_mode']!=NONE:result+=shuffle_arguments(args)
    return result

def module_memory(args):
    value=selected_memory(args)
    result=value if value['memory_mode']==ELASTIC else {'memory_mode':LEGACY}
    fp=selected_fp(args)
    if fp['fp_mode']!=NONE:result.update(fp)
    simt=selected_simt(args)
    if simt['simt_mode']!=NONE:result.update(simt)
    atomic=selected_atomic(args)
    if atomic['atomic_mode']!=NONE:result.update(atomic)
    shuffle=selected_shuffle(args)
    if shuffle['shuffle_mode']!=NONE:result['shuffle_mode']=shuffle['shuffle_mode']
    return result
