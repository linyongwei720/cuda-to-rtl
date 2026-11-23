"""Explicit device-local global i32 atomic-add execution contract."""
NONE='none'
GLOBAL_ADD='global-add-v1'
CANONICAL='canonical-a-v1'
PROTOTYPE='page9-prototype-v1'

def validate_atomic_encoding(value=CANONICAL):
    if type(value) is not str or value not in (CANONICAL,PROTOTYPE):raise ValueError('atomic_encoding must be canonical-a-v1 or page9-prototype-v1')
    return value
def validate_atomic_mode(value=NONE):
    if type(value) is not str or value not in (NONE,GLOBAL_ADD):raise ValueError('atomic_mode must be none or global-add-v1')
    return value
def atomic_configuration(mapping):
    mode=validate_atomic_mode(mapping.get('atomic_mode',NONE))
    if mode==NONE:
        if 'atomic_encoding' in mapping and mapping['atomic_encoding']!=NONE:raise ValueError('atomic_encoding requires global-add-v1 mode')
        return {'atomic_mode':mode}
    encoding=validate_atomic_encoding(mapping.get('atomic_encoding',CANONICAL))
    if mode==GLOBAL_ADD:
        if mapping.get('memory_mode','legacy')!='elastic-v1':raise ValueError('global-add-v1 requires elastic-v1 memory')
        if mapping.get('fp_mode','none')!='none':raise ValueError('global-add-v1 currently requires integer execution')
        if 'abi' in mapping and mapping['abi'] not in ('warp32-kernel-v2','warp32-kernel-v3'):raise ValueError('global-add-v1 requires kernel ABI2/3')
    return {'atomic_mode':mode,'atomic_encoding':encoding}
def atomic_image_configuration(mapping,require_explicit=False):
    result=atomic_configuration(mapping)
    if require_explicit and result['atomic_mode']==GLOBAL_ADD and 'atomic_encoding' not in mapping:raise ValueError('Atomic machine image requires an explicit atomic_encoding; old page9 images need page9-prototype-v1')
    return result

def add_atomic_arguments(parser):
    parser.add_argument('--atomic-mode',choices=(NONE,GLOBAL_ADD),default=NONE)
    parser.add_argument('--atomic-encoding',choices=(NONE,CANONICAL,PROTOTYPE))
def selected_atomic(args):
    mapping=dict(atomic_mode=getattr(args,'atomic_mode',NONE),memory_mode=args.memory_mode,fp_mode=getattr(args,'fp_mode','none'))
    if getattr(args,'atomic_encoding',None) is not None:mapping['atomic_encoding']=args.atomic_encoding
    return atomic_configuration(mapping)
def atomic_arguments(args):
    selected=selected_atomic(args);result=['--atomic-mode',selected['atomic_mode']]
    if selected['atomic_mode']!=NONE:result+=['--atomic-encoding',selected['atomic_encoding']]
    return result
