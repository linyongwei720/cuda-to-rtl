"""Explicit native lane exchange and compiler full-warp reduction contracts."""
NONE='none'
IDX='idx-v1'
FULL='full-warp-v1'

def validate_shuffle_mode(value=NONE):
    if type(value) is not str or value not in (NONE,IDX):
        raise ValueError('shuffle_mode must be none or idx-v1')
    return value

def shuffle_configuration(mapping):
    mode=validate_shuffle_mode(mapping.get('shuffle_mode',NONE))
    reduction=mapping.get('integer_reduction',NONE)
    if type(reduction) is not str or reduction not in (NONE,FULL):
        raise ValueError('integer_reduction must be none or full-warp-v1')
    if mode==IDX and mapping.get('memory_mode','legacy')!='elastic-v1':
        raise ValueError('idx-v1 requires elastic-v1 memory mode')
    if reduction==FULL:
        if mode!=IDX or mapping.get('fp_mode',NONE)!=NONE or mapping.get('simt_mode',NONE)!=NONE:
            raise ValueError('Integer reduction requires idx-v1 and integer full physical warp without SIMT')
        abi=mapping.get('abi')
        launch=mapping.get('launch',{})
        block=mapping.get('block_dim',launch.get('block_dim') if isinstance(launch,dict) else None)
        if abi is not None and abi!='warp32-kernel-v2' or block is not None and (type(block) is not int or block!=32):
            raise ValueError('Integer reduction requires kernel ABI2 and block_dim32')
    return dict(shuffle_mode=mode,integer_reduction=reduction)

def add_shuffle_arguments(parser):
    parser.add_argument('--shuffle-mode',choices=(NONE,IDX),default=NONE)

def selected_shuffle(args):
    return shuffle_configuration(dict(shuffle_mode=getattr(args,'shuffle_mode',NONE),memory_mode=args.memory_mode))

def shuffle_arguments(args):return ['--shuffle-mode',selected_shuffle(args)['shuffle_mode']]

def validate_shuffle_binding(manifest,signature):
    actual=shuffle_configuration(manifest);required=shuffle_configuration(signature)
    for key in ('shuffle_mode','integer_reduction'):
        if actual[key]!=required[key]:raise ValueError('Kernel/launch '+key+' differs')
    return actual
