"""Versioned optional FP32 execution feature, independent of parameter ABI."""
NONE='none'
FP32='fp32-rne-v1'

def validate_fp_mode(value=NONE):
    if type(value) is not str or value not in (NONE,FP32):
        raise ValueError('fp_mode must be none or fp32-rne-v1')
    return value

def fp_configuration(mapping):
    mode=validate_fp_mode(mapping.get('fp_mode',NONE))
    if mode==FP32 and mapping.get('memory_mode','legacy')!='elastic-v1':
        raise ValueError('FP32 requires elastic-v1 memory mode')
    return {'fp_mode':mode}

def add_fp_arguments(parser):
    parser.add_argument('--fp-mode',choices=(NONE,FP32),default=NONE)

def selected_fp(args):
    return fp_configuration({'fp_mode':getattr(args,'fp_mode',NONE),'memory_mode':args.memory_mode})

def fp_arguments(args):
    return ['--fp-mode',selected_fp(args)['fp_mode']]
