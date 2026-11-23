"""Versioned structured SIMT execution; parameter ABI remains unchanged."""
NONE='none'
SIMT='simt-v1'
MAX_ROM_WORDS=65536
STACK_DEPTH=8

def validate_simt_mode(value=NONE):
    if type(value) is not str or value not in (NONE,SIMT):raise ValueError('simt_mode must be none or simt-v1')
    return value

def simt_configuration(mapping):
    mode=validate_simt_mode(mapping.get('simt_mode',NONE))
    if mode==SIMT:
        if mapping.get('memory_mode','legacy')!='elastic-v1':raise ValueError('SIMT requires elastic-v1 memory mode')
        capacity=mapping.get('instruction_words')
        if capacity is not None and (type(capacity) is not int or not 1<=capacity<=MAX_ROM_WORDS):raise ValueError('simt-v1 requires instruction_words in1..65536')
    return {'simt_mode':mode}

def add_simt_arguments(parser):parser.add_argument('--simt-mode',choices=(NONE,SIMT),default=NONE)
def selected_simt(args):return simt_configuration({'simt_mode':getattr(args,'simt_mode',NONE),'memory_mode':args.memory_mode,
    **({'instruction_words':args.instruction_words} if hasattr(args,'instruction_words') else {})})
def simt_arguments(args):return ['--simt-mode',selected_simt(args)['simt_mode']]

def annotate_generated_ir(text,mode=NONE,uniform_loops=False):
    """Bind owned frontend IR to the experimental mode; no divergent CFG lowering.

    uniform_loops may only be supplied by a frontend that proved its loops uniform.
    The backend independently checks lane0 operands before accepting branches.
    """
    import re
    validate_simt_mode(mode)
    if mode==NONE:return text
    matches=list(re.finditer(r'attributes\s+#0\s*=\s*\{([^}]*)\}',text))
    if len(matches)!=1:raise ValueError('SIMT frontend requires one owned kernel attribute group #0')
    match=matches[0];attrs=match[1]
    for key,value in [('warp32-memory','elastic-v1'),('warp32-simt',SIMT)]+([('warp32-uniform-loops','v1')] if uniform_loops else []):
        found=re.findall(r'"'+key+r'"\s*=\s*"([^"]*)"',attrs)
        if len(found)>1 or found and found[0]!=value:raise ValueError('Conflicting SIMT frontend attribute: '+key)
        if not found:attrs+=' "'+key+'"="'+value+'"'
    return text[:match.start(1)]+attrs+text[match.end(1):]
