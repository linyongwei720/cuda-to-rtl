"""Versioned GPU ordering contract for straight-line32-lane Triton atomics."""
from pathlib import Path
if __package__:from .atomic_isa import is_atomic_word,decode_atomic
else:from atomic_isa import is_atomic_word,decode_atomic
CONTRACT='triton-gpu-fenced-v1'
SEMANTICS={'relaxed':(False,False),'acquire':(False,True),'release':(True,False),'acq_rel':(True,True)}
def operation(semantic,scope='gpu'):
    if not isinstance(semantic,str) or semantic not in SEMANTICS or scope!='gpu':raise ValueError('Triton atomic ordering supports relaxed/acquire/release/acq_rel at gpu scope')
    before,after=SEMANTICS[semantic]
    return dict(semantic=semantic,scope=scope,before=before,after=after)
def contract(operations):return dict(contract=CONTRACT,operations=operations,fences_per_warp=sum(int(o['before'])+int(o['after']) for o in operations))
def validate_ordering(metadata,program=None):
    ordering=metadata.get('atomic_ordering')
    if not isinstance(ordering,dict) or set(ordering)!={'contract','operations','fences_per_warp'} or ordering['contract']!=CONTRACT:raise ValueError('Missing checked Triton GPU atomic ordering contract')
    ops=ordering['operations']
    if not isinstance(ops,list) or len(ops)>512:raise ValueError('Invalid Triton atomic operation sequence')
    expected=[]
    for op in ops:
        if not isinstance(op,dict) or set(op)!={'semantic','scope','before','after'} or type(op['before']) is not bool or type(op['after']) is not bool or op!=operation(op['semantic'],op['scope']):raise ValueError('Triton atomic fence/semantic binding differs')
        if op['before']:expected.append('fence')
        expected.append('add')
        if op['after']:expected.append('fence')
    if type(ordering['fences_per_warp']) is not int or ordering['fences_per_warp']!=expected.count('fence'):raise ValueError('Triton atomic fence count differs')
    if program is not None:
        if __package__:from .atomic_mode import validate_atomic_encoding,CANONICAL
        else:from atomic_mode import validate_atomic_encoding,CANONICAL
        encoding=validate_atomic_encoding(metadata.get('atomic_encoding',CANONICAL))
        words=[int(w,16) for w in Path(program).read_text().splitlines()]
        if any(w>>28 in (4,5) or w&0xf007f000==0xf000 for w in words):raise ValueError('Triton atomic ordering requires a straight-line image')
        if 0xf0000000 not in words or any(w!=0xf0000000 for w in words[words.index(0xf0000000):]):raise ValueError('Triton atomic image has missing/early HALT')
        observed=[decode_atomic(w,True,encoding=encoding)[0] for w in words if w&0xf007f000 in (0x9000,0xa000)]
        if observed!=expected:raise ValueError('Triton atomic image fence/order stream differs from source contract')
    return ordering
