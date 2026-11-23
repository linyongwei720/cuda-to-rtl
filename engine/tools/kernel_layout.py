"""Shared compiler/runner checks for the static Warp32 data RAM layout."""


def validate_issue_quantum(value):
    if type(value) is not int or not 1<=value<=256:raise ValueError('issue_quantum must be an integer in1..256')
    return value


def multiwarp_layout(warps, data_words, scratch_base, scratch_words):
    """Logical compiler RAM stays fixed; extra resident slots get private tails."""
    if type(warps) is not int or warps not in (1, 2, 4, 8):
        raise ValueError('warps must be one of 1, 2, 4, 8')
    validate_scratch(scratch_base, scratch_words, data_words)
    if warps > 1 and scratch_words and scratch_base+scratch_words != data_words:
        raise ValueError('multi-warp scratch must end at logical data_words')
    physical = data_words+(warps-1)*scratch_words
    if physical > 1048576:
        raise ValueError('multi-warp physical RAM exceeds runner capacity')
    return {'warps': warps, 'physical_data_words': physical,
            'scratch_total_words': warps*scratch_words}


def validate_scratch(base, words, data_words):
    if type(base) is not int or type(words) is not int or base<0 or words<0:
        raise ValueError('scratch base/size must be nonnegative integers')
    if not words:
        if base: raise ValueError('scratch base requires nonzero capacity')
        return (0,0)
    if base%32 or words%32 or base+words>data_words or base+words>(1<<19):
        raise ValueError('scratch must be vector-aligned, within RAM and 19-bit word range')
    return base,words


def validate_layout(regions, data_words):
    if not isinstance(regions,list) or not regions:
        raise ValueError('regions must be a nonempty list')
    names=set(); occupied=[]; scratch=[]
    for region in regions:
        if not isinstance(region,dict): raise ValueError('Each region must be an object')
        name,kind=region.get('name'),region.get('kind')
        if not isinstance(name,str) or not name or name in names:
            raise ValueError('Region names must be nonempty and unique')
        names.add(name)
        if kind not in ('input','output','constant','scratch'):
            raise ValueError(f'{name}: invalid region kind')
        base,count=region.get('base_word'),region.get('word_count')
        if type(base) is not int or type(count) is not int or base<0 or count<=0 or \
                base%32 or count%32 or base+count>data_words:
            raise ValueError(f'{name}: region must be vector-aligned and within RAM')
        if any(base<end and begin<base+count for begin,end in occupied):
            raise ValueError(f'{name}: overlapping regions')
        occupied.append((base,base+count))
        if kind=='scratch': scratch.append(validate_scratch(base,count,data_words))
    if len(scratch)>1: raise ValueError('Only one contiguous compiler-private scratch region is supported')
    return scratch[0] if scratch else (0,0)
