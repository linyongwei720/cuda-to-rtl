"""Canonical native idx-v1 words; source operators have separate admission."""
PREFIX=0x1000
MODE='idx-v1'

def encode_shuffle(destination,source,index):
    if any(type(r) is not int or not 0<=r<8 for r in (destination,source,index)):
        raise ValueError('SHFL.IDX registers must be V0..V7')
    return PREFIX|destination<<25|source<<22|index<<19

def decode_shuffle(word,enforce_abi=False):
    if type(word) is not int or not 0<=word<=0xffffffff or word&0xf007ffff!=PREFIX:
        raise ValueError('Noncanonical SHFL.IDX instruction')
    d,s,i=word>>25&7,word>>22&7,word>>19&7
    if enforce_abi and d==0:raise ValueError('ABI forbids writing V0')
    return d,s,i

def validate_mode(shuffle_mode,memory_mode):
    if __package__:from .shuffle_mode import shuffle_configuration
    else:from shuffle_mode import shuffle_configuration
    shuffle_configuration(dict(shuffle_mode=shuffle_mode,memory_mode=memory_mode))

def is_shuffle_word(word):
    return type(word) is int and 0<=word<=0xffffffff and word&0xf007f000==PREFIX

def exchange(old_sources,old_indices,mask):
    """Independent full-width software contract, before destination writeback."""
    if len(old_sources)!=32 or len(old_indices)!=32 or type(mask) is not int or not 0<=mask<=0xffffffff:
        raise ValueError('Invalid shuffle snapshot')
    result={}
    for lane,index in enumerate(old_indices):
        if mask>>lane&1:
            if type(index) is not int or not 0<=index<32 or not mask>>index&1:
                raise ValueError('SHFL.IDX inactive/out-of-range source')
            result[lane]=old_sources[index]&0xffffffff
    return result
