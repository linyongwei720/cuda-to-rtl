"""Canonical pageA and explicit prototype page9 atomic image encodings."""
if __package__:from .atomic_mode import CANONICAL,PROTOTYPE,validate_atomic_encoding
else:from atomic_mode import CANONICAL,PROTOTYPE,validate_atomic_encoding
ATOM_ADD=0xa000
FENCE_DEVICE=0xa100

def atomic_prefix(encoding=CANONICAL):
    return 0x9000 if validate_atomic_encoding(encoding)==PROTOTYPE else ATOM_ADD

def encode_fence(encoding=CANONICAL):return atomic_prefix(encoding)|0x100
def is_atomic_word(word,encoding=CANONICAL):
    prefix=atomic_prefix(encoding)
    return type(word) is int and 0<=word<=0xffffffff and word&0xf007f000==prefix
def encode_atomic_add(destination,address,operand,encoding=CANONICAL):
    if any(type(r) is not int or not 0<=r<8 for r in (destination,address,operand)):
        raise ValueError('ATOM.ADD registers must be V0..V7')
    return atomic_prefix(encoding)|(destination<<25)|(address<<22)|(operand<<19)
def decode_atomic(word,enforce_abi=False,encoding=CANONICAL):
    if not is_atomic_word(word,encoding):raise ValueError('Invalid atomic instruction page for selected encoding')
    if word==encode_fence(encoding):return ('fence',)
    if word&0xf007ffff!=atomic_prefix(encoding):raise ValueError('Noncanonical atomic instruction or unsupported operation')
    d,a,v=word>>25&7,word>>22&7,word>>19&7
    if enforce_abi and d==0:raise ValueError('ABI forbids writing V0')
    return ('add',d,a,v)
