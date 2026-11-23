#!/usr/bin/env python3
"""Two-pass Warp32 ISA v1.11 assembler. No third-party packages required."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import sys
if __package__:
    from .atomic_mode import atomic_configuration,selected_atomic,GLOBAL_ADD
    from .simt_mode import simt_configuration
    from .simt_isa import encode_simt,decode_simt as validate_simt_word,validate_structure,encode_ballot
else:
    from atomic_mode import atomic_configuration,selected_atomic,GLOBAL_ADD
    from simt_mode import simt_configuration
    from simt_isa import encode_simt,decode_simt as validate_simt_word,validate_structure,encode_ballot

HALT = 0xF0000000
MAX_IMMEDIATE = (1 << 19) - 1
LABEL = r"[A-Za-z_.$][A-Za-z0-9_.$]*"
LEADING_LABEL = re.compile(rf"^({LABEL})\s*:\s*")
INTEGER = re.compile(r"[+-]?(?:0[xX][0-9a-fA-F]+|0[bB][01]+|[0-9]+)\Z")
ARITY = {"LOAD": 2, "ADD": 3, "STORE": 2, "BEQ": 3, "BNE": 3,
         "HALT": 0, "MOV": 2, "JMP": 1, "MOVI": 2, "SUB": 3,
         "AND": 3, "OR": 3, "XOR": 3, "LOADR": 3, "STORER": 3}
PREDICATES={name:i for i,name in enumerate(('EQ','NE','SLT','SLE','SGT','SGE','ULT','ULE','UGT','UGE'))}
ARITY.update({'CMP.'+name:3 for name in PREDICATES})
ARITY['SELECT']=4
ARITY.update(LANEID=1,SETMASK=1,MASKALL=0)
ARITY.update({'ATOM.ADD':3,'FENCE.DEVICE':0})
ARITY.update(SPLIT=2,ELSE=1,JOIN=0,BALLOT=2)
ARITY['SHFL.IDX']=3
ARITY.update(SREG=2,LOADG=2,STOREG=2)
ARITY.update(LOADGM=3,STOREGM=3,ADDP=3)
ARITY.update(BINDEX=1,CMPLTP=3,LOADGP=3,STOREGP=3)
ARITY.update(BBOUND=2,STADDP=4)
ARITY.update(LOADGP2=5,STADDPH=4)
ARITY['BLOADGP2']=6
ARITY['BADDGP2H']=7
COMPACT_OPS={'LOADGM','STOREGM','ADDP','BINDEX','CMPLTP','LOADGP','STOREGP','BBOUND','STADDP','LOADGP2','STADDPH','BLOADGP2','BADDGP2H'}
ARITY.update(LOADS=2,STORES=2,BARRIER=0)
LANE_MEMORY_OPS={"GATHER.G":0,"SCATTER.G":1,"GATHER.S":2,"SCATTER.S":3}
ARITY.update({op:2 for op in LANE_MEMORY_OPS})
INTEGER_OPS={'MUL':0,'SHL':1,'LSHR':2,'ASHR':3}
ARITY.update({op:3 for op in INTEGER_OPS})
FLOAT_OPS={'FADD':0,'FMUL':1,'FFMA':2}
ARITY.update({op:4 if op=='FFMA' else 3 for op in FLOAT_OPS})
MATRIX_OPS={'MMA.LOAD.A':0,'MMA.LOAD.B':1,'MMA.LOAD.C':2,'MMA.ZERO':3,'MMA.S8':4,'MMA.READ':5}
ARITY.update({op:0 if code in (3,4) else 2 for op,code in MATRIX_OPS.items()})

def validate_matrix_word(word,enforce_abi=True):
    if (word&0xf007f000)!=0x0007a000:raise ValueError('invalid opcode extension')
    op=(word>>8)&15;chunk=word&3
    if op<=2:
        canonical=(word&0xfe3ffffc)==(0x7a000|(op<<8)) and (op!=1 or chunk<2)
    elif op in (3,4):canonical=word==(0x7a000|(op<<8))
    elif op==5:
        canonical=(word&0xf1fffffc)==0x7a500
        if enforce_abi and ((word>>25)&7)==0:raise ValueError('ABI forbids writing V0')
    else:canonical=False
    if not canonical:raise ValueError('noncanonical matrix instruction or invalid chunk')
    return op


def validate_shared_word(word,enforce_abi=True):
    op=(word>>8)&15
    if (word&0xf007f000)!=0xb000:raise ValueError('invalid shared opcode extension')
    canonical=(word&0xf03fffff)==0xb000 if op==0 else (word&0xfe07ffff)==0xb100 if op==1 else word==0xb200 if op==2 else False
    if not canonical:raise ValueError('noncanonical shared instruction')
    if enforce_abi and op==0 and ((word>>25)&7)==0:raise ValueError('ABI forbids writing V0')
    return op


def validate_integer_word(word,enforce_abi=True):
    if type(word) is not int or not 0<=word<=0xffffffff or (word&0xf007fcff)!=0xc000:raise ValueError('noncanonical integer instruction')
    if enforce_abi and ((word>>25)&7)==0:raise ValueError('ABI forbids writing V0')
    return (word>>8)&3


def validate_compact_word(word,enforce_abi=True):
    if type(word) is not int or not 0<=word<=0xffffffff:raise ValueError('invalid compact-control word')
    mode=(word>>8)&3
    canonical=(word&0xf03ffff8)==0x9200 if mode==2 else (word&0xf007ffff)==(0x9000|(mode<<8)) if mode<2 else False
    if not canonical:raise ValueError('noncanonical compact-control instruction')
    if enforce_abi and mode!=1 and ((word>>25)&7)==0:raise ValueError('ABI forbids writing V0')
    return mode

def validate_address_word(word,enforce_abi=True):
    if type(word) is not int or not 0<=word<=0xffffffff:raise ValueError('invalid compact-address word')
    mode=(word>>8)&3
    mask=0xf1ffffff if mode==0 else 0xfe07fff8 if mode==3 else 0xf03ffff8
    if (word&mask)!=(0x8000|(mode<<8)):raise ValueError('noncanonical compact-address instruction')
    if enforce_abi and mode!=3 and ((word>>25)&7)==0:raise ValueError('ABI forbids writing V0')
    return mode

def validate_fusion_word(word,enforce_abi=True):
    if type(word) is not int or not 0<=word<=0xffffffff:raise ValueError('invalid fusion word')
    mode=(word>>8)&3
    if (word & (0xf1fffff8 if mode==0 else 0xf007ffc0 if mode==2 else 0xf007fff8))!=(0x7000|(mode<<8)):
        raise ValueError('noncanonical fusion instruction')
    if enforce_abi and ((mode==0 and ((word>>25)&7)==0) or
                        (mode==2 and (((word>>25)&7)==0 or ((word>>22)&7)==0))):
        raise ValueError('ABI forbids writing V0')
    return mode


def validate_bound_pair_word(word,enforce_abi=True):
    if type(word) is not int or not 0<=word<=0xffffffff or (word&0xf007fe00)!=0x6000:
        raise ValueError('noncanonical bound-load pair instruction')
    if enforce_abi and any(((word>>shift)&7)==0 for shift in (25,22,19)):
        raise ValueError('ABI forbids writing V0')
    return tuple((word>>shift)&7 for shift in (0,3,6))


def validate_vector_terminal_word(word,enforce_abi=True):
    if type(word) is not int or not 0<=word<=0xffffffff or (word&0xf007f000)!=0x5000:
        raise ValueError('noncanonical vector terminal instruction')
    if enforce_abi and any(((word>>shift)&7)==0 for shift in (25,22,19)):
        raise ValueError('ABI forbids writing V0')
    return tuple((word>>shift)&7 for shift in (0,3,6,9))


def validate_lane_memory_word(word,enforce_abi=True):
    if type(word) is not int or not 0<=word<=0xffffffff:raise ValueError('invalid lane-memory instruction')
    store=bool(word&0x100)
    mask=0xfe07fcff if store else 0xf03ffcff
    if (word&mask)!=0xd000:raise ValueError('noncanonical lane-memory instruction')
    if enforce_abi and not store and ((word>>25)&7)==0:raise ValueError('ABI forbids writing V0')
    return (word>>8)&3


def validate_float_word(word,enforce_abi=True):
    if type(word) is not int or not 0<=word<=0xffffffff:raise ValueError('invalid FP32 word')
    op=(word>>8)&3
    if op>2 or (word&(0xf007fc1f if op==2 else 0xf007fcff))!=0xe000:raise ValueError('noncanonical FP32 word')
    if enforce_abi and ((word>>25)&7)==0:raise ValueError('ABI forbids writing V0')
    return op


class AssemblyError(ValueError):
    """User-facing error with original source location."""
    def __init__(self, message, source_name="<string>", line=None):
        location = f"{source_name}:{line}" if line is not None else source_name
        super().__init__(f"{location}: error: {message}")


@dataclass(frozen=True)
class Instruction:
    line: int
    mnemonic: str
    operands: tuple


def integer(token):
    if not INTEGER.fullmatch(token):
        raise ValueError(f"expected integer, got '{token}'")
    unsigned = token.lstrip("+-")
    base = 16 if unsigned.lower().startswith("0x") else 2 if unsigned.lower().startswith("0b") else 10
    return int(token, base)


def validate_capacity(instruction_words, data_words=None):
    if not isinstance(instruction_words, int) or not 1 <= instruction_words <= 1 << 19:
        raise ValueError("instruction_words must be in 1..524288")
    if data_words is not None and (not isinstance(data_words, int) or not 1 <= data_words <= 1 << 32):
        raise ValueError("data_words must be in 1..4294967296")


def register(token):
    match = re.fullmatch(r"[vVrR]([0-9]+)", token)
    if not match or not 0 <= int(match[1]) <= 7:
        raise ValueError(f"invalid register '{token}'; expected V0..V7 (or R0..R7)")
    return int(match[1])


def immediate(token):
    value = integer(token)
    if not 0 <= value <= MAX_IMMEDIATE:
        raise ValueError(f"unsigned 19-bit immediate out of range: {token}")
    return value


def signed_immediate(token,bits,name):
    value=integer(token)
    if 0x80000000 <= value <= 0xffffffff: value-=1<<32
    if not -(1<<(bits-1)) <= value < (1<<(bits-1)):
        raise ValueError(f'{name} requires a signed {bits}-bit value (or equivalent 32-bit bit pattern)')
    return value&((1<<bits)-1)


def assemble(source, instruction_words=64, data_words=None, enforce_abi=False,
             source_name="<string>",memory_mode="legacy",fp_mode="none",simt_mode="none",atomic_mode="none",atomic_encoding=None,shuffle_mode="none"):
    """Return unpadded instruction words. Labels are case-sensitive word PCs."""
    try:
        validate_capacity(instruction_words, data_words)
        settings=dict(atomic_mode=atomic_mode,memory_mode=memory_mode,fp_mode=fp_mode)
        if atomic_encoding is not None:settings['atomic_encoding']=atomic_encoding
        atomic_config=atomic_configuration(settings)
        simt_configuration(dict(simt_mode=simt_mode,memory_mode=memory_mode,instruction_words=instruction_words))
        if __package__:from .shuffle_isa import validate_mode
        else:from shuffle_isa import validate_mode
        validate_mode(shuffle_mode,memory_mode)
        if memory_mode not in ("legacy","elastic-v1"):raise ValueError("unsupported memory mode")
        if fp_mode not in ('none','fp32-rne-v1') or (fp_mode!='none' and memory_mode!='elastic-v1'):raise ValueError('FP32 requires fp32-rne-v1 and elastic-v1')
    except ValueError as error:
        raise AssemblyError(str(error), source_name) from None
    labels, instructions = {}, []
    # Pass 1: each real instruction/pseudo occupies exactly one instruction word.
    for line_number, raw in enumerate(source.splitlines(), 1):
        text = re.split(r"//|#|;", raw, maxsplit=1)[0].strip()
        while match := LEADING_LABEL.match(text):
            name = match[1]
            if name in labels:
                raise AssemblyError(f"duplicate label '{name}'", source_name, line_number)
            labels[name] = len(instructions)
            text = text[match.end():].strip()
        if not text:
            continue
        if ":" in text:
            raise AssemblyError("invalid label declaration", source_name, line_number)
        pieces = text.split(None, 1)
        mnemonic = pieces[0].upper()
        operands = tuple(x.strip() for x in pieces[1].split(",")) if len(pieces) > 1 else ()
        if mnemonic not in ARITY:
            raise AssemblyError(f"unknown instruction '{pieces[0]}'", source_name, line_number)
        if len(operands) != ARITY[mnemonic] or any(not x for x in operands):
            raise AssemblyError(f"{mnemonic} expects {ARITY[mnemonic]} comma-separated operands",
                                source_name, line_number)
        if len(instructions) >= instruction_words:
            raise AssemblyError(f"program exceeds ROM capacity ({instruction_words} words)",
                                source_name, line_number)
        instructions.append(Instruction(line_number, mnemonic, operands))
    if not instructions:
        raise AssemblyError("empty program", source_name)

    def target(token):
        if INTEGER.fullmatch(token):
            value = immediate(token)
        elif re.fullmatch(LABEL, token):
            if token not in labels:
                raise ValueError(f"undefined label '{token}'")
            value = labels[token]
        else:
            raise ValueError(f"invalid branch target '{token}'")
        if not 0 <= value < instruction_words:
            raise ValueError(f"branch target {value} outside ROM [0,{instruction_words})")
        return value

    # Pass 2: resolve forward/backward symbols and fill only used encoding fields.
    words = []
    for item in instructions:
        op, a = item.mnemonic, item.operands
        try:
            rd = rs1 = rs2 = imm = 0
            if op in COMPACT_OPS and memory_mode!='legacy':raise ValueError('Compact instructions require legacy memory mode')
            if op=='SHFL.IDX':
                if shuffle_mode!='idx-v1':raise ValueError('SHFL.IDX requires explicit idx-v1 mode')
                if __package__:from .shuffle_isa import encode_shuffle,decode_shuffle
                else:from shuffle_isa import encode_shuffle,decode_shuffle
                word=encode_shuffle(*(register(x) for x in a));decode_shuffle(word,enforce_abi)
                words.append(word);continue
            if op in ('ATOM.ADD','FENCE.DEVICE'):
                if atomic_mode!=GLOBAL_ADD:raise ValueError('Atomic/fence instruction requires global-add-v1 execution mode')
                if __package__:from .atomic_isa import encode_atomic_add,encode_fence,decode_atomic
                else:from atomic_isa import encode_atomic_add,encode_fence,decode_atomic
                encoding=atomic_config['atomic_encoding']
                word=encode_atomic_add(*(register(x) for x in a),encoding=encoding) if op=='ATOM.ADD' else encode_fence(encoding)
                decode_atomic(word,enforce_abi=enforce_abi,encoding=encoding);words.append(word);continue
            if op=='BALLOT':
                if simt_mode!='simt-v1':raise ValueError('BALLOT requires simt-v1 execution mode')
                rd,rs1=register(a[0]),register(a[1])
                if enforce_abi and rd==0:raise ValueError('kernel ABI forbids writes to reserved V0')
                words.append(encode_ballot(rd,rs1));continue
            elif op in ('SPLIT','ELSE','JOIN'):
                if simt_mode!='simt-v1':raise ValueError('SIMT instructions require simt-v1 execution mode')
                code={'SPLIT':0,'ELSE':1,'JOIN':2}[op];value=target(a[-1]) if code!=2 else 0
                words.append(encode_simt(code,register(a[0]) if code==0 else 0,value));continue
            elif op in MATRIX_OPS:
                code=MATRIX_OPS[op];opcode=0;imm=0x7a000|(code<<8)
                if code not in (3,4):
                    chunk=integer(a[1]);limit=1 if code==1 else 3
                    if not 0<=chunk<=limit:raise ValueError(f'{op} chunk must be in 0..{limit}')
                    imm|=chunk
                    if code==5:rd=register(a[0])
                    else:rs1=register(a[0])
            elif op in LANE_MEMORY_OPS:
                if memory_mode!='elastic-v1':raise ValueError('gather/scatter requires elastic-v1 memory mode')
                subop=LANE_MEMORY_OPS[op];opcode=0;imm=0xd000|(subop<<8)
                if subop&1:rs1,rs2=register(a[0]),register(a[1])
                else:
                    rd,rs1=register(a[0]),register(a[1])
                    if enforce_abi and rd==0:raise ValueError('kernel ABI forbids writes to reserved V0')
            elif op in INTEGER_OPS:
                opcode,rd,rs1,rs2,imm=0,register(a[0]),register(a[1]),register(a[2]),0xc000|(INTEGER_OPS[op]<<8)
            elif op == "LOAD":
                opcode, rd, imm = 1, register(a[0]), immediate(a[1])
            elif op=='LANEID': opcode,rd,imm=0,register(a[0]),1<<16
            elif op=='SETMASK': opcode,rs1,imm=0,register(a[0]),2<<16
            elif op=='MASKALL': opcode,imm=0,3<<16
            elif op=='SREG':
                opcode,rd=0,register(a[0]);selector=integer(a[1])
                if not 0<=selector<=11:raise ValueError('SREG selector must be in 0..11')
                imm=(4<<16)|selector
            elif op=='LOADGM':
                opcode,rd,rs1,rs2,imm=0,register(a[0]),register(a[1]),register(a[2]),0x9000
                if enforce_abi and rd==0:raise ValueError('ABI forbids writing V0')
            elif op=='BINDEX':
                opcode,rd,imm=0,register(a[0]),0x8000
                if enforce_abi and rd==0:raise ValueError('ABI forbids writing V0')
            elif op=='BADDGP2H':
                slots=[integer(x) for x in a[3:]]
                if any(not 0<=slot<=7 for slot in slots):raise ValueError('parameter slots must be0..7')
                opcode,rd,rs1,rs2,imm=0,register(a[0]),register(a[1]),register(a[2]),0x5000|sum(slot<<(3*i) for i,slot in enumerate(slots))
                if enforce_abi and 0 in (rd,rs1,rs2):raise ValueError('ABI forbids writing V0')
            elif op=='BLOADGP2':
                slots=[integer(x) for x in a[3:]]
                if any(not 0<=slot<=7 for slot in slots):raise ValueError('parameter slots must be0..7')
                opcode,rd,rs1,rs2,imm=0,register(a[0]),register(a[1]),register(a[2]),0x6000|slots[0]|(slots[1]<<3)|(slots[2]<<6)
                if enforce_abi and 0 in (rd,rs1,rs2):raise ValueError('ABI forbids writing V0')
            elif op=='LOADGP2':
                first,second=integer(a[3]),integer(a[4])
                if not (0<=first<=7 and 0<=second<=7):raise ValueError('parameter slots must be0..7')
                opcode,rd,rs1,rs2,imm=0,register(a[0]),register(a[1]),register(a[2]),0x7200|first|(second<<3)
                if enforce_abi and (rd==0 or rs1==0):raise ValueError('ABI forbids writing V0')
            elif op in ('BBOUND','STADDP','STADDPH'):
                slot=integer(a[-1])
                if not 0<=slot<=7:raise ValueError('parameter slot must be0..7')
                opcode,imm=0,0x7000|({'BBOUND':0,'STADDP':1,'STADDPH':3}[op]<<8)|slot
                if op=='BBOUND':
                    rd=register(a[0])
                    if enforce_abi and rd==0:raise ValueError('ABI forbids writing V0')
                else:rs1,rs2,rd=register(a[0]),register(a[1]),register(a[2])
            elif op in ('CMPLTP','LOADGP','STOREGP'):
                slot=integer(a[2])
                if not 0<=slot<=7:raise ValueError('parameter slot must be0..7')
                opcode,imm=0,0x8000|({'CMPLTP':1,'LOADGP':2,'STOREGP':3}[op]<<8)|slot
                if op=='STOREGP':rs1,rs2=register(a[0]),register(a[1])
                else:
                    rd,rs1=register(a[0]),register(a[1])
                    if enforce_abi and rd==0:raise ValueError('ABI forbids writing V0')
            elif op=='STOREGM':opcode,rd,rs1,rs2,imm=0,register(a[2]),register(a[0]),register(a[1]),0x9100
            elif op=='ADDP':
                slot=integer(a[2])
                if not 0<=slot<=7:raise ValueError('ADDP parameter slot must be0..7')
                opcode,rd,rs1,imm=0,register(a[0]),register(a[1]),0x9200|slot
                if enforce_abi and rd==0:raise ValueError('ABI forbids writing V0')
            elif op=='LOADG':opcode,rd,rs1,imm=0,register(a[0]),register(a[1]),5<<16
            elif op=='STOREG':opcode,rs1,rs2,imm=0,register(a[0]),register(a[1]),6<<16
            elif op=='LOADS':opcode,rd,rs1,imm=0,register(a[0]),register(a[1]),0xb000
            elif op=='STORES':opcode,rs1,rs2,imm=0,register(a[0]),register(a[1]),0xb100
            elif op=='BARRIER':opcode,imm=0,0xb200
            elif op.startswith('CMP.'):
                opcode,rd,rs1,rs2=13,register(a[0]),register(a[1]),register(a[2])
                imm=PREDICATES[op[4:]]<<15
            elif op=='SELECT':
                opcode,rd,rs1,rs2=14,register(a[0]),register(a[2]),register(a[3])
                imm=register(a[1])<<16
            elif op in FLOAT_OPS:
                if fp_mode!='fp32-rne-v1':raise ValueError('FP32 instruction requires fp32-rne-v1')
                opcode,rd,rs1,rs2=0,register(a[0]),register(a[1]),register(a[2])
                imm=0xe000|(FLOAT_OPS[op]<<8)|((register(a[3])<<5) if op=='FFMA' else 0)
            elif op == "LOADR":
                opcode,rd,rs1,imm=11,register(a[0]),register(a[1]),signed_immediate(a[2],19,'LOADR offset')
            elif op == "STORER":
                opcode,rs2,imm,rs1=12,register(a[0]),signed_immediate(a[1],19,'STORER offset'),register(a[2])
            elif op in ("ADD", "SUB", "AND", "OR", "XOR", "MOV"):
                opcode={"ADD":2,"MOV":2,"SUB":7,"AND":8,"OR":9,"XOR":10}[op]
                rd, rs1 = register(a[0]), register(a[1])
                rs2 = register(a[2]) if op != "MOV" else 0
                if op == "MOV" and rd == 0:
                    raise ValueError("MOV destination cannot be reserved V0")
            elif op == "MOVI":
                opcode,rd,imm=6,register(a[0]),signed_immediate(a[1],25,'MOVI')
            elif op == "STORE":
                opcode, imm, rs1 = 3, immediate(a[0]), register(a[1])
            elif op in ("BEQ", "BNE"):
                opcode = 4 if op == "BEQ" else 5
                rs1, rs2, imm = register(a[0]), register(a[1]), target(a[2])
            elif op == "JMP":
                opcode, imm = 4, target(a[0])
            else:
                opcode = 15
            if enforce_abi and (op in FLOAT_OPS or op in INTEGER_OPS or op.startswith('CMP.') or op in ("LOAD", "LOADR", "ADD", "SUB", "AND", "OR", "XOR", "MOV", "MOVI", "SELECT", "LANEID", "SREG", "LOADG", "LOADS", "MMA.READ")) and rd == 0:
                raise ValueError("kernel ABI forbids writes to reserved V0")
            if op in ("LOAD", "STORE") and data_words is not None and imm + 32 > data_words:
                raise ValueError(f"vector access [{imm},{imm + 31}] exceeds data_words={data_words}")
            words.append((opcode << 28) | (rd << 25) | (rs1 << 22) | (rs2 << 19) | imm)
        except ValueError as error:
            raise AssemblyError(str(error), source_name, item.line) from None
    if simt_mode=='simt-v1':
        try:validate_structure(words,instruction_words)
        except ValueError as error:raise AssemblyError(str(error),source_name) from None
    return words


def hex_image(words, instruction_words=64):
    """Canonical readmemh image, padded with HALT to the configured ROM depth."""
    validate_capacity(instruction_words)
    words = list(words)
    if len(words) > instruction_words:
        raise ValueError("image exceeds ROM capacity")
    if any(not isinstance(word, int) or not 0 <= word <= 0xFFFFFFFF for word in words):
        raise ValueError("image words must be unsigned 32-bit integers")
    return "".join(f"{word:08x}\n" for word in words + [HALT] * (instruction_words - len(words)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--instruction-words", type=integer, default=64)
    parser.add_argument("--data-words", type=integer,
                        help="optional RAM size in 32-bit words; validates entire 32-lane access")
    parser.add_argument("--enforce-abi", action="store_true", help="reject native writes to V0")
    parser.add_argument("--memory-mode",choices=("legacy","elastic-v1"),default="legacy")
    parser.add_argument("--fp-mode",choices=("none","fp32-rne-v1"),default="none")
    parser.add_argument("--simt-mode",choices=("none","simt-v1"),default="none")
    parser.add_argument("--atomic-mode",choices=("none","global-add-v1"),default="none")
    parser.add_argument("--atomic-encoding",choices=("none","canonical-a-v1","page9-prototype-v1"))
    parser.add_argument("--shuffle-mode",choices=("none","idx-v1"),default="none")
    args = parser.parse_args(argv)
    if args.source.resolve() == args.output.resolve():
        parser.error("source and output must be different files")
    try:
        words = assemble(args.source.read_text(encoding="utf-8-sig"), args.instruction_words,
                         args.data_words, args.enforce_abi, str(args.source),args.memory_mode,args.fp_mode,args.simt_mode,args.atomic_mode,args.atomic_encoding,args.shuffle_mode)
        image = hex_image(words, args.instruction_words)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        # Explicit LF makes generated Windows and WSL outputs byte-identical.
        with args.output.open("w", encoding="ascii", newline="\n") as output:
            output.write(image)
    except (AssemblyError, OSError, UnicodeError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1
    print(f"Assembled {len(words)} instructions; wrote {args.instruction_words} ROM words to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
