"""Canonical ISA1.13 pageF control/BALLOT words and image verification."""
if __package__:from .simt_mode import MAX_ROM_WORDS,STACK_DEPTH
else:from simt_mode import MAX_ROM_WORDS,STACK_DEPTH

def is_simt_word(word):return type(word) is int and 0<=word<=0xffffffff and (word&0xf007f000)==0xf000

def is_ballot_word(word):
    return is_simt_word(word) and (word>>8&3)==3

def encode_ballot(destination,predicate):
    if type(destination) is not int or not 0<=destination<=7:raise ValueError('BALLOT destination must be V0..V7')
    if type(predicate) is not int or not 0<=predicate<=7:raise ValueError('BALLOT predicate must be V0..V7')
    return 0xf300|(destination<<25)|(predicate<<22)

def decode_ballot(word,enforce_abi=False):
    if not is_ballot_word(word) or word&0xf03fffff!=0xf300:raise ValueError('Noncanonical BALLOT encoding')
    destination,predicate=word>>25&7,word>>22&7
    if enforce_abi and destination==0:raise ValueError('ABI forbids writing V0')
    return destination,predicate

def encode_simt(operation,predicate=0,target=0):
    if type(operation) is not int or operation not in (0,1,2):raise ValueError('SIMT operation must be SPLIT/ELSE/JOIN')
    if type(predicate) is not int or not 0<=predicate<=7:raise ValueError('SIMT predicate register must be V0..V7')
    if type(target) is not int or not 0<=target<MAX_ROM_WORDS:raise ValueError('SIMT target must fit16bits')
    if operation and predicate:raise ValueError('ELSE/JOIN predicate bits must be zero')
    if operation==2 and target:raise ValueError('JOIN has no target operand')
    return 0xf000|(operation<<8)|(predicate<<22)|((target>>13)<<25)|(((target>>10)&7)<<19)|(((target>>8)&3)<<10)|(target&255)

def decode_simt(word,instruction_words=MAX_ROM_WORDS):
    if not is_simt_word(word):raise ValueError('Noncanonical SIMT instruction prefix')
    if type(instruction_words) is not int or not 1<=instruction_words<=MAX_ROM_WORDS:raise ValueError('SIMT ROM capacity must be in1..65536')
    operation=word>>8&3;predicate=word>>22&7;target=((word>>25&7)<<13)|((word>>19&7)<<10)|((word>>10&3)<<8)|(word&255)
    if operation==3 or (operation and predicate) or (operation==2 and word!=0xf200):raise ValueError('Noncanonical SIMT operation or reserved field')
    if operation!=2 and target>=instruction_words:raise ValueError('SIMT target outside configured ROM')
    if encode_simt(operation,predicate,target)!=word:raise ValueError('Noncanonical SIMT word')
    return operation,predicate,target

def validate_structure(words,instruction_words=MAX_ROM_WORDS):
    words=list(words);stack=[];scopes=[];branches=[];depth=0;splits=0
    if type(instruction_words) is not int or not 1<=instruction_words<=MAX_ROM_WORDS or len(words)>instruction_words:raise ValueError('SIMT ROM capacity must be in1..65536 and contain the image')
    for pc,word in enumerate(words):
        def fail(message):raise ValueError(f'SIMT structure at PC{pc}: '+message)
        if type(word) is not int or not 0<=word<=0xffffffff:fail('instruction must be unsigned32')
        scopes.append(tuple((frame['split'],frame['phase']) for frame in stack))
        if is_ballot_word(word):
            decode_ballot(word);continue
        if is_simt_word(word):
            op,predicate,target=decode_simt(word,instruction_words)
            if op==0:
                if len(stack)>=STACK_DEPTH:fail('path stack overflow')
                if target<=pc or target>=len(words) or not is_simt_word(words[target]) or decode_simt(words[target],instruction_words)[0]!=1:fail('SPLIT must target a forward ELSE instruction')
                stack.append(dict(split=pc,else_pc=target,phase=0));splits+=1;depth=max(depth,len(stack))
            elif op==1:
                if not stack or stack[-1]['phase'] or stack[-1]['else_pc']!=pc:fail('ELSE does not match the current SPLIT')
                if target<=pc or target>=len(words) or not is_simt_word(words[target]) or decode_simt(words[target],instruction_words)[0]!=2:fail('ELSE must target a forward JOIN instruction')
                stack[-1].update(phase=1,join_pc=target)
            else:
                if not stack or not stack[-1]['phase'] or stack[-1]['join_pc']!=pc:fail('JOIN does not match the current ELSE')
                stack.pop()
        elif word>>28==15 and stack:fail('HALT cannot abandon a path frame')
        elif word>>28 in (4,5):branches.append((pc,word&0x7ffff))
    if stack:raise ValueError('SIMT structure ends with an unclosed path frame')
    scopes.append(())
    for pc,target in branches:
        if not 0<=target<instruction_words:raise ValueError(f'SIMT branch at PC{pc}: target outside ROM')
        scope=scopes[target] if target<len(scopes) else ()
        if scopes[pc]!=scope:raise ValueError(f'SIMT branch at PC{pc}: branch crosses a structured path boundary')
    return dict(instructions=len(words),splits=splits,max_depth=depth)
