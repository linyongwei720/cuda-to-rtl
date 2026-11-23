"""Strict TTIR tensor layout proofs and packed INT8 dot -> matrix intrinsics.

Only index tensors are evaluated by Python. Loaded values and dot arithmetic
are represented by LLVM SSA vectors and are executed exclusively by the RTL.
"""
from dataclasses import dataclass, replace
from itertools import product
import math
import re

from .cuda_frontend import Converter


@dataclass
class Tensor:
    type: str
    shape: tuple
    dtype: str
    values: tuple | None = None
    parameter: int | None = None
    chunks: tuple | None = None
    order: tuple | None = None


def tensor_type(typ, fail):
    match = re.fullmatch(r'tensor<((?:[1-9][0-9]*x)+)(i8|i32|!tt.ptr<i8>|!tt.ptr<i32>)>', typ)
    if match:
        shape = tuple(int(n) for n in match[1][:-1].split('x'))
        if len(shape) > 2 or any(n not in (1, 8, 16, 32) for n in shape) or math.prod(shape) > 1024:
            fail('unsupported matrix tensor shape')
        return shape, match[2]
    if typ in ('i32', '!tt.ptr<i8>', '!tt.ptr<i32>'):
        return (), typ
    fail('unsupported matrix tensor type: '+typ)


class MatrixConverter:
    def __init__(self, graph, data_words, error_type,cooperative=False):
        self.graph = graph
        self.data_words = data_words
        self.error_type = error_type
        self.b = Converter({'inner': []})
        self.env, self.params = {}, []
        self.opcode = 'matrix module'
        self.dots = 0
        self.cooperative=cooperative;self.rows=32 if cooperative else 16;self.warp_value=None

    def warp(self):
        if self.warp_value is None:self.warp_value=self.b.intrinsic('llvm.warp32.warpid','i32',[])
        return self.warp_value

    def fail(self, message):
        raise self.error_type(self.opcode+': '+message)

    def assign(self, result, tensor):
        if result['id'] in self.env:
            self.fail('duplicate SSA result')
        if tensor.type != result['type']:
            self.fail('matrix result type mismatch')
        self.env[result['id']] = tensor

    def signature(self, tail, inputs, suffix):
        operands = ', '.join(r'%[\w.$-]+' for _ in inputs)
        if not re.fullmatch(operands+suffix, tail):
            self.fail('unsupported matrix attributes/modifiers')

    def broadcast(self, tensor, typ, shape, dtype):
        if tensor.chunks is not None or len(shape) != len(tensor.shape) or dtype != tensor.dtype:
            self.fail('only index/pointer broadcasting is supported')
        if any(s != d and s != 1 for s, d in zip(tensor.shape, shape)):
            self.fail('invalid matrix broadcast')
        values = []
        for index in product(*(range(n) for n in shape)):
            flat = 0
            for coord, extent in zip(index, tensor.shape):
                flat = flat*extent+(0 if extent == 1 else coord)
            values.append(tensor.values[flat])
        return replace(tensor, type=typ, shape=shape, values=tuple(values))

    def access(self, pointer, access):
        if pointer.parameter is None or not pointer.dtype.startswith('!tt.ptr<'):
            self.fail('matrix access requires a pointer tensor')
        item_bytes = 1 if pointer.dtype == '!tt.ptr<i8>' else 4
        offsets = pointer.values
        count, start = math.prod(pointer.shape), min(offsets)
        if start < 0 or len(set(offsets)) != count or sorted(offsets) != list(range(start, start+count)):
            self.fail('matrix memory must cover one contiguous packed tile (no gather/scatter)')
        if (start*item_bytes) % 4 or (count*item_bytes) % 128:
            self.fail('matrix packed memory requires word alignment and full 32-word chunks')
        required = (start+count)*item_bytes
        if required > self.data_words*4:
            self.fail('matrix offset exceeds configured device memory')
        param = self.params[pointer.parameter]
        param['accesses'].add(access)
        param['required_bytes'] = max(param['required_bytes'], required)
        return start, item_bytes, count*item_bytes//128

    def pointer_chunk(self, tensor, start, item_bytes, chunk):
        word = start*item_bytes//4+chunk*32
        index=str(word)
        if self.cooperative:
            # Each warp owns 16 A/C/D rows; B has one 32-word staging chunk.
            shift=5 if tensor.shape==(32,8) and tensor.dtype=='!tt.ptr<i8>' else 7
            part=self.b.emit(f'shl i32 {self.warp()}, {shift}')
            index=part if word==0 else self.b.emit(f'add i32 {part}, {word}')
        return self.b.emit(f'getelementptr i32, ptr addrspace(1) %arg{tensor.parameter}, i32 {index}')

    def layout(self, tensor, shape, dtype, kind):
        if tensor.shape != shape or tensor.dtype != dtype or tensor.chunks is None:
            self.fail('dot requires signed INT8 m16n8k32 and INT32 accumulator')
        start = min(tensor.order)
        expected = tuple(c*32+k for k in range(32) for c in range(8)) if kind == 'b' else tuple(range(math.prod(shape)))
        if tuple(x-start for x in tensor.order) != expected:
            self.fail('dot requires A row-major, B column-major and C/D row-major')

    def translate(self):
        name = self.graph.get('kernel', '')
        if not re.fullmatch(r'[A-Za-z_.$][\w.$]*', name):
            self.fail('invalid kernel name')
        for slot, arg in enumerate(self.graph['arguments']):
            if slot >= 8 or arg['type'] not in ('!tt.ptr<i8>', '!tt.ptr<i32>'):
                self.fail('matrix ABI requires at most 8 INT8/INT32 pointer arguments')
            dtype = arg['type']
            self.params.append({'name': 'arg'+str(slot), 'kind': 'pointer',
                'element_type': 'i8' if dtype == '!tt.ptr<i8>' else 'i32',
                'required_bytes': 0, 'accesses': set()})
            self.assign(arg, Tensor(dtype, (), dtype, (0,), slot))
        operations = self.graph['operations']
        if not operations or operations[-1]['op'] != 'tt.return':
            self.fail('kernel must end in tt.return')
        for position, op in enumerate(operations):
            self.opcode = op['op']
            if any(i not in self.env for i in op['inputs']):
                self.fail('undefined SSA operand')
            args = [self.env[i] for i in op['inputs']]
            results, tail = op['results'], op['assembly']
            if self.opcode == 'tt.return':
                if args or results or tail or position != len(operations)-1:
                    self.fail('only final void return supported')
                continue
            if len(results) > 1:
                self.fail('multiple matrix results unsupported')
            typ = results[0]['type'] if results else None
            shape, dtype = tensor_type(typ, self.fail) if typ else (None, None)
            item = None
            if self.opcode == 'arith.constant':
                match = re.fullmatch(r'(?:dense<(-?\d+)>|(-?\d+)) : '+re.escape(typ), tail)
                if args or not match or dtype != 'i32':
                    self.fail('matrix constants must be defined INT32 splats')
                value = int(match[1] or match[2])
                if not -(1<<31) <= value < 1<<31:
                    self.fail('matrix index constant exceeds INT32')
                item = Tensor(typ, shape, dtype, (value,)*math.prod(shape))
            elif self.opcode == 'tt.make_range':
                match = re.fullmatch(r'\{end = (8|16|32) : i32, start = 0 : i32\} : '+re.escape(typ), tail)
                if args or not match or shape != (int(match[1]),) or dtype != 'i32':
                    self.fail('matrix ranges must be arange(0,8/16/32)')
                item = Tensor(typ, shape, dtype, tuple(range(shape[0])))
            elif self.opcode == 'tt.expand_dims':
                if len(args) != 1 or args[0].chunks is not None:
                    self.fail('expand_dims requires an index/pointer tensor')
                match = re.fullmatch(r'%[\w.$-]+ \{axis = ([01]) : i32\} : '+re.escape(args[0].type)+r' -> '+re.escape(typ), tail)
                axis = int(match[1]) if match else -1
                if axis < 0 or axis > len(args[0].shape) or shape != args[0].shape[:axis]+(1,)+args[0].shape[axis:] or dtype != args[0].dtype:
                    self.fail('invalid matrix expand_dims')
                item = replace(args[0], type=typ, shape=shape)
            elif self.opcode in ('tt.splat', 'tt.broadcast'):
                if len(args) != 1:
                    self.fail('matrix broadcast requires one operand')
                self.signature(tail, args, ' : '+re.escape(args[0].type)+r' -> '+re.escape(typ))
                source = args[0]
                if self.opcode == 'tt.splat':
                    if source.shape or source.chunks is not None or dtype != source.dtype:
                        self.fail('splat requires a scalar index/pointer')
                    item = replace(source, type=typ, shape=shape, values=source.values*math.prod(shape))
                else:
                    item = self.broadcast(source, typ, shape, dtype)
            elif self.opcode in ('arith.addi', 'arith.subi', 'arith.muli'):
                if len(args) != 2 or dtype != 'i32' or any(x.type != typ or x.values is None or x.parameter is not None for x in args):
                    self.fail('matrix arithmetic is limited to compile-time index tensors')
                self.signature(tail, args, ' : '+re.escape(typ))
                function = {'arith.addi': lambda a,b:a+b, 'arith.subi': lambda a,b:a-b, 'arith.muli': lambda a,b:a*b}[self.opcode]
                values = tuple(function(a,b) for a,b in zip(args[0].values, args[1].values))
                if any(not -(1<<31) <= n < 1<<31 for n in values):
                    self.fail('matrix index arithmetic may not wrap')
                item = Tensor(typ, shape, dtype, values)
            elif self.opcode == 'tt.addptr':
                if len(args) != 2 or args[0].parameter is None or args[0].type != typ or args[1].shape != shape or args[1].dtype != 'i32' or args[1].values is None:
                    self.fail('matrix pointers require static tensor offsets')
                self.signature(tail, args, ' : '+re.escape(typ)+', '+re.escape(args[1].type))
                item = replace(args[0], values=tuple(a+b for a,b in zip(args[0].values,args[1].values)))
            elif self.opcode == 'tt.load':
                if len(args) != 1:
                    self.fail('matrix LOAD requires a full tile without mask/other')
                pointer = args[0]
                self.signature(tail, args, ' : '+re.escape(pointer.type))
                if shape != pointer.shape or pointer.dtype != '!tt.ptr<'+dtype+'>':
                    self.fail('matrix load type mismatch')
                if (shape, dtype) not in (((self.rows,32),'i8'), ((32,8),'i8'), ((self.rows,8),'i32')):
                    self.fail('matrix LOAD supports only m16n8k32 operand shapes')
                start, item_bytes, count = self.access(pointer, 'read')
                chunks = []
                shared_b=self.cooperative and shape==(32,8) and dtype=='i8'
                if self.cooperative:count=1 if shared_b else count//2
                for chunk in range(count):
                    address = self.pointer_chunk(pointer, start, item_bytes, chunk)
                    chunks.append(self.b.intrinsic('llvm.warp32.load.global.masked.v32i32.p1', '<32 x i32>',
                        [('ptr addrspace(1)',address), ('<32 x i32>',self.b.mask.text)]))
                if shared_b:
                    offset=self.b.emit(f'shl i32 {self.warp()}, 5')
                    shared=self.b.emit(f'getelementptr i32, ptr addrspace(3) null, i32 {offset}')
                    self.b.intrinsic('llvm.warp32.store.shared.masked.v32i32.p3','void',
                        [('<32 x i32>',chunks[0]),('ptr addrspace(3)',shared),('<32 x i32>',self.b.mask.text)])
                    self.b.intrinsic('llvm.warp32.barrier','void',[])
                    chunks=[]
                    for chunk in range(2):
                        shared=self.b.emit(f'getelementptr i32, ptr addrspace(3) null, i32 {chunk*32}')
                        chunks.append(self.b.intrinsic('llvm.warp32.load.shared.masked.v32i32.p3','<32 x i32>',
                            [('ptr addrspace(3)',shared),('<32 x i32>',self.b.mask.text)]))
                item = Tensor(typ, shape, dtype, chunks=tuple(chunks), order=pointer.values)
            elif self.opcode == 'tt.dot':
                if len(args) != 3 or shape != (self.rows,8) or dtype != 'i32':
                    self.fail('dot requires signed INT8 m16n8k32 and INT32 accumulator')
                self.signature(tail, args, ' : '+re.escape(args[0].type)+r' \* '+re.escape(args[1].type)+r' -> '+re.escape(typ))
                a, b, c = args
                self.layout(a, (self.rows,32), 'i8', 'a')
                self.layout(b, (32,8), 'i8', 'b')
                if c.type != typ:
                    self.fail('dot accumulator must be tensor<16x8xi32>')
                if c.chunks is not None:
                    self.layout(c, (self.rows,8), 'i32', 'c')
                elif c.values is None or len(set(c.values)) != 1:
                    self.fail('matrix accumulator requires loaded INT32, prior dot or splat')
                for kind, tensor in (('a', a), ('b', b)):
                    for chunk, value in enumerate(tensor.chunks):
                        self.b.intrinsic('llvm.warp32.mma.load.'+kind, 'void', [('<32 x i32>',value), ('i32',str(chunk))])
                if c.values is not None and c.values[0] == 0:
                    self.b.intrinsic('llvm.warp32.mma.zero', 'void', [])
                else:
                    chunks = c.chunks if c.chunks is not None else (self.b.splat_literal(c.values[0]),)*4
                    for chunk, value in enumerate(chunks):
                        self.b.intrinsic('llvm.warp32.mma.load.c', 'void', [('<32 x i32>',value), ('i32',str(chunk))])
                self.b.intrinsic('llvm.warp32.mma.s8', 'void', [])
                chunks = tuple(self.b.intrinsic('llvm.warp32.mma.read', '<32 x i32>', [('i32',str(chunk))]) for chunk in range(4))
                item = Tensor(typ, shape, dtype, chunks=chunks, order=tuple(range(self.rows*8)))
                self.dots += 1
            elif self.opcode == 'tt.store':
                if len(args) != 2 or results:
                    self.fail('matrix STORE requires a full tile without mask')
                pointer, value = args
                self.signature(tail, args, ' : '+re.escape(pointer.type))
                if pointer.type != f'tensor<{self.rows}x8x!tt.ptr<i32>>':
                    self.fail('matrix STORE requires row-major INT32 output')
                self.layout(value, (self.rows,8), 'i32', 'd')
                start, item_bytes, count = self.access(pointer, 'write')
                if tuple(x-start for x in pointer.values) != tuple(range(self.rows*8)):
                    self.fail('matrix STORE requires row-major INT32 output')
                for chunk in range(count//2 if self.cooperative else count):
                    address = self.pointer_chunk(pointer, start, item_bytes, chunk)
                    self.b.intrinsic('llvm.warp32.store.global.masked.v32i32.p1', 'void',
                        [('<32 x i32>',value.chunks[chunk]), ('ptr addrspace(1)',address), ('<32 x i32>',self.b.mask.text)])
                continue
            else:
                self.fail('unsupported matrix operation')
            if len(results) != 1 or item is None:
                self.fail('expected one matrix SSA result')
            self.assign(results[0], item)
        parameters = []
        for param in self.params:
            if len(param['accesses']) != 1:
                self.fail('matrix pointer arguments must be exclusively read or written')
            parameters.append({**{k:v for k,v in param.items() if k != 'accesses'}, 'access': next(iter(param['accesses']))})
        if not self.dots or not any(p['access'] == 'write' for p in parameters):
            self.fail('matrix kernel requires dot and an output')
        signature = ', '.join('ptr addrspace(1) %arg'+str(i) for i in range(len(parameters)))
        text = '\n'.join(sorted(self.b.declarations))+'\n\ndefine void @'+name+'('+signature+') #0 {\n'+'\n'.join(self.b.lines)+'\n  ret void\n}\nattributes #0={"warp32-kernel"="v2"}\n'
        metadata={'kernel':name, 'parameters':parameters, 'subset':'warp32-triton-matrix-v1', 'block_size':32, 'num_warps':1,
            'matrix':{'shape':[self.rows,8,32], 'input':'signed-int8', 'accumulator':'int32-wrap',
                      'a_layout':'row-major', 'b_layout':'column-major', 'output_layout':'row-major', 'dots':self.dots, 'grid_dim':1}}
        if self.cooperative:
            text=text.replace('"warp32-kernel"="v2"','"warp32-kernel"="v3" "warp32-shared-words"="64"')
            metadata.update(subset='warp32-triton-cooperative-matrix-v1',block_size=64,block_dim=64,num_warps=2,shared_words=64)
            metadata['matrix'].update(shared_b=True,b_user_words=64,independent_two_tiles_b_words=128)
        return text,metadata
