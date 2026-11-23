"""Independent input/golden contracts for the fixed Triton INT8 dot examples."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'tests/kernels/int8_mma'
CYCLES = {'0':{'acc':265,'zero':224,'twice':427}, '2':{'acc':258,'zero':218,'twice':412}}


def words(name):
    return [int(x, 16) for x in (DATA/name).read_text().split()]


def unpack_int8(values):
    result = [(word >> (8*j)) & 255 for word in values for j in range(4)]
    return [n if n < 128 else n-256 for n in result]


def inputs(name):
    return (unpack_int8(words(name+'_a0.hex')), unpack_int8(words(name+'_b0.hex')), words(name+'_c.hex'))


def reference(a, b, c, zero=False, dots=1):
    # Host reference only. The runtime never writes these values to device D.
    return [((0 if zero else c[r*8+n])+dots*sum(a[r*32+k]*b[n*32+k] for k in range(32))) & 0xffffffff
            for r in range(16) for n in range(8)]


def manifest(name, optimization, output):
    original = 'signed' if name == 'twice' else name
    result = json.loads((DATA/(original+'.json')).read_text())
    result.pop('program_asm', None)
    profile='zero' if name=='zero' else 'twice' if name=='twice' else 'acc'
    cycles=CYCLES[optimization][profile]
    result.update(abi='warp32-kernel-v2', instruction_words=256, expected_cycles=cycles,expected_block_cycles=[cycles])
    for region in result['regions']:
        for key in ('init_hex', 'expected_hex'):
            if key in region:
                region[key] = str((DATA/region[key]).resolve())
    if name == 'twice':
        expected = reference(*inputs('signed'), dots=2)
        path = output/'twice-expected.hex'
        path.write_text(''.join(f'{n:08x}\n' for n in expected))
        next(r for r in result['regions'] if r['kind']=='output')['expected_hex'] = str(path)
    arguments = []
    for region, access in [('a0','read'), ('b0','read')]+([] if name=='zero' else [('c','read')])+[('d','write')]:
        entry = next(r for r in result['regions'] if r['name']==region)
        arguments.append({'kind':'pointer','region':region,'offset_bytes':0,'element_count':entry['word_count'],'access':access})
    result['launch'] = {'grid_dim':1, 'block_dim':32, 'arguments':arguments}
    result['expected_lane_memory']['read_ranges'].append([512,1024])
    result['expected_lane_memory']['write_ranges'].append([512,1024])
    return result
