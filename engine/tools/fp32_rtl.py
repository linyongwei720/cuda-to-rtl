"""Pinned HardFloat source inventory for optional FP32 simulation/synthesis."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def sources():
    root=ROOT/'third_party/HardFloat-1/source'
    names=('HardFloat_primitives.v','HardFloat_rawFN.v','isSigNaNRecFN.v','fNToRecFN.v','recFNToFN.v','mulAddRecFN.v','RISCV/HardFloat_specialize.v')
    files=[root/n for n in names]+[ROOT/'rtl/warp32_fp32_pipeline.sv']
    includes=[root/'HardFloat_consts.vi',root/'HardFloat_localFuncs.vi',root/'RISCV/HardFloat_specialize.vi']
    lock=json.loads((ROOT/'compiler/fp32-toolchain.lock.json').read_text())
    package=next(x for x in lock['packages'] if x['name']=='HardFloat-1')
    for path in files[:-1]+includes:
        relative=path.relative_to(ROOT/'third_party/HardFloat-1').as_posix()
        if hashlib.sha256(path.read_bytes()).hexdigest()!=package['files'][relative]:raise ValueError('HardFloat source changed: '+relative)
    return files,[root/'RISCV',root],includes
