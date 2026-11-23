"""Bit/exception oracle used only to audit simulation, never execute kernels."""
import hashlib,json,re,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def reference_info():
    report=ROOT/'build/fp32-reference/report.json'
    if not report.is_file():raise ValueError('Run scripts/setup-fp32-reference.ps1 before FP32 RTL validation')
    value=json.loads(report.read_text())
    if value['status']!='PASS' or value.get('kernel_fallback') is not False:raise ValueError('Independent FP reference is not ready')
    binary=value['binary'];local=Path(binary)
    if sys.platform=='win32' and re.match(r'^/mnt/[a-z]/',binary):local=Path(binary[5].upper()+':/'+binary[7:])
    if not local.is_file() or hashlib.sha256(local.read_bytes()).hexdigest()!=value['binary_sha256']:raise ValueError('FP reference binary changed')
    if hashlib.sha256((ROOT/'tools/fp32_reference.c').read_bytes()).hexdigest()!=value['source_sha256']:raise ValueError('FP reference wrapper changed')
    if hashlib.sha256((ROOT/'compiler/fp32-toolchain.lock.json').read_bytes()).hexdigest()!=value['lock_sha256']:raise ValueError('FP reference lock changed')
    return value

def evaluate(rows):
    rows=list(rows);info=reference_info()
    if any(type(op) is not int or not 0<=op<=2 or any(type(x) is not int or not 0<=x<=0xffffffff for x in (a,b,c)) for op,a,b,c in rows):
        raise ValueError('Invalid FP reference operation/bit pattern')
    if not rows:return []
    command=[info['binary']]
    if sys.platform=='win32':command=['wsl.exe','-d',info.get('wsl_distribution','Ubuntu-24.04'),'--exec',*command]
    r=subprocess.run(command,input=''.join(f'{op} {a:08x} {b:08x} {c:08x}\n' for op,a,b,c in rows),capture_output=True,text=True,timeout=120)
    lines=r.stdout.splitlines()
    if r.returncode or len(lines)!=len(rows) or any(not re.fullmatch(r'[0-9a-f]{8} [0-1][0-9a-f]',line) for line in lines):
        raise ValueError('Invalid/truncated independent FP result: '+r.stderr)
    return [tuple(int(x,16) for x in line.split()) for line in lines]
