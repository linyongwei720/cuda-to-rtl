#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Beginner entry point: inspect snapshots, replay real RTL, or compile CUDA."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / 'engine'
EXAMPLE = ROOT / 'examples/vector_add'
SNAPSHOTS = EXAMPLE / 'snapshots'
SENTINEL = 0xDEADBEEF


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def command(argv, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run([str(x) for x in argv], cwd=ROOT, capture_output=True,
                            text=True, encoding='utf-8', errors='replace')
    log.write_text(result.stdout + result.stderr, encoding='utf-8')
    if result.returncode:
        raise RuntimeError(f'Command failed ({result.returncode}). See {log}\n'
                           + (result.stdout + result.stderr)[-1800:])
    return result.stdout


def check(_args):
    sys.path.insert(0, str(ENGINE / 'tools'))
    from warp32_asm import assemble, hex_image
    provenance = json.loads((SNAPSHOTS / 'provenance.json').read_text(encoding='utf-8'))
    for name, expected in provenance['sha256'].items():
        if hashlib.sha256((EXAMPLE / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Snapshot changed: {name}; preserve snapshots and use a new experiment file.')
    words = assemble((SNAPSHOTS / 'vector_add.s').read_text(), 64, 1024, True)
    if hex_image(words, 64) != (SNAPSHOTS / 'vector_add.hex').read_text():
        raise ValueError('Assembly and machine image differ')
    annotated = assemble((EXAMPLE / 'annotated.s').read_text(encoding='utf-8'), 64, 1024, True)
    if annotated != words:
        raise ValueError('Annotated assembly differs from the real snapshot')
    backend = EXAMPLE / 'backend'
    backend_info = json.loads((backend / 'provenance.json').read_text(encoding='utf-8'))
    if backend_info['input_sha256'] != provenance['sha256']['snapshots/vector_add.ll']:
        raise ValueError('MIR walkthrough used a different input IR')
    for item in backend_info['stages']:
        if hashlib.sha256((backend / item['body']).read_bytes()).hexdigest() != item['body_sha256']:
            raise ValueError(f'MIR excerpt changed: {item["body"]}')
    inventory = json.loads((ENGINE / 'IMPORTS.json').read_text())
    for item in inventory['files']:
        path = ROOT / item['path']
        # Git normalizes text line endings. Hash the original exported bytes first,
        # then permit only CRLF->LF normalization, not arbitrary source changes.
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != item['sha256']:
            normalized = raw.replace(b'\r\n', b'\n')
            if hashlib.sha256(normalized).hexdigest() != item.get('lf_sha256', item['sha256']):
                raise ValueError(f'Imported engine file changed: {item["path"]}')
    for path in [ROOT / 'README.md', *sorted((ROOT / 'docs').glob('*.md'))]:
        text = path.read_text(encoding='utf-8')
        for link in re.findall(r'\[[^\]]*\]\(([^)]+)\)', text):
            link = link.split('#', 1)[0]
            if link and not re.match(r'^[a-zA-Z]+:', link):
                if not (path.parent / link).exists():
                    raise ValueError(f'Broken link in {path.relative_to(ROOT)}: {link}')
    print(f'PASS check: 5 source/artifact hashes, {len(words)} instructions, '
          f'64 ROM words, 3 MIR excerpts, {len(inventory["files"])} engine files, local lesson links')


def fixture(folder, n, case, assembly):
    count = ((n + 31) // 32) * 32
    a = [(17 * i + 3) & 0xFFFFFFFF for i in range(n)]
    b = [(31 * i + 7) & 0xFFFFFFFF for i in range(n)]
    if case == 'overflow':
        a = [(0xFFFFFFFF - i) & 0xFFFFFFFF for i in range(n)]
        b = [i + 2 for i in range(n)]
    c = [(x + y) & 0xFFFFFFFF for x, y in zip(a, b)]
    folder.mkdir(parents=True, exist_ok=True)
    for name, values in (('a', a), ('b', b), ('c', c)):
        padded = values + [SENTINEL] * (count - n)
        (folder / (name + '.hex')).write_text(''.join(f'{v:08x}\n' for v in padded))
    manifest = {
        'abi': 'warp32-kernel-v2', 'lanes': 32, 'word_bits': 32, 'entry_pc': 0,
        'instruction_words': 64, 'data_words': 1024,
        'program_asm': str(assembly), 'timeout_cycles': 10000,
        'expected_cycles': 70 if n == 37 else 0,
        'regions': [
            {'name': 'a', 'kind': 'input', 'base_word': 0, 'word_count': count, 'init_hex': 'a.hex'},
            {'name': 'b', 'kind': 'input', 'base_word': 128, 'word_count': count, 'init_hex': 'b.hex'},
            {'name': 'c', 'kind': 'output', 'base_word': 256, 'word_count': count, 'expected_hex': 'c.hex'},
            {'name': 'scratch', 'kind': 'scratch', 'base_word': 512, 'word_count': 512},
        ],
        'launch': {
            'grid_dim': (n + 31) // 32, 'block_dim': 32, 'length_arg': 3,
            'arguments': [
                {'kind': 'pointer', 'region': name, 'offset_bytes': 0,
                 'element_count': n, 'access': 'write' if name == 'c' else 'read'}
                for name in ('a', 'b', 'c')
            ] + [{'kind': 'i32', 'value': n}],
        },
    }
    write_json(folder / 'manifest.json', manifest)
    return c


def rtl(args):
    output = args.output.resolve() if args.output else ROOT / f'build/rtl/n{args.n}'
    assembly = args.assembly.resolve() if args.assembly else SNAPSHOTS / 'vector_add.s'
    summary = {'status': 'FAIL', 'mode': 'precompiled-assembly-to-real-rtl', 'n': args.n, 'cases': []}
    report_path = output / 'lesson-report.json'
    write_json(report_path, summary)
    try:
        for case in ('normal', 'overflow'):
            folder = output / case
            fixture(folder / 'input', args.n, case, assembly)
            log = folder / 'runner.log'
            command([sys.executable, ENGINE / 'tools/run_compiled_kernel.py',
                     '--manifest', folder / 'input/manifest.json', '--build-dir', folder / 'rtl',
                     '--iverilog-bin', args.iverilog_bin], log)
            report = json.loads((folder / 'rtl/report.json').read_text())
            simulation = (folder / 'rtl/simulation.log').read_text()
            match = re.search(r'LANE_COUNTS reads=(\d+) writes=(\d+)', simulation)
            if report['status'] != 'PASS' or not match or tuple(map(int, match.groups())) != (2 * args.n, args.n):
                raise ValueError(f'Incorrect RTL status or lane memory counts. See {log}')
            if assembly == SNAPSHOTS / 'vector_add.s':
                if (folder / 'rtl/program.hex').read_bytes() != (SNAPSHOTS / 'vector_add.hex').read_bytes():
                    raise ValueError('Runner loaded a different image from the documented snapshot')
            summary['cases'].append({'case': case, 'status': 'PASS',
                                     'valid_outputs': args.n, 'lane_reads': 2 * args.n,
                                     'lane_writes': args.n, 'rtl_report': str((folder / 'rtl/report.json').relative_to(output))})
            print(f'PASS rtl {case}: N={args.n}, blocks={(args.n + 31) // 32}, '
                  f'valid_outputs={args.n}, lane_reads={2 * args.n}, lane_writes={args.n}')
        summary['status'] = 'PASS'
    except (OSError, ValueError, RuntimeError) as error:
        summary['error'] = str(error)
        raise
    finally:
        write_json(report_path, summary)
    print(f'Report: {report_path}')


def compile_cuda(args, output):
    if os.name != 'nt':
        raise ValueError('The full host-runtime route currently requires Windows + WSL. Use rtl on Linux.')
    toolchain = args.toolchain_root
    if not toolchain:
        home = command(['wsl.exe', '-d', args.distribution, '--exec', 'printenv', 'HOME'], output / 'wsl-home.log').strip()
        toolchain = home + '/cuda-to-rtl-toolchain/llvm-20.1.8'
    text = command([sys.executable, ENGINE / 'tools/compile_cuda.py',
                    '--source', EXAMPLE / 'vector_add.cu', '--output-dir', output,
                    '--run', '--host-arg', str(args.n), '--optimization', '2',
                    '--toolchain-root', toolchain, '--wsl-distribution', args.distribution,
                    '--iverilog-bin', args.iverilog_bin], output / 'lesson-driver.log')
    report = json.loads((output / 'report.json').read_text())
    if report['status'] != 'PASS' or not report['rtl_validated'] or len(report.get('runtime_launches', [])) != 2:
        raise ValueError('Expected two real host-runtime/RTL launches')
    print(text.strip())
    print(f'IR: {output / "kernel.ll"}')
    print(f'Assembly: {output / "backend/program.s"}')


def cuda(args):
    output = args.output.resolve() if args.output else ROOT / f'build/cuda/n{args.n}'
    summary = {'status': 'FAIL', 'mode': 'cuda-source-to-host-runtime-to-real-rtl', 'n': args.n}
    report_path = output / 'lesson-report.json'
    write_json(report_path, summary)
    try:
        compile_cuda(args, output)
        summary['status'] = 'PASS'
        summary['compiler_report'] = 'report.json'
    except (OSError, ValueError, RuntimeError) as error:
        summary['error'] = str(error)
        raise
    finally:
        write_json(report_path, summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    sub.add_parser('check', help='Check snapshots and documentation; no LLVM or simulator required')
    for mode in ('rtl', 'cuda'):
        p = sub.add_parser(mode, help='Replay assembly in RTL' if mode == 'rtl' else 'Compile CUDA and launch RTL')
        p.add_argument('--n', type=int, choices=range(1, 97), default=37, metavar='1..96')
        p.add_argument('--output', type=Path)
        p.add_argument('--iverilog-bin', default='C:/iverilog/bin' if os.name == 'nt' else '')
        if mode == 'rtl':
            p.add_argument('--assembly', type=Path, help='Experiment with a copy; expected results still specify vector add')
        else:
            p.add_argument('--toolchain-root', default='', help='WSL Linux absolute root containing build/bin/llc and clang++')
            p.add_argument('--distribution', default='Ubuntu-24.04')
    args = parser.parse_args(argv)
    try:
        {'check': check, 'rtl': rtl, 'cuda': cuda}[args.mode](args)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
        print(f'FAIL: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
