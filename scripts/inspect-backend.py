#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Export real MIR after instruction selection, allocation and pseudo expansion."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STAGES = ('finalize-isel', 'virtregrewriter', 'postrapseudos')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--toolchain-root', default='', help='Linux SDK root containing build/bin/llc')
    parser.add_argument('--distribution', default='Ubuntu-24.04')
    parser.add_argument('--output', type=Path, default=ROOT / 'build/backend-walkthrough')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report = {'status': 'FAIL', 'input': 'examples/vector_add/snapshots/vector_add.ll',
              'scope': 'compiler MIR inspection; does not run RTL or rebuild LLVM', 'stages': []}
    report_path = output / 'report.json'

    def save():
        report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')

    def linux_command(argv):
        return ['wsl.exe', '-d', args.distribution, '--exec', *argv] if os.name == 'nt' else argv

    def run(argv):
        result = subprocess.run([str(v) for v in argv], capture_output=True,
                                text=True, encoding='utf-8', errors='replace')
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or result.stdout.strip() or 'Command failed')
        return result.stdout

    def linux_path(path):
        return run(linux_command(['wslpath', '-a', '-u', path.as_posix()])).strip() if os.name == 'nt' else str(path)

    save()
    try:
        sdk = args.toolchain_root
        if not sdk:
            home = run(linux_command(['printenv', 'HOME'])).strip()
            sdk = home + '/cuda-to-rtl-toolchain/llvm-20.1.8'
        llc = sdk.rstrip('/') + '/build/bin/llc'
        version = run(linux_command([llc, '--version']))
        if 'LLVM version 20.1.8' not in version or 'warp32' not in version:
            raise ValueError('Expected LLVM 20.1.8 with the registered Warp32 target')
        report['llvm_version'] = '20.1.8'
        source = ROOT / report['input']
        report['input_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
        for number, stage in enumerate(STAGES, 1):
            mir = output / f'{number:02}-{stage}.mir'
            argv = [llc, '-mtriple=warp32-unknown-none', '-O2', '-verify-machineinstrs',
                    '-warp32-data-words=1024', '-warp32-scratch-base=512',
                    '-warp32-scratch-words=512', '-stop-after=' + stage,
                    linux_path(source), '-o', linux_path(mir)]
            # The command is logged to help diagnose failed passes, but only the
            # portable body excerpt is a published teaching artifact.
            (output / f'{number:02}-command.json').write_text(json.dumps(argv, indent=2) + '\n')
            run(linux_command(argv))
            text = mir.read_text(encoding='utf-8')
            start = text.find('body:')
            if start < 0:
                raise ValueError(f'{stage}: missing MIR body')
            body = text[start:].strip() + '\n'
            if stage == 'finalize-isel':
                if '%0:vr = SREG 8' not in body or body.count('GLOBAL_LOAD') != 2:
                    raise ValueError('Instruction selection did not produce expected virtual registers/loads')
            elif stage == 'virtregrewriter':
                if '$v1 = SREG 8' not in body or body.count('GLOBAL_LOAD') != 2 or ':vr' in body:
                    raise ValueError('Physical allocation stage differs from the documented example')
            else:
                if 'GLOBAL_LOAD' in body or 'GLOBAL_STORE' in body or body.count('BUNDLE') != 3:
                    raise ValueError('Masked memory pseudos were not expanded into three bundles')
                if body.count('LOADG') != 2 or body.count('STOREG') != 1:
                    raise ValueError('Unexpected memory operations after pseudo expansion')
            excerpt = output / f'{number:02}-{stage}.body.txt'
            excerpt.write_text(body, encoding='utf-8', newline='\n')
            report['stages'].append({'pass': stage, 'status': 'PASS', 'mir': mir.name,
                                     'body': excerpt.name,
                                     'body_sha256': hashlib.sha256(excerpt.read_bytes()).hexdigest()})
            print(f'PASS {stage}: {excerpt}')
        report['status'] = 'PASS'
    except (OSError, ValueError, RuntimeError) as error:
        report['error'] = str(error)
        print(f'FAIL: {error}', file=sys.stderr)
        return 1
    finally:
        save()
    print(f'Report: {report_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
