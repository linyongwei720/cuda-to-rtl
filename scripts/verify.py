#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Run real RTL boundary cases and require a corrupted kernel to fail."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--iverilog-bin', default='C:/iverilog/bin' if sys.platform == 'win32' else '')
    args = parser.parse_args()
    output = ROOT / 'build/verification'
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / 'report.json'
    report = {'status': 'FAIL', 'tests': []}

    def save():
        report_path.write_text(json.dumps(report, indent=2) + '\n')

    def run(arguments, log):
        result = subprocess.run([sys.executable, ROOT / 'scripts/lesson.py', *arguments],
                                cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace')
        log.write_text(result.stdout + result.stderr, encoding='utf-8')
        return result

    save()
    try:
        checked = run(['check'], output / 'check.log')
        if checked.returncode:
            raise RuntimeError(checked.stdout + checked.stderr)
        report['tests'].append({'name': 'static-check', 'status': 'PASS'})
        for n in (1, 32, 37, 65, 96):
            result = run(['rtl', '--n', str(n), '--output', str(output / f'n{n}'),
                          '--iverilog-bin', args.iverilog_bin], output / f'n{n}.log')
            if result.returncode:
                raise RuntimeError(result.stdout + result.stderr)
            lesson = json.loads((output / f'n{n}/lesson-report.json').read_text())
            if lesson['status'] != 'PASS' or len(lesson['cases']) != 2:
                raise ValueError(f'Missing normal/overflow passes for n={n}')
            report['tests'].append({'name': f'rtl-n{n}-normal-overflow', 'status': 'PASS'})
            print(f'PASS boundary n={n}: normal + overflow')
        assembly = (ROOT / 'examples/vector_add/snapshots/vector_add.s').read_text()
        if assembly.count('ADD V3, V5, V4') != 1:
            raise ValueError('Cannot identify the actual vector addition instruction')
        broken = output / 'vector_sub.s'
        broken.write_text(assembly.replace('ADD V3, V5, V4', 'SUB V3, V5, V4'))
        result = run(['rtl', '--n', '37', '--assembly', str(broken),
                      '--output', str(output / 'must-fail'), '--iverilog-bin', args.iverilog_bin],
                     output / 'must-fail.log')
        failed = json.loads((output / 'must-fail/lesson-report.json').read_text())
        simlog = (output / 'must-fail/normal/rtl/simulation.log').read_text()
        if result.returncode == 0 or failed['status'] != 'FAIL' or 'Output/guard mismatch' not in simlog:
            raise ValueError('Wrong-result kernel was not rejected by actual RTL output checking')
        report['tests'].append({'name': 'wrong-result-rejected', 'status': 'PASS'})
        print('PASS negative: wrong-result kernel produced a real mismatch and FAIL')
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
