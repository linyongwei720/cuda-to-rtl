#!/usr/bin/env python3
"""Add the pinned clang source component without touching unrelated LLVM trees."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

def main():
    p=argparse.ArgumentParser();p.add_argument('--toolchain-root',required=True,type=Path);p.add_argument('--archive',required=True,type=Path)
    a=p.parse_args();project=Path(__file__).resolve().parents[1];lock=json.loads((project/'compiler/toolchain.lock.json').read_text())
    root=a.toolchain_root.resolve();source=root/'source';marker=source/'.warp32-clang-source-sha256'
    origin=source/'.warp32-source-sha256'
    if not origin.is_file() or origin.read_text().strip()!=lock['source_sha256']:raise RuntimeError('Not a project-owned pinned LLVM source tree')
    if (source/'clang').exists():
        if not marker.is_file() or marker.read_text().strip()!=lock['source_sha256']:raise RuntimeError('Refusing to overwrite unmarked clang sources')
    else:
        with a.archive.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
        if digest!=lock['source_sha256']:raise RuntimeError('Pinned LLVM archive SHA256 mismatch')
        prefix='llvm-project-'+lock['llvm_tag']+'/clang/'
        with tarfile.open(a.archive,'r:gz') as archive:
            for member in archive:
                if not member.name.startswith(prefix):continue
                relative=Path(member.name).parts[1:]
                if not relative or relative[0]!='clang' or '..' in relative:raise RuntimeError('Unsafe archive path')
                member.name=str(Path(*relative));archive.extract(member,source,filter='data')
        if not (source/'clang/CMakeLists.txt').is_file():raise RuntimeError('Missing clang component in archive')
        marker.write_text(digest+'\n')
    print('Pinned Clang source ready:',source/'clang')

if __name__=='__main__':main()
