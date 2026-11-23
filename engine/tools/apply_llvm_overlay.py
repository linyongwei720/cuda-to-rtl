#!/usr/bin/env python3
"""Apply the local Warp32 overlay only to its pinned, dedicated LLVM source tree."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def apply(project, root):
    lock=json.loads((project/'compiler/toolchain.lock.json').read_text())
    source=root/'source'
    marker=source/'.warp32-source-sha256'
    if not marker.is_file() or marker.read_text().strip()!=lock['source_sha256']:
        raise ValueError('Refusing to patch source without the pinned Warp32 archive identity')
    patches=[]
    for name in ('triple','intrinsics'):
        prefix=project/'compiler/patches'/f'llvm-20.1.8-warp32-{name}'
        metadata=json.loads(Path(str(prefix)+'.files.json').read_text())
        states=[]
        for relative,hashes in metadata.items():
            actual=digest(source/relative)
            if actual==hashes['original_sha256']: states.append('original')
            elif actual==hashes['patched_sha256']: states.append('patched')
            else: raise ValueError(f'Upstream file has unrecognized edits; refusing overwrite: {relative}')
        if len(set(states))!=1:
            raise ValueError(f'Partially applied {name} patch; reconcile edits before retrying')
        patches.append((Path(str(prefix)+'.patch'),states[0]))
    ir_file=project/'compiler/llvm-ir/IntrinsicsWarp32.td'
    ir_destination=source/'llvm/include/llvm/IR/IntrinsicsWarp32.td'
    ir_stamp=source/'.warp32-ir-overlay.json'
    prior_ir=json.loads(ir_stamp.read_text()) if ir_stamp.is_file() else {}
    if ir_destination.exists() and digest(ir_destination) not in (prior_ir.get('sha256'),digest(ir_file)):
        raise ValueError('Intrinsic definition has manual source-tree edits')
    target=source/'llvm/lib/Target/Warp32'
    stamp=target/'.warp32-overlay.json'
    if target.exists() and not stamp.is_file():
        raise ValueError(f'Refusing to overwrite untracked target directory: {target}')
    previous=json.loads(stamp.read_text()) if stamp.is_file() else {}
    overlay=project/'compiler/llvm-target/Warp32'
    files={str(p.relative_to(overlay)):p for p in overlay.rglob('*') if p.is_file()}
    for relative,path in files.items():
        destination=target/relative
        if destination.exists() and digest(destination) not in (previous.get(relative),digest(path)):
            raise ValueError(f'Target file has manual source-tree edits: {destination}')
    if not ir_destination.exists() or digest(ir_destination)!=digest(ir_file):
        shutil.copyfile(ir_file,ir_destination)
    ir_stamp.write_text(json.dumps({'sha256':digest(ir_file)})+'\n')
    for patch,state in patches:
        if state=='original':
            subprocess.run(['git','apply','--check',str(patch)],cwd=source,check=True)
            subprocess.run(['git','apply',str(patch)],cwd=source,check=True)
    hashes={}
    for relative,path in files.items():
        destination=target/relative
        destination.parent.mkdir(parents=True,exist_ok=True)
        # Avoid touching identical files and triggering unnecessary rebuilds.
        if not destination.is_file() or digest(destination)!=digest(path):
            shutil.copyfile(path,destination)
        hashes[relative]=digest(path)
    stamp.write_text(json.dumps(hashes,indent=2)+'\n')
    print(f'Warp32 overlay ready: {target} ({len(files)} files, pinned {lock["llvm_commit"]})')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--toolchain-root',type=Path,required=True)
    args=parser.parse_args()
    try:
        apply(args.project.resolve(),args.toolchain_root.resolve())
    except (ValueError,OSError,subprocess.CalledProcessError) as error:
        parser.exit(1,f'Overlay error: {error}\n')
