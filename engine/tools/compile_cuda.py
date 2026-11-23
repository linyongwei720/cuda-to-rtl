#!/usr/bin/env python3
"""Real Clang CUDA AST -> Warp32 IR -> machine image, optionally run host + RTL."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
if __package__:from .process_output import run_text
else:from process_output import run_text
import uuid
if __package__:from .cuda_frontend import convert_ast,kernel_signature,CUDAError
else:from cuda_frontend import convert_ast,kernel_signature,CUDAError
if __package__:from .ptx_frontend import convert_ptx
else:from ptx_frontend import convert_ptx
if __package__:from .memory_mode import add_memory_arguments,memory_arguments,module_memory
else:from memory_mode import add_memory_arguments,memory_arguments,module_memory

ROOT=Path(__file__).resolve().parents[1]

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True,type=Path);p.add_argument('--output-dir',required=True,type=Path)
    p.add_argument('--toolchain-root',default='');p.add_argument('--wsl-distribution',default='Ubuntu-24.04');p.add_argument('--optimization',choices=('0','2'),default='2')
    p.add_argument('--manifest',action='append',type=Path,default=[]);p.add_argument('--run',action='store_true');p.add_argument('--host-arg',action='append',default=[])
    p.add_argument('--device-frontend',choices=('ast','ptx'),default='ast')
    p.add_argument('--ptx-optimization',choices=('0','2'),help='Clang PTX generation level; default matches Warp32 --optimization')
    p.add_argument('--block-threads',type=int,choices=(32,64),default=32)
    p.add_argument('--data-words',type=int,default=1024);p.add_argument('--instruction-words',type=int,default=64)
    p.add_argument('--scratch-base',type=int,default=512);p.add_argument('--scratch-words',type=int,default=512)
    p.add_argument('--warps',type=int,choices=(1,2,4,8),default=1,help='resident independent 32-thread blocks; legacy default=1')
    p.add_argument('--issue-quantum',type=int,default=1,help='bounded shared-core arbitration epoch,1..256; default round-robin')
    p.add_argument('--compact-index',action='store_true')
    p.add_argument('--iverilog-bin',default='C:/iverilog/bin');add_memory_arguments(p);a=p.parse_args(argv)
    output=a.output_dir.resolve();output.mkdir(parents=True,exist_ok=True);source=a.source.resolve();report_path=output/'report.json'
    if source.parent==output: p.error('CUDA source must be outside the generated output directory')
    report={'status':'FAIL','stage':'configure','source':str(source),'rtl_validated':False,'commands':[]};report_path.write_text(json.dumps(report)+'\n')
    def run(stage,command,timeout=120):
        report['stage']=stage
        result=run_text(list(map(str,command)),cwd=ROOT,capture_output=True,timeout=timeout)
        (output/(stage+'.log')).write_text(result.stdout+result.stderr,encoding='utf-8')
        report['commands'].append({'stage':stage,'argv':list(map(str,command)),'returncode':result.returncode})
        if result.returncode:raise RuntimeError(stage+': '+result.stderr+(result.stdout[:2000] if not stage.endswith('-ast') else ''))
        return result.stdout
    def linux(path):
        return run('path-'+path.name,['wsl.exe','-d',a.wsl_distribution,'--exec','wslpath','-a','-u',path.as_posix()]).strip() if sys.platform=='win32' else str(path)
    def wsl(command):return ['wsl.exe','-d',a.wsl_distribution,'--exec',*command] if sys.platform=='win32' else command
    try:
        if getattr(a,'shuffle_mode','none')!='none':raise ValueError('CUDA/PTX shuffle source operators are not enabled; use explicit LLVM IR')
        if a.ptx_optimization is not None and a.device_frontend!='ptx':raise ValueError('--ptx-optimization requires the PTX device frontend')
        if __package__:from .kernel_layout import multiwarp_layout
        else:from kernel_layout import multiwarp_layout
        report.update(multiwarp_layout(a.warps,a.data_words,a.scratch_base,a.scratch_words))
        if a.block_threads==64 and (a.warps<2 or a.device_frontend!='ast'):raise ValueError('Cooperative CUDA64 requires >=2 slots and the AST frontend')
        if not 1<=a.issue_quantum<=256 or (a.warps==1 and a.issue_quantum!=1):raise ValueError('issue quantum requires1..256 and shared multi-warp runtime')
        if source.suffix.lower()!='.cu':raise ValueError('CUDA frontend requires a .cu source')
        root=a.toolchain_root
        if not root:
            home=run('wsl-home',wsl(['printenv','HOME'])).strip();root=home+'/warp32-toolchain/llvm-20.1.8'
        clang=root+'/build/bin/clang++';version=run('clang-version',wsl([clang,'--version']))
        if not re.search(r'clang version 20\.1\.8\b',version):raise ValueError('Pinned Clang 20.1.8 required; run build-warp32-cuda.ps1')
        snapshot=output/'source.cu';snapshot.write_bytes(source.read_bytes());report['source_sha256']=hashlib.sha256(snapshot.read_bytes()).hexdigest()
        include=linux(ROOT/'runtime/include');src=linux(snapshot)
        device_arch=['--cuda-gpu-arch=sm_50'] if a.device_frontend=='ptx' else []
        ast_text=run('clang-device-ast',wsl([clang,*device_arch,'--target=x86_64-unknown-linux-gnu','-x','cuda','--cuda-device-only','-nocudainc','-nocudalib','-std=c++17',
            '-fsyntax-only','-I'+include,'-I'+linux(source.parent),'-include','cuda_runtime.h','-Xclang','-ast-dump=json',src]))
        ast_path=output/'device.ast.json';ast_path.write_text(ast_text,encoding='utf-8')
        report['ast_sha256']=hashlib.sha256(ast_path.read_bytes()).hexdigest()
        report['stage']='vectorize';ir,metadata=convert_ast(json.loads(ast_text),a.block_threads,a.simt_mode,a.atomic_mode,linux(ROOT/'runtime/include/warp32_atomic_builtins.h') if a.atomic_mode!='none' else None)
        if metadata.get('simt_control') and a.device_frontend!='ast':raise CUDAError('CUDA SIMT control currently requires the AST device frontend')
        report['device_frontend']=a.device_frontend
        if a.device_frontend=='ptx':
            ptx_optimization=a.ptx_optimization if a.ptx_optimization is not None else a.optimization
            report['ptx_device_optimization']=ptx_optimization
            (output/'ast-kernel.ll').write_text(ir,encoding='utf-8')
            ptx_path=output/'device.ptx'
            run('clang-device-ptx',wsl([clang,'--target=x86_64-unknown-linux-gnu','-x','cuda','--cuda-device-only',
                '--cuda-gpu-arch=sm_50','-nocudainc','-nocudalib','-std=c++17','-O'+ptx_optimization,
                '-DWARP32_PTX_DEVICE','-I'+include,'-I'+linux(source.parent),'-include','cuda_runtime.h',
                '-Xclang','-target-feature','-Xclang','+ptx60','-S',src,'-o',linux(ptx_path)]),timeout=180)
            report['stage']='ptx-vectorize';ir,ptx_metadata=convert_ptx(ptx_path.read_text(encoding='utf-8'),a.data_words,a.atomic_mode)
            if __package__:from .simt_mode import annotate_generated_ir
            else:from simt_mode import annotate_generated_ir
            ir=annotate_generated_ir(ir,a.simt_mode)
            if ptx_metadata['mangled_name']!=metadata['mangled_name'] or \
               [(x['kind'],x.get('access')) for x in ptx_metadata['parameters']]!=[(x['kind'],x.get('access')) for x in metadata['parameters']]:
                raise CUDAError('PTX/AST kernel ABI differs')
            if a.atomic_mode!='none':
                # The runtime consumes certificates derived from PTX itself.
                # Keep source C++ types for the independently checked host ABI.
                for source_parameter,ptx_parameter in zip(metadata['parameters'],ptx_metadata['parameters']):
                    if source_parameter['kind']=='pointer':source_parameter['access_bounds']=ptx_parameter['access_bounds']
                metadata.update(atomic_source=ptx_metadata['atomic_source'],bounds_contract=ptx_metadata['bounds_contract'])
            (output/'ptx-kernel.json').write_text(json.dumps(ptx_metadata,indent=2)+'\n')
            report['ptx_sha256']=hashlib.sha256(ptx_path.read_bytes()).hexdigest();report['ptx_kernel']=ptx_metadata
        (output/'kernel.ll').write_text(ir,encoding='utf-8')
        host_ast=run('clang-host-ast',wsl([clang,'--target=x86_64-unknown-linux-gnu','-x','cuda','--cuda-host-only','-nocudainc','-nocudalib','-std=c++17',
            '-fsyntax-only','-I'+include,'-I'+linux(source.parent),'-include','cuda_runtime.h','-Xclang','-ast-dump=json',src]))
        (output/'host.ast.json').write_text(host_ast,encoding='utf-8')
        if kernel_signature(json.loads(host_ast))!=(metadata['kernel'],[x['cuda_type'] for x in metadata['parameters']]):
            raise CUDAError('host/device kernel signature differs')
        (output/'cuda-kernel.json').write_text(json.dumps(metadata,indent=2)+'\n')
        report['kernel']=metadata;report['clang_version']=version.strip()
        if a.atomic_mode!='none' and a.manifest:
            report['stage']='validate-atomic-launch'
            if __package__:from .atomic_manifest_preflight import validate_atomic_manifest
            else:from atomic_manifest_preflight import validate_atomic_manifest
            proofs=[validate_atomic_manifest(metadata,p,a.data_words) for p in a.manifest]
            (output/'atomic-launch-bounds.json').write_text(json.dumps(proofs,indent=2)+'\n')
        backend=output/'backend'
        command=[sys.executable,ROOT/'tools/compile_warp32.py','--source',output/'kernel.ll','--output-dir',backend,
            '--toolchain-root',root,'--wsl-distribution',a.wsl_distribution,'--optimization',a.optimization,'--data-words',a.data_words,
            '--instruction-words',a.instruction_words,'--scratch-base',a.scratch_base,'--scratch-words',a.scratch_words,'--iverilog-bin',a.iverilog_bin]
        if a.warps!=1:command+=['--warps',a.warps]
        if a.issue_quantum!=1:command+=['--issue-quantum',a.issue_quantum]
        command+=memory_arguments(a)
        if a.compact_index:command+=['--compact-index']
        for manifest in a.manifest:command+=['--manifest',manifest.resolve()]
        run('warp32-backend',command,timeout=180)
        b=json.loads((backend/'report.json').read_text(encoding='utf-8'));report['backend_report']=str(backend/'report.json')
        if b['status']!='PASS':raise RuntimeError('Backend did not pass')
        report.update(program_sha256=b['program_sha256'],instruction_count=b['instruction_count'],cases=b['cases'],rtl_validated=b['rtl_validated'])
        module={'format':'warp32-cuda-module-v1',**metadata,'program_hex':b['program_hex'],'program_sha256':b['program_sha256'],
                'data_words':a.data_words,'instruction_words':a.instruction_words,'scratch':b['scratch'],
                'windows_python':sys.executable,'iverilog_bin':a.iverilog_bin,'warps':a.warps,'issue_quantum':a.issue_quantum,**module_memory(a)}
        if a.atomic_mode!='none':
            if b.get('atomic_encoding')!=module['atomic_encoding']:raise ValueError('Compiler/module atomic_encoding differs')
            report.update(atomic_mode=a.atomic_mode,atomic_encoding=b['atomic_encoding'])
            module['kernel_abi']=b['kernel_abi']
        module_path=output/'module.json';module_path.write_text(json.dumps(module,indent=2)+'\n')
        if a.run:
            if sys.platform!='win32':raise ValueError('This host/RTL bridge currently requires the Windows driver with WSL')
            kinds=[0 if x['kind']=='i32' else {'read':1,'write':2,'readwrite':3}[x['access']] for x in metadata['parameters']]
            runtime_directory=output/'runtime'/uuid.uuid4().hex;report['runtime_directory']=str(runtime_directory);report['runtime_base_directory']=str(runtime_directory)
            registration='\nstatic const int w32_parameter_kinds[]={'+','.join(map(str,kinds))+'};\n'
            registration+='struct W32AutoRegister { W32AutoRegister() { warp32RegisterKernel((const void*)&'+metadata['kernel']+','+\
                json.dumps(linux(module_path))+','+json.dumps(linux(ROOT/'tools/cuda_runtime_bridge.py'))+',w32_parameter_kinds,'+str(len(kinds))+','+str(a.data_words)+','+str(b['scratch']['base_word'])+','+json.dumps(linux(runtime_directory))+','+str(a.block_threads)+'); } };\nstatic W32AutoRegister w32_auto_register;\n'
            host=output/'host.cu';host.write_bytes(snapshot.read_bytes()+registration.encode('utf-8'))
            executable=output/'cuda-host'
            runtime_object=output/'runtime.o'
            host_object=output/'host.o'
            run('clang-runtime',wsl([clang,'--target=x86_64-unknown-linux-gnu','-std=c++17','-Wno-ignored-attributes',
                '-I'+include,'-c',linux(ROOT/'runtime/warp32_runtime.cpp'),'-o',linux(runtime_object)]),timeout=120)
            run('clang-host',wsl([clang,'--target=x86_64-unknown-linux-gnu','--cuda-host-only','-nocudainc','-nocudalib','-std=c++17','-Wno-ignored-attributes',
                '-I'+include,'-I'+linux(source.parent),'-include','cuda_runtime.h','-c',linux(host),'-o',linux(host_object)]),timeout=120)
            run('clang-link',wsl([clang,'--target=x86_64-unknown-linux-gnu',linux(host_object),linux(runtime_object),'-o',linux(executable)]),timeout=120)
            receipt=output/'runtime-receipt.json'
            receipt.unlink(missing_ok=True)
            stdout=run('host-runtime',wsl(['env','WARP32_RUNTIME_RECEIPT='+linux(receipt),linux(executable),*a.host_arg]),timeout=180)
            if not receipt.is_file():raise RuntimeError('Host exited without a real RTL launch')
            if __package__:from .cuda_runtime_bridge import native_path
            else:from cuda_runtime_bridge import native_path
            instance=native_path(json.loads(receipt.read_text())['runtime_directory']).resolve()
            if instance.parent!=runtime_directory.resolve():raise RuntimeError('Runtime receipt escaped its registered output directory')
            runtime_directory=instance;report['runtime_directory']=str(instance)
            reports=sorted(runtime_directory.glob('launch-*/rtl/report.json'),key=lambda x:int(x.parents[1].name.split('-')[-1]))
            if not reports:raise RuntimeError('Host exited without a real RTL launch')
            report['runtime_launches']=[str(x) for x in reports];report['host_stdout']=stdout
            for path in reports:
                result=json.loads(path.read_text(encoding='utf-8'))
                if result['status']!='PASS' or result.get('validation')!='runtime-protected-memory':raise RuntimeError('Runtime launch was not validated')
            report['rtl_validated']=True;print(stdout.strip())
        report.update(status='PASS',stage='complete')
        suffix=' -> host runtime -> RTL' if a.run else ' -> RTL' if report['rtl_validated'] else ''
        print('PASS: Clang CUDA -> '+('PTX -> ' if a.device_frontend=='ptx' else '')+'Warp32 vector IR -> hex'+suffix);print(report_path)
    except (ValueError,OSError,RuntimeError,subprocess.SubprocessError) as error:
        report['error']=str(error);print('FAIL:',error,file=sys.stderr)
    report_path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');return 0 if report['status']=='PASS' else 1

if __name__=='__main__':sys.exit(main())
