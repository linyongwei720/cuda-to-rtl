#!/usr/bin/env python3
"""Compile restricted Warp32 LLVM IR once and optionally validate data sets in RTL."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
if __package__:from .process_output import run_text
else:from process_output import run_text

if __package__:
    from .warp32_asm import assemble, hex_image, validate_capacity
    from .run_compiled_kernel import number, path_field
    from .kernel_layout import validate_layout, validate_scratch,multiwarp_layout,validate_issue_quantum
    from .launch_abi import validate_launch,ABI_V1,ABI_V2,ABI_V3
    from .memory_mode import validate_memory_mode,ELASTIC,add_memory_arguments,selected_memory,memory_configuration
    from .fp_mode import validate_fp_mode,fp_configuration,selected_fp,FP32
    from .atomic_mode import atomic_configuration,selected_atomic,GLOBAL_ADD
    from .simt_mode import validate_simt_mode,simt_configuration,selected_simt,SIMT
    from .shuffle_mode import validate_shuffle_mode,shuffle_configuration,selected_shuffle,IDX
else:
    from warp32_asm import assemble, hex_image, validate_capacity
    from run_compiled_kernel import number, path_field
    from kernel_layout import validate_layout, validate_scratch,multiwarp_layout,validate_issue_quantum
    from launch_abi import validate_launch,ABI_V1,ABI_V2,ABI_V3
    from memory_mode import validate_memory_mode,ELASTIC,add_memory_arguments,selected_memory,memory_configuration
    from fp_mode import validate_fp_mode,fp_configuration,selected_fp,FP32
    from atomic_mode import atomic_configuration,selected_atomic,GLOBAL_ADD
    from simt_mode import validate_simt_mode,simt_configuration,selected_simt,SIMT
    from shuffle_mode import validate_shuffle_mode,shuffle_configuration,selected_shuffle,IDX

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / 'compiler/tests/kernels/vector_add.ll'


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bind_manifest(path, program, instruction_words, data_words,warps=None,issue_quantum=None,memory_mode=None,memory_backend=None,memory_seed=None,fp_mode=None,simt_mode=None,atomic_mode=None,atomic_encoding=None,shuffle_mode=None,memory_slots=None):
    """Bind only the compiled image; data paths keep their original directory base."""
    manifest = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(manifest, dict) or manifest.get('abi') not in (ABI_V1,ABI_V2,ABI_V3):
        raise ValueError(f'{path}: unsupported ABI')
    number(manifest, 'lanes', 32, 32)
    number(manifest, 'word_bits', 32, 32)
    number(manifest, 'entry_pc', 0, 0)
    if number(manifest, 'instruction_words', 1, 524288) != instruction_words:
        raise ValueError(f'{path}: instruction_words differs from compiler configuration')
    if number(manifest, 'data_words', 32, 1048576) != data_words:
        raise ValueError(f'{path}: data_words differs from compiler configuration')
    regions = manifest.get('regions')
    if not isinstance(regions, list):
        raise ValueError(f'{path}: regions must be a list')
    scratch=validate_layout(regions,data_words)
    if memory_mode is not None:
        validate_memory_mode(memory_mode)
        if 'memory_mode' in manifest and manifest['memory_mode']!=memory_mode:
            raise ValueError('Manifest/compiler memory mode differs')
        if memory_mode!= 'legacy':manifest['memory_mode']=memory_mode
    for key,value in (('memory_backend',memory_backend),('memory_seed',memory_seed),('memory_slots',memory_slots)):
        if value is not None:
            if key in manifest and (type(manifest[key]) is not type(value) or manifest[key]!=value):
                raise ValueError('Manifest/compiler memory configuration differs: '+key)
            manifest[key]=value
    if fp_mode is not None:
        validate_fp_mode(fp_mode)
        if 'fp_mode' in manifest and manifest['fp_mode']!=fp_mode:raise ValueError('Manifest/compiler fp_mode differs')
        if fp_mode!='none':manifest['fp_mode']=fp_mode
    if simt_mode is not None:
        validate_simt_mode(simt_mode)
        if 'simt_mode' in manifest and manifest['simt_mode']!=simt_mode:raise ValueError('Manifest/compiler simt_mode differs')
        if simt_mode!='none':manifest['simt_mode']=simt_mode
    if atomic_mode is not None:
        settings=dict(atomic_mode=atomic_mode,memory_mode=manifest.get('memory_mode','legacy'),fp_mode=manifest.get('fp_mode','none'))
        if atomic_encoding is not None:settings['atomic_encoding']=atomic_encoding
        selected=atomic_configuration(settings)
        if 'atomic_mode' in manifest and manifest['atomic_mode']!=atomic_mode:raise ValueError('Manifest/compiler atomic_mode differs')
        if atomic_mode!='none':
            if 'atomic_encoding' in manifest and manifest['atomic_encoding']!=selected['atomic_encoding']:raise ValueError('Manifest/compiler atomic_encoding differs')
            manifest.update(selected)
    atomic_configuration(manifest)
    simt_configuration(manifest)
    if shuffle_mode is not None:
        validate_shuffle_mode(shuffle_mode)
        if 'shuffle_mode' in manifest and manifest['shuffle_mode']!=shuffle_mode:raise ValueError('Manifest/compiler shuffle_mode differs')
        if shuffle_mode!='none':manifest['shuffle_mode']=shuffle_mode
    shuffle_configuration(manifest)
    if warps is not None:
        if type(warps) is not int or ('warps' in manifest and (type(manifest['warps']) is not int or manifest['warps']!=warps)):
            raise ValueError('Manifest/compiler warp configuration differs')
        manifest['warps']=warps
    multiwarp_layout(manifest.get('warps',1),data_words,*scratch)
    if issue_quantum is not None:
        validate_issue_quantum(issue_quantum)
        if 'issue_quantum' in manifest and validate_issue_quantum(manifest['issue_quantum'])!=issue_quantum:raise ValueError('Manifest/compiler issue quantum differs')
        manifest['issue_quantum']=issue_quantum
    validate_issue_quantum(manifest.get('issue_quantum',1))
    memory_configuration(manifest)
    validate_launch(manifest)
    for region in regions:
        if not isinstance(region, dict):
            raise ValueError(f'{path}: region must be an object')
        for field in ('init_hex', 'expected_hex'):
            if field in region:
                region[field] = str(path_field(region, field, path.parent))
    # Input manifests are data/layout contracts; stale assembly/hex is never run.
    manifest.pop('program_asm', None)
    manifest['program_hex'] = str(program)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, action='append', default=[])
    parser.add_argument('--validate-vector-add', action='store_true',
                        help='use bundled normal/overflow cases if no explicit manifests')
    parser.add_argument('--optimization', choices=('0', '1', '2', '3'), default='2')
    parser.add_argument('--compact-index',action='store_true')
    parser.add_argument('--instruction-words', type=int, default=64)
    parser.add_argument('--data-words', type=int, default=512)
    parser.add_argument('--scratch-base', type=int)
    parser.add_argument('--scratch-words', type=int)
    parser.add_argument('--warps',type=int,choices=(1,2,4,8),help='override omitted manifest resident-slot count; timing contracts remain checked')
    parser.add_argument('--issue-quantum',type=int,help='override omitted manifest bounded issue epoch; does not change machine code')
    add_memory_arguments(parser)
    parser.add_argument('--wsl-distribution', default='Ubuntu-24.04')
    parser.add_argument('--toolchain-root', default='')
    parser.add_argument('--iverilog-bin', default='C:/iverilog/bin' if sys.platform=='win32' else '')
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = args.source.resolve()
    report_path = output / 'report.json'
    generated_names = ('report.json', 'program.s', 'program.hex', 'llvm-version.log',
                       'llc.log', 'wsl-home.log', 'map-kernel.ll.log', 'map-program.s.log',
                       'kernel-abi.json','map-kernel-abi.json.log')
    if source in {output/name for name in generated_names}:
        parser.error('source path collides with a generated output; choose another output-dir')
    report = {'status': 'FAIL', 'stage': 'configure', 'source': str(source),
              'rtl_validated': False, 'commands': [], 'cases': []}
    report_path.write_text(json.dumps(report, indent=2)+'\n')

    def run(stage, command):
        result = run_text([str(x) for x in command], cwd=ROOT,
                                capture_output=True, timeout=120)
        log = output / (stage+'.log')
        log.write_text(result.stdout+result.stderr, encoding='utf-8')
        report['commands'].append({'stage': stage, 'argv': list(map(str, command)),
                                   'returncode': result.returncode, 'log': str(log)})
        if result.returncode:
            raise RuntimeError(f'{stage} failed ({result.returncode}): {result.stdout}{result.stderr}\nLog: {log}')
        return result.stdout.strip()

    def linux_path(path):
        if sys.platform != 'win32':
            return str(path)
        return run('map-'+path.name, ['wsl.exe','-d',args.wsl_distribution,
                                      '--exec','wslpath','-a','-u',path.as_posix()])

    def llvm_command(executable, *arguments):
        command = [executable, *arguments]
        if sys.platform == 'win32':
            return ['wsl.exe','-d',args.wsl_distribution,'--exec',*command]
        return command

    try:
        validate_capacity(args.instruction_words, args.data_words)
        memory_config=selected_memory(args)
        fp_config=selected_fp(args)
        simt_config=selected_simt(args)
        atomic_config=selected_atomic(args)
        shuffle_config=selected_shuffle(args)
        if args.data_words % 32:
            raise ValueError('data_words must be divisible by 32')
        manifests = [p.resolve() for p in args.manifest]
        if args.validate_vector_add and not manifests:
            if source != DEFAULT_SOURCE.resolve():
                raise ValueError('Bundled validation requires the default vector_add.ll; provide --manifest for custom kernels')
            manifests = [ROOT/'tests/kernels/llvm_vector_add'/name for name in ('normal.json','overflow.json')]
        asm, program, snapshot = output/'program.s', output/'program.hex', output/'kernel.ll'
        # Read first, so a deliberate source==snapshot is safe. Never edit source IR.
        source_bytes = source.read_bytes()
        snapshot.write_bytes(source_bytes)
        report['ir_sha256'] = hashlib.sha256(source_bytes).hexdigest()
        if args.issue_quantum is not None:validate_issue_quantum(args.issue_quantum)
        bound = [bind_manifest(p, program, args.instruction_words, args.data_words,args.warps,args.issue_quantum,args.memory_mode,args.memory_backend,args.memory_seed,args.fp_mode,args.simt_mode,args.atomic_mode,args.atomic_encoding,args.shuffle_mode,args.memory_slots) for p in manifests]
        layouts=[validate_layout(m['regions'],args.data_words) for m in bound]
        if layouts and len(set(layouts))!=1:
            raise ValueError('All data sets must reserve the same scratch region for one compiled image')
        if (args.scratch_base is None)!=(args.scratch_words is None):
            raise ValueError('Specify both --scratch-base and --scratch-words')
        scratch=layouts[0] if layouts else (0,0)
        if args.scratch_base is not None:
            explicit=validate_scratch(args.scratch_base,args.scratch_words,args.data_words)
            if layouts and explicit!=scratch:
                raise ValueError('Explicit scratch differs from manifest reservation')
            scratch=explicit
        report['scratch']={'base_word':scratch[0],'word_count':scratch[1],'slot_words':32}
        if args.warps is not None:report.update(multiwarp_layout(args.warps,args.data_words,*scratch))
        if args.issue_quantum is not None:report['issue_quantum']=args.issue_quantum
        toolchain = args.toolchain_root
        if not toolchain:
            home = run('wsl-home',['wsl.exe','-d',args.wsl_distribution,'--exec','printenv','HOME']) if sys.platform=='win32' else str(Path.home())
            toolchain = home+'/warp32-toolchain/llvm-20.1.8'
        if not toolchain.startswith('/'):
            raise ValueError('toolchain-root must be an absolute Linux/WSL path')
        binary = PurePosixPath(toolchain)/'build/bin'
        lock = json.loads((ROOT/'compiler/toolchain.lock.json').read_text())
        report['toolchain_root'] = toolchain
        report['stage'] = 'llvm-version'
        version = run('llvm-version',llvm_command(str(binary/'llc'),'--version'))
        if lock['llvm_version'] not in version or not re.search(r'^\s+warp32\s+-',version,re.M):
            raise ValueError('Pinned LLVM version or Warp32 target registration is missing; build-warp32-llvm.ps1 first')
        report['stage'] = 'llc'
        ir_without_comments=re.sub(r';[^\n]*','',snapshot.read_text(encoding='utf-8'))
        structured=bool(re.search(r'\bcall\s+(?:i32|void)\s+@"?llvm\.warp32\.simt\.',ir_without_comments))
        structured_options=['-warp32-structured-regalloc=fast-v1'] if structured else []
        if args.compact_index:structured_options+=['-warp32-compact-index']
        report['compact_index']=args.compact_index
        if structured:report['structured_regalloc']='fast-v1'
        run('llc',llvm_command(str(binary/'llc'),'-mtriple=warp32-unknown-none',
            '-O'+args.optimization,'-filetype=asm','-verify-machineinstrs',
            *structured_options,
            '-warp32-data-words='+str(args.data_words),'-warp32-abi-report='+linux_path(output/'kernel-abi.json'),
            '-warp32-scratch-base='+str(scratch[0]),'-warp32-scratch-words='+str(scratch[1]),
            linux_path(snapshot),'-o',linux_path(asm)))
        signature=json.loads((output/'kernel-abi.json').read_text())
        if 'shuffle_mode' not in signature and (args.shuffle_mode==IDX or re.search(r'"warp32-shuffle"\s*=',ir_without_comments)):
            raise ValueError('LLVM backend has no shuffle mode signature support; use the complete shuffle compiler')
        if 'integer_reduction' not in signature and re.search(r'"warp32-int-reduction"\s*=',ir_without_comments):
            raise ValueError('LLVM backend has no full-warp integer reduction signature support')
        required_shuffle=shuffle_configuration(signature)
        shuffle_configuration({**signature,'shuffle_mode':args.shuffle_mode,'memory_mode':args.memory_mode,
                               'fp_mode':args.fp_mode,'simt_mode':args.simt_mode})
        if required_shuffle['shuffle_mode']!=args.shuffle_mode:raise ValueError('Kernel/compiler shuffle_mode differs')
        report.update(required_shuffle)
        if 'atomic_mode' not in signature and (args.atomic_mode==GLOBAL_ADD or b'"warp32-atomic"' in source_bytes):
            raise ValueError('LLVM backend has no atomic mode signature support; use the complete atomic compiler')
        if atomic_configuration(signature)['atomic_mode']!=args.atomic_mode:raise ValueError('Kernel/compiler atomic_mode differs')
        report.update(atomic_config)
        report['kernel_abi']=signature
        report.update(memory_mode=args.memory_mode,memory_defaults=memory_config)
        report.update(fp_config)
        report.update(simt_config)
        # Older toolchains ignore unknown string attributes. An opted-in
        # source must be handled by a target that reports this feature.
        if 'simt_mode' not in signature and (args.simt_mode==SIMT or b'"warp32-simt"' in source_bytes):
            raise ValueError('LLVM backend has no SIMT mode signature support; use the isolated SIMT compiler')
        if simt_configuration(signature)['simt_mode']!=args.simt_mode:raise ValueError('Kernel/compiler simt_mode differs')
        if validate_memory_mode(signature.get('memory_mode','legacy'))==ELASTIC and args.memory_mode!=ELASTIC:
            raise ValueError('Compiled kernel requires --memory-mode elastic-v1')
        if fp_configuration(signature)['fp_mode']==FP32 and args.fp_mode!=FP32:
            raise ValueError('Compiled kernel requires --fp-mode fp32-rne-v1')
        for manifest in bound:validate_launch(manifest,signature)
        report['stage'] = 'assemble'
        words = assemble(asm.read_text(encoding='utf-8'), args.instruction_words,
                         args.data_words, enforce_abi=True, source_name=str(asm),memory_mode=args.memory_mode,fp_mode=args.fp_mode,simt_mode=args.simt_mode,atomic_mode=args.atomic_mode,atomic_encoding=atomic_config.get('atomic_encoding'),shuffle_mode=args.shuffle_mode)
        with program.open('w',encoding='ascii',newline='\n') as stream:
            stream.write(hex_image(words,args.instruction_words))
        digest = sha256(program)
        def in_scratch(word):
            return scratch[0] <= (word & 0x7ffff) < scratch[0]+scratch[1]

        spill_addresses=[w&0x7ffff for w in words if w>>28 in (1,3) and in_scratch(w)]
        report['scratch'].update(slots_used=len(set((a-scratch[0])//32 for a in spill_addresses)),
            spill_stores=sum(w>>28==3 and in_scratch(w) for w in words),
            reload_loads=sum(w>>28==1 and in_scratch(w) for w in words))
        report.update(instruction_count=len(words), instruction_words=args.instruction_words,
                      data_words=args.data_words, optimization=args.optimization,
                      program_hex=str(program), program_sha256=digest)
        print(f'Compiled {source.name}: {len(words)} instructions, SHA256 {digest}')
        for index,(path,manifest) in enumerate(zip(manifests,bound),1):
            case_id=f'{index:02d}-'+re.sub(r'[^A-Za-z0-9_.-]','_',path.stem)
            case_dir=output/'cases'/case_id
            case_dir.mkdir(parents=True,exist_ok=True)
            binding=case_dir/'manifest.json'
            binding.write_text(json.dumps(manifest,indent=2)+'\n')
            case={'name':case_id,'manifest_source':str(path),'status':'FAIL',
                  'report':str(case_dir/'report.json')}
            report['cases'].append(case)
            report['stage']=case_id
            run(case_id,[sys.executable,ROOT/'tools/run_compiled_kernel.py',
                         '--manifest',binding,'--build-dir',case_dir,'--iverilog-bin',args.iverilog_bin])
            result=json.loads((case_dir/'report.json').read_text())
            if result.get('status')!='PASS':
                raise RuntimeError(f'{case_id}: runner did not report PASS')
            if sha256(program)!=digest or sha256(case_dir/'program.hex')!=digest:
                raise RuntimeError(f'{case_id}: executed ROM image differs from the compiled image')
            case.update(status='PASS',program_sha256=digest,cycles=result['cycles'],
                        output_words=result['output_words'],checked_words=result['checked_words'],
                        branch_events=result['branch_events'],
                        lane_memory=result['lane_memory'],
                        blocks=result['blocks'],launch=result['launch'],
                        dynamic_reads=result['dynamic_reads'],dynamic_writes=result['dynamic_writes'])
            case['matrix_events'] = result['matrix_events']
            for key in ('warps','issue_quantum','execution_core','physical_data_words','scratch_total_words','multiwarp','completion_order','memory_mode','memory_backend','memory_seed','memory_slots','fp_mode','floating_point','simt_mode','simt','atomic_mode','atomic_encoding','atomic','shuffle_mode','integer_reduction','shuffle'):
                if key in result:case[key]=result[key]
            print(f'PASS {case_id}: {result["output_words"]} output words, {result["cycles"]} cycles, identical ROM image')
        report.update(status='PASS',stage='complete',rtl_validated=bool(manifests))
        print(f'PASS: {"LLVM -> assembly -> hex -> RTL" if manifests else "LLVM -> assembly -> hex (RTL not requested)"}; {report_path}')
    except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        report['error']=str(error)
        print(f'FAIL: {error}',file=sys.stderr)
    report_path.write_text(json.dumps(report,indent=2)+'\n')
    return 0 if report['status']=='PASS' else 1


if __name__=='__main__':
    sys.exit(main())
