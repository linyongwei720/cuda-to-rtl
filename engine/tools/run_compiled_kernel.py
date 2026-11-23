#!/usr/bin/env python3
"""Validate a Warp32 manifest and execute its real image in the independent RTL runner."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import nullcontext

if __package__:
    from .warp32_asm import assemble,validate_matrix_word,validate_shared_word,validate_integer_word,validate_lane_memory_word
    from .memory_mode import memory_configuration,ELASTIC
    from .fp_mode import fp_configuration,FP32
    from .atomic_mode import atomic_configuration,atomic_image_configuration,selected_atomic,GLOBAL_ADD
    from .simt_mode import simt_configuration,SIMT
    from .simt_isa import decode_simt,validate_structure,decode_ballot,is_ballot_word
    from .kernel_layout import validate_layout,multiwarp_layout
    from .launch_abi import validate_launch,ABI_V1,ABI_V2,ABI_V3
else:
    from warp32_asm import assemble,validate_matrix_word,validate_shared_word,validate_integer_word,validate_lane_memory_word
    from memory_mode import memory_configuration,ELASTIC
    from fp_mode import fp_configuration,FP32
    from atomic_mode import atomic_configuration,atomic_image_configuration,selected_atomic,GLOBAL_ADD
    from simt_mode import simt_configuration,SIMT
    from simt_isa import decode_simt,validate_structure,decode_ballot,is_ballot_word
    from kernel_layout import validate_layout,multiwarp_layout
    from launch_abi import validate_launch,ABI_V1,ABI_V2,ABI_V3

ROOT = Path(__file__).resolve().parents[1]


def number(mapping, key, low, high):
    value = mapping.get(key)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{key} must be an integer in [{low},{high}]")
    return value


def read_hex(path, count):
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if len(lines) != count or any(not re.fullmatch(r"[0-9a-fA-F]{8}", line) for line in lines):
        raise ValueError(f"{path}: expected exactly {count} lines of 8 hex digits")
    return [int(line, 16) for line in lines]


def path_field(mapping, key, directory):
    value = mapping.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a nonempty file path")
    return (directory / value).resolve()


def prepare(manifest_path, build):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if not isinstance(manifest, dict) or manifest.get("abi") not in (ABI_V1,ABI_V2,ABI_V3):
        raise ValueError("Unsupported kernel ABI")
    memory_config=memory_configuration(manifest)
    fp_config=fp_configuration(manifest)
    simt_config=simt_configuration(manifest)
    atomic_config=atomic_image_configuration(manifest,require_explicit='program_hex' in manifest)
    if __package__:
        from .shuffle_mode import shuffle_configuration,IDX
        from .shuffle_isa import is_shuffle_word,decode_shuffle
    else:
        from shuffle_mode import shuffle_configuration,IDX
        from shuffle_isa import is_shuffle_word,decode_shuffle
    shuffle_config=shuffle_configuration(manifest)
    expected_fp_flags=manifest.get('expected_fp_flags')
    expected_fp_instructions=manifest.get('expected_fp_instructions')
    if expected_fp_flags is not None and (type(expected_fp_flags) is not int or not 0<=expected_fp_flags<=31):raise ValueError('expected_fp_flags must be 0..31')
    if expected_fp_instructions is not None and (type(expected_fp_instructions) is not int or expected_fp_instructions<0):raise ValueError('expected_fp_instructions must be nonnegative')
    if fp_config['fp_mode']!=FP32 and any(x is not None for x in (expected_fp_flags,expected_fp_instructions)):raise ValueError('FP assertions require fp32-rne-v1')
    number(manifest, "lanes", 32, 32)
    number(manifest, "word_bits", 32, 32)
    number(manifest, "entry_pc", 0, 0)
    instructions = number(manifest, "instruction_words", 1, 524288)
    # Test runner resource bounds; not the ISA maximum physical address space.
    memory = number(manifest, "data_words", 32, 1048576)
    if memory % 32:
        raise ValueError("data_words must be divisible by 32")
    timeout = number(manifest, "timeout_cycles", 1, 10000000)
    issue_quantum=manifest.get('issue_quantum',1)
    if type(issue_quantum) is not int or not 1<=issue_quantum<=256:raise ValueError('issue_quantum must be an integer in 1..256')
    matrix_macs=manifest.get('matrix_macs',32)
    if type(matrix_macs) is not int or matrix_macs not in (1,2,4,8,16,32,64,128):raise ValueError('matrix_macs must be a power of two in 1..128')
    cycles = manifest.get("expected_cycles", 0)
    if type(cycles) is not int or not 0 <= cycles <= timeout:
        raise ValueError("expected_cycles must be zero (unchecked) or within timeout_cycles")
    branch_expectations=manifest.get('expected_branch_events',{})
    if not isinstance(branch_expectations,dict):
        raise ValueError('expected_branch_events must be an object')
    for key,value in branch_expectations.items():
        if key not in ('total','taken','flushes','squashed_stores','squashed_halts') or \
                type(value) is not int or value<0:
            raise ValueError('Invalid expected_branch_events key or count')
    if ("program_hex" in manifest) == ("program_asm" in manifest):
        raise ValueError("Specify exactly one of program_hex and program_asm")
    directory = manifest_path.parent
    if "program_asm" in manifest:
        source = path_field(manifest, "program_asm", directory)
        code = assemble(source.read_text(encoding="utf-8-sig"), instructions, memory,
                        enforce_abi=True, source_name=str(source),memory_mode=memory_config['memory_mode'],fp_mode=fp_config['fp_mode'],simt_mode=simt_config['simt_mode'],atomic_mode=atomic_config['atomic_mode'],atomic_encoding=atomic_config.get('atomic_encoding'),shuffle_mode=shuffle_config['shuffle_mode'])
        program = code + [0xF0000000] * (instructions-len(code))
    else:
        source = path_field(manifest, "program_hex", directory)
        program = read_hex(source, instructions)
    for pc, word in enumerate(program):
        if is_shuffle_word(word):
            if shuffle_config['shuffle_mode']!=IDX:raise ValueError('SHFL.IDX requires explicit idx-v1 execution mode')
            decode_shuffle(word,enforce_abi=True);continue
        op, rd, imm = word >> 28, (word >> 25) & 7, word & 0x7FFFF
        if op==0:
            ext=(word>>16)&7
            if ext==0 and ((word>>12)&15) in (9,10):
                if atomic_config['atomic_mode']!=GLOBAL_ADD:raise ValueError('Atomic instruction requires global-add-v1 execution mode')
                if __package__:from .atomic_isa import decode_atomic
                else:from atomic_isa import decode_atomic
                decode_atomic(word,enforce_abi=True,encoding=atomic_config['atomic_encoding']);continue
            if ext==0 and ((word>>12)&15)==15:
                if simt_config['simt_mode']!=SIMT:raise ValueError('SIMT instruction requires simt-v1 execution mode')
                if is_ballot_word(word):decode_ballot(word,enforce_abi=True)
                else:decode_simt(word,instructions)
                continue
            if ext==0 and ((word>>12)&15)==14:
                if fp_config['fp_mode']!=FP32:raise ValueError('FP32 instruction requires fp32-rne-v1 execution mode')
                if __package__:from .warp32_asm import validate_float_word
                else:from warp32_asm import validate_float_word
                validate_float_word(word);continue
            if ext==0 and ((word>>12)&15)==13:
                if memory_config['memory_mode']!=ELASTIC:raise ValueError('gather/scatter requires elastic-v1 memory mode')
                subop=validate_lane_memory_word(word)
                if subop>=2 and manifest['abi']!=ABI_V3:raise ValueError('Shared gather/scatter requires kernel ABI3')
                continue
            if ext==0 and ((word>>12)&15)==12:
                validate_integer_word(word);continue
            if ext==0 and ((word>>12)&15)==11:
                if manifest['abi']!=ABI_V3:raise ValueError('Shared memory/barrier requires kernel ABI3')
                validate_shared_word(word);continue
            if ext==7:
                validate_matrix_word(word)
                continue
            if ext not in (1,2,3,4,5,6): raise ValueError(f'program pc={pc}: invalid opcode extension')
            if ext in (1,4,5) and rd==0: raise ValueError(f'program pc={pc}: ABI forbids writing V0')
            if ext==4 and word&15>(11 if manifest['abi']==ABI_V3 else 10):raise ValueError(f'program pc={pc}: invalid SREG selector')
            unused={1:0x01f8ffff,2:0x0e38ffff,3:0x0ff8ffff,4:0x01f8fff0,5:0x0038ffff,6:0x0e00ffff}[ext]
            if word&unused: raise ValueError(f'program pc={pc}: noncanonical unused fields')
            continue
        if op not in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15):
            raise ValueError(f"program pc={pc}: invalid opcode {op}")
        if op in (1, 2, 6, 7, 8, 9, 10, 11, 13, 14) and rd == 0:
            raise ValueError(f"program pc={pc}: ABI forbids writing V0")
        if op in (1, 3) and imm+32 > memory:
            raise ValueError(f"program pc={pc}: vector access out of RAM bounds")
        if op in (4, 5) and imm >= instructions:
            raise ValueError(f"program pc={pc}: branch target out of ROM bounds")
        if op==13 and ((word>>15)&15)>9:
            raise ValueError(f'program pc={pc}: invalid comparison predicate')
        unused = {1: 0x01F80000, 2: 0x0007FFFF, 3: 0x0E380000,
                  4: 0x0E000000, 5: 0x0E000000, 6: 0, 7: 0x0007FFFF,
                  8: 0x0007FFFF, 9: 0x0007FFFF, 10: 0x0007FFFF,
                  11: 0x00380000, 12: 0x0E000000, 13: 0x00007FFF,
                  14: 0x0000FFFF, 15: 0x0FFFFFFF}[op]
        if word & unused:
            raise ValueError(f"program pc={pc}: noncanonical unused fields")
    initial = [0xDEADBEEF] * memory
    expected, checks, outputs = initial.copy(), [1]*memory, [0]*memory
    regions = manifest.get("regions")
    if not isinstance(regions, list) or not regions:
        raise ValueError("regions must be a nonempty list")
    scratch=validate_layout(regions,memory)
    if simt_config['simt_mode']==SIMT:validate_structure(program,instructions)
    execution=multiwarp_layout(manifest.get('warps',1),memory,*scratch)
    launch=validate_launch(manifest)
    block_cycles=manifest.get('expected_block_cycles',[])
    if not isinstance(block_cycles,list) or (block_cycles and len(block_cycles)!=launch['grid_dim']) or any(
        type(c) is not int or not 1<=c<=timeout for c in block_cycles):raise ValueError('Invalid expected_block_cycles')
    output_count = 0
    unordered_outputs=[]
    for region in regions:
        name, kind = region.get("name"), region.get("kind")
        base = number(region, "base_word", 0, memory-1)
        count = number(region, "word_count", 1, memory)
        if kind in ("input", "constant"):
            values = read_hex(path_field(region, "init_hex", directory), count)
            initial[base:base+count] = values
            expected[base:base+count] = values
        elif kind == "output":
            if "init_hex" in region:
                if atomic_config["atomic_mode"]!=GLOBAL_ADD:raise ValueError("Initialized output requires global-add-v1")
                initial[base:base+count]=read_hex(path_field(region,"init_hex",directory),count)
            expected[base:base+count] = read_hex(path_field(region, "expected_hex", directory), count)
            order=region.get('expected_order','ordered')
            if order not in ('ordered','multiset'):raise ValueError('Output expected_order must be ordered or multiset')
            if order=='multiset':
                if atomic_config['atomic_mode']!=GLOBAL_ADD:raise ValueError('Unordered output requires global-add-v1')
                checks[base:base+count]=[0]*count
                unordered_outputs.append(dict(name=name,base_word=base,expected=expected[base:base+count]))
            outputs[base:base+count] = [1]*count
            output_count += count
        else:
            checks[base:base+count] = [0]*count
    if not output_count:
        raise ValueError("At least one output region is required")
    lane_expect=manifest.get('expected_lane_memory',{})
    if not isinstance(lane_expect,dict) or set(lane_expect)-{'reads','writes','user_reads','user_writes','read_ranges','write_ranges'}:
        raise ValueError('Invalid expected_lane_memory')
    for name,value in lane_expect.items():
        if name in ('reads','writes','user_reads','user_writes'):
            if type(value) is not int or value<0: raise ValueError('Invalid lane memory count')
        elif not isinstance(value,list) or not value or any(
            not isinstance(pair,list) or len(pair)!=2 or any(type(x) is not int for x in pair) or
            not 0<=pair[0]<pair[1]<=memory for pair in value):
            raise ValueError('Invalid lane memory ranges')
    # Existing ranges describe logical memory. Private spill copies are the
    # only extra physical ranges admitted by the multi-warp runner.
    lane_expect={name:list(value) if isinstance(value,list) else value for name,value in lane_expect.items()}
    if execution['physical_data_words']>memory:
        for name in ('read_ranges','write_ranges'):
            if name in lane_expect:
                lane_expect[name]=lane_expect[name]+[[memory,execution['physical_data_words']]]
    images = {"program": program, "initial": initial, "expected": expected,
              "check_mask": checks, "output_mask": outputs}
    for name, values in images.items():
        with (build / f"{name}.hex").open("w", encoding="ascii", newline="\n") as output:
            output.write("".join(f"{x:08x}\n" for x in values))
    (build/'arguments.hex').write_text(''.join(f'{v:08x}\n' for v in launch['arguments']))
    return {**execution,**memory_config,**fp_config,**simt_config,**atomic_config,**shuffle_config,"unordered_outputs":unordered_outputs,"expected_fp_flags":expected_fp_flags,"expected_fp_instructions":expected_fp_instructions,
            "shared_words":manifest.get('shared_words',0),"issue_quantum":issue_quantum,"instruction_words": instructions, "data_words": memory, "timeout": timeout,
            "expected_cycles": cycles, "program_source": str(source), "outputs": output_count,"matrix_macs":matrix_macs,
            "scratch_base":scratch[0],"scratch_words":scratch[1],
            "expected_branch_events":branch_expectations,"expected_lane_memory":lane_expect,'launch':launch,'expected_block_cycles':block_cycles}


def find_tool(name, directory):
    executable = name + (".exe" if sys.platform == "win32" else "")
    candidate = Path(directory) / executable if directory else None
    if candidate and candidate.is_file():
        return str(candidate.resolve())
    found = shutil.which(name)
    if not found:
        raise ValueError(f"Missing simulator tool: {name}; use --iverilog-bin")
    return found


def execute(command, log_path, cwd=ROOT):
    completed = subprocess.run(command, cwd=cwd, text=True, capture_output=True)
    text = completed.stdout + completed.stderr
    log_path.write_text(text, encoding="utf-8")
    if text:
        print(text, end="" if text.endswith("\n") else "\n")
    if completed.returncode:
        raise RuntimeError(f"{Path(command[0]).name} failed ({completed.returncode}); see {log_path}")
    return text


def simulate(configuration, build, compiler, runtime,*,use_multiwarp_core=False):
    warps=configuration.get('warps',1)
    multiwarp=warps>1 or use_multiwarp_core
    top='tb_multiwarp_kernel' if multiwarp else 'tb_compiled_kernel'
    if multiwarp:
        extra=configuration['physical_data_words']-configuration['data_words']
        for name in ('initial','expected','check_mask','output_mask'):
            original=read_hex(build/(name+'.hex'),configuration['data_words'])
            fill=0xdeadbeef if name in ('initial','expected') else 0
            (build/('physical_'+name+'.hex')).write_text(''.join(f'{v:08x}\n' for v in original+[fill]*extra))
    # Icarus uses narrow Win32 file APIs: even relative fopen names fail when
    # the resolved cwd exceeds MAX_PATH. Stage only simulator I/O in a short
    # directory, then retain all evidence in the requested artifact directory.
    staging = (tempfile.TemporaryDirectory(prefix='warp32-rtl-')
               if sys.platform == 'win32' and len(str(build)) > 180
               else nullcontext(str(build)))
    with staging as location:
        work = Path(location)
        if work != build:
            for name in ('program', 'initial', 'expected', 'check_mask', 'output_mask', 'arguments'):
                shutil.copyfile(build / f'{name}.hex', work / f'{name}.hex')
            if multiwarp:
                for name in ('initial','expected','check_mask','output_mask'):
                    shutil.copyfile(build/('physical_'+name+'.hex'),work/('physical_'+name+'.hex'))
        try:
            command=[compiler,'-g2012','-Wall','-s',top]
            for name,value in (('INSTRUCTION_WORDS',configuration['instruction_words']),('DATA_WORDS',configuration['data_words']),
                               ('SCRATCH_BASE',configuration['scratch_base']),('SCRATCH_WORDS',configuration['scratch_words']),
                               ('MATRIX_MACS',configuration.get('matrix_macs',32))):
                command.append(f'-P{top}.{name}={value}')
            if multiwarp:command.append(f'-P{top}.WARPS={warps}')
            if multiwarp:command.append(f'-P{top}.ISSUE_QUANTUM={configuration.get("issue_quantum",1)}')
            if configuration['launch']['block_dim']==64:
                command.extend((f'-P{top}.BLOCK_THREADS=64',f'-P{top}.SHARED_WORDS={configuration["shared_words"]}'))
            sources=['multiwarp_gpu.sv','multiwarp_matrix_unit.sv'] if multiwarp else ['tiny_gpu.sv','int8_matrix_unit.sv']
            command+=['-o','kernel.vvp',*[str(ROOT/'rtl'/s) for s in sources],str(ROOT/'rtl/banked_bram.sv'),
                      str(ROOT/'rtl/sync_instruction_rom.sv'),str(ROOT/'tb'/(top+'.sv'))]
            execute(command, build / 'compile.log', cwd=work)
            command = [runtime, 'kernel.vvp']
            for name in ('program', 'initial', 'expected', 'check_mask', 'output_mask'):
                image='physical_'+name if multiwarp and name!='program' else name
                command.append(f'+{name}={image}.hex')
            command += ['+result=physical-actual.hex' if multiwarp else '+result=actual.hex', '+arguments=arguments.hex',
                        f"+blocks={configuration['launch']['grid_dim']}", '+wave=kernel.vcd',
                        f"+timeout={configuration['timeout']}",
                        f"+expected_cycles={configuration['expected_cycles']}"]
            if configuration.get('runtime_mode'):
                command.append('+runtime_mode=1')
            log=execute(command, build / 'simulation.log', cwd=work)
            if multiwarp:
                values=read_hex(work/'physical-actual.hex',configuration['physical_data_words'])
                (work/'actual.hex').write_text(''.join(f'{v:08x}\n' for v in values[:configuration['data_words']]))
            return log
        finally:
            if work != build:
                for name in ('kernel.vvp', 'actual.hex', 'physical-actual.hex', 'kernel.vcd'):
                    if (work / name).is_file():
                        shutil.copyfile(work / name, build / name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    input_group=parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--manifest",type=Path)
    input_group.add_argument("--runtime-request",type=Path)
    parser.add_argument("--build-dir", required=True, type=Path)
    parser.add_argument("--iverilog-bin", default="C:/iverilog/bin" if sys.platform == "win32" else "")
    parser.add_argument('--shared-core',action='store_true',help='use the shared multiwarp core even with warps=1 for comparable profiling')
    args = parser.parse_args(argv)
    build = args.build_dir.resolve()
    build.mkdir(parents=True, exist_ok=True)
    report = {"status":"FAIL","manifest" if args.manifest else "runtime_request":str((args.manifest or args.runtime_request).resolve())}
    # Clear the previous success report before attempting another run.
    report_path = build / "report.json"
    report_path.write_text(json.dumps(report) + "\n")
    try:
        if args.runtime_request:
            if __package__:from .cuda_runtime_bridge import prepare_runtime
            else:from cuda_runtime_bridge import prepare_runtime
            configuration=prepare_runtime(args.runtime_request.resolve(),build,prepare)
        else:configuration = prepare(args.manifest.resolve(), build)
        configuration['execution_core']='multiwarp' if args.shared_core or configuration['warps']>1 or configuration['memory_mode']==ELASTIC else 'legacy'
        if configuration['execution_core']=='legacy' and configuration['issue_quantum']!=1:raise ValueError('issue_quantum>1 requires shared-core execution')
        report.update(configuration)
        if configuration['memory_mode']==ELASTIC:
            if __package__:from .elastic_runner import run as run_elastic
            else:from elastic_runner import run as run_elastic
            report.update(run_elastic(configuration,build,args.iverilog_bin))
            report['status']='PASS'
            report_path.write_text(json.dumps(report,indent=2)+'\n')
            print(f'PASS: independent elastic compiled kernel; report: {report_path}')
            return 0
        compiler = find_tool("iverilog", args.iverilog_bin)
        runtime = find_tool("vvp", args.iverilog_bin)
        log = simulate(configuration, build, compiler, runtime,use_multiwarp_core=args.shared_core)
        match = re.search(r"^RESULT PASS cycles=(\d+) outputs=(\d+) checked=(\d+) "
                          r"fetches=(\d+) reads=(\d+) writes=(\d+)$", log, re.MULTILINE)
        if not match:
            raise RuntimeError("Simulation exited without a PASS result")
        report.update(zip(("cycles", "output_words", "checked_words", "fetches", "reads", "writes"),
                          map(int, match.groups())))
        matrix=re.search(r'^MATRIX_COUNTS starts=(\d+) completed=(\d+) mac_cycles=(\d+) wait_cycles=(\d+)$',log,re.MULTILINE)
        if not matrix:raise RuntimeError('Missing matrix execution evidence')
        report['matrix_events']=dict(zip(('starts','completed','mac_cycles','wait_cycles'),map(int,matrix.groups())))
        events=re.search(r'^BRANCHES total=(\d+) taken=(\d+) flushes=(\d+) '
                         r'squashed_stores=(\d+) squashed_halts=(\d+)$',log,re.MULTILINE)
        if not events:
            raise RuntimeError('Missing RTL branch/flush evidence')
        report['branch_events']=dict(zip(('total','taken','flushes','squashed_stores','squashed_halts'),
                                        map(int,events.groups())))
        dynamic=re.search(r'^DYNAMIC_MEMORY reads=(\d+) writes=(\d+)$',log,re.MULTILINE)
        if not dynamic: raise RuntimeError('Missing dynamic memory evidence')
        report.update(dynamic_reads=int(dynamic[1]),dynamic_writes=int(dynamic[2]))
        lane_counts=re.search(r'^LANE_COUNTS reads=(\d+) writes=(\d+)$',log,re.MULTILINE)
        if not lane_counts: raise RuntimeError('Missing physical BRAM lane counts')
        lane_events=[dict(zip(('block','pc','write','lane','address'),map(int,m))) for m in
                     re.findall(r'^LANE_MEMORY block=(\d+) pc=(\d+) write=(\d+) lane=(\d+) address=(\d+)$',log,re.MULTILINE)]
        report['lane_memory']={'reads':int(lane_counts[1]),'writes':int(lane_counts[2]),'events':lane_events}
        user_events=[e for e in lane_events if not configuration['scratch_base']<=e['address']<configuration['scratch_base']+configuration['scratch_total_words']]
        report['lane_memory'].update(user_reads=sum(e['write']==0 for e in user_events),user_writes=sum(e['write']==1 for e in user_events))
        for kind in ('user_reads','user_writes'):
            value=configuration['expected_lane_memory'].get(kind)
            if value is not None and value!=report['lane_memory'][kind]:raise RuntimeError(f'Lane memory count mismatch {kind}')
        report['blocks']=[dict(zip(('index','cycles','lane_reads','lane_writes'),map(int,m))) for m in
            re.findall(r'^BLOCK index=(\d+) cycles=(\d+) lane_reads=(\d+) lane_writes=(\d+)$',log,re.MULTILINE)]
        report['frontend_blocks']=[dict(zip(('index','waits','refills','load_wb'),map(int,m))) for m in
            re.findall(r'^FRONTEND_BLOCK index=(\d+) waits=(\d+) refills=(\d+) load_wb=(\d+)$',log,re.MULTILINE)]
        if configuration['execution_core']=='multiwarp':
            evidence=re.search(r'^MULTIWARP slots=(\d+) completed=(\d+) load_overlap=(\d+) matrix_overlap=(\d+) fault=(\d+)$',log,re.MULTILINE)
            if not evidence or int(evidence[1])!=configuration['warps'] or int(evidence[2])!=configuration['launch']['grid_dim'] or int(evidence[5]):
                raise RuntimeError('Missing multi-warp completion/ownership evidence')
            report['multiwarp']=dict(zip(('slots','completed','load_overlap','matrix_overlap','fault'),map(int,evidence.groups())))
            report['completion_order']=[b['index'] for b in report['blocks']]
            report['blocks'].sort(key=lambda b:b['index'])
            report['frontend_blocks'].sort(key=lambda b:b['index'])
            report['issues']=[dict(zip(('cycle','warp','block','pc','ir','mask'),
                (int(m[0]),int(m[1]),int(m[2]),int(m[3]),int(m[4],16),int(m[5],16)))) for m in
                re.findall(r'^ISSUE cycle=(\d+) warp=(\d+) block=(\d+) pc=(\d+) ir=([0-9a-f]+) mask=([0-9a-f]+)$',log,re.MULTILINE)]
        if [b['index'] for b in report['frontend_blocks']]!=list(range(configuration['launch']['grid_dim'])):
            raise RuntimeError('Missing or out-of-order frontend timing evidence')
        if len(report['blocks'])!=configuration['launch']['grid_dim'] or [b['index'] for b in report['blocks']]!=list(range(configuration['launch']['grid_dim'])):
            raise RuntimeError('Missing or out-of-order sequential block evidence')
        if configuration['expected_block_cycles'] and [b['cycles'] for b in report['blocks']]!=configuration['expected_block_cycles']:
            raise RuntimeError('Block cycle mismatch')
        for kind,write in (('reads',0),('writes',1)):
            count=sum(e['write']==write for e in lane_events)
            if count!=report['lane_memory'][kind]: raise RuntimeError('Physical lane trace/count mismatch')
            expected=configuration['expected_lane_memory'].get(kind)
            if expected is not None and expected!=count:
                raise RuntimeError(f'Lane memory count mismatch {kind}: got {count} expected {expected}')
            ranges=configuration['expected_lane_memory'].get('write_ranges' if write else 'read_ranges')
            if ranges and any(e['write']==write and not any(lo<=e['address']<hi for lo,hi in ranges)
                              for e in lane_events):
                raise RuntimeError('Physical lane access outside allowed memory ranges')
        for key,value in configuration['expected_branch_events'].items():
            if report['branch_events'][key]!=value:
                raise RuntimeError(f'Branch event mismatch {key}: got {report["branch_events"][key]} expected {value}')
        read_hex(build / "actual.hex", configuration["data_words"])
        if configuration['execution_core']=='multiwarp':
            if configuration['launch']['block_dim']==64:
                if __package__:from .cooperative_trace import verify_cooperative
                else:from cooperative_trace import verify_cooperative
                report['ownership']=verify_cooperative(report,log,build/'kernel.vcd')
            else:
                if __package__:from .multiwarp_trace import verify_trace
                else:from multiwarp_trace import verify_trace
                report['ownership']=verify_trace(report,log)
        report["status"] = "PASS"
        print(f"PASS: independent compiled kernel; report: {report_path}")
    except (ValueError, OSError, RuntimeError) as error:
        report["error"] = str(error)
        print(f"FAIL: {error}", file=sys.stderr)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
