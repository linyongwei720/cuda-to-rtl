"""Real RTL execution and variable-latency ownership audit for elastic-v1."""
import hashlib,json,re,shutil,subprocess,sys,tempfile
from contextlib import nullcontext
from pathlib import Path
if __package__:
    from .elastic_wave import audit
    from .run_compiled_kernel import find_tool,read_hex
else:
    from elastic_wave import audit
    from run_compiled_kernel import find_tool,read_hex
ROOT=Path(__file__).resolve().parents[1]
if __package__:from .simt_mode import SIMT
else:from simt_mode import SIMT

def run(configuration,build,iverilog_bin):
    c=configuration;warps=c['warps'];logical=c['data_words'];physical=c['physical_data_words']
    compiler=find_tool('iverilog',iverilog_bin);runtime=find_tool('vvp',iverilog_bin)
    words=lambda values:''.join(f'{v:08x}\n' for v in values)
    for source,target,fill in (('initial','input',0xdeadbeef),('expected','physical-expected',0xdeadbeef),('check_mask','physical-check-mask',0)):
        data=read_hex(build/(source+'.hex'),logical)+[fill]*(physical-logical)
        (build/(target+'.hex')).write_text(words(data))
    packed=sum(value<<(i*32) for i,value in enumerate(c['launch']['arguments']))
    (build/'args.hex').write_text(f'{packed:064x}\n')
    sources=[ROOT/'rtl'/s for s in ('multiwarp_gpu.sv','multiwarp_matrix_unit.sv','warp32_vector_lsu.sv','warp32_vector_lsu_multi.sv','warp32_elastic_bram.sv')]
    sources+=[ROOT/'tb'/s for s in ('warp32_delayed_banks.sv','tb_elastic_compiled.sv')]
    includes=[];dependencies=[]
    if c['fp_mode']=='fp32-rne-v1':
        if __package__:from .fp32_rtl import sources as fp_sources
        else:from fp32_rtl import sources as fp_sources
        files,includes,dependencies=fp_sources();sources+=files
    parameters=dict(WARPS=warps,BLOCK_THREADS=c['launch']['block_dim'],DATA_WORDS=logical,
        SCRATCH_BASE=c['scratch_base'],SCRATCH_WORDS=c['scratch_words'],INSTRUCTION_WORDS=c['instruction_words'],
        SHARED_WORDS=max(32,c['shared_words']),MATRIX_MACS=c['matrix_macs'],ISSUE_QUANTUM=c['issue_quantum'],
        DELAYED_MEMORY=int(c['memory_backend']=='random'),SEED=c['memory_seed'],FP32_ENABLE=int(c['fp_mode']=='fp32-rne-v1'))
    if c.get('simt_mode')==SIMT:parameters['SIMT_ENABLE']=1
    parameters['ATOMIC_ENABLE']=int(c.get('atomic_mode')=='global-add-v1')
    parameters['ATOMIC_ENCODING']=int(c.get('atomic_encoding')=='page9-prototype-v1')
    if c.get('shuffle_mode')=='idx-v1':parameters['SHUFFLE_ENABLE']=1
    parameters['MEMORY_SLOTS']=c.get('memory_slots',1)
    staging=tempfile.TemporaryDirectory(prefix='warp32-elastic-') if sys.platform=='win32' and len(str(build))>180 else nullcontext(str(build))
    with staging as location:
        work=Path(location)
        if work!=build:
            for name in ('program','input','physical-expected','physical-check-mask','args'):shutil.copyfile(build/(name+'.hex'),work/(name+'.hex'))
        try:
            command=[compiler,'-g2012','-s','tb_elastic_compiled',*[x for path in includes for x in ('-I',str(path))],*[f'-Ptb_elastic_compiled.{k}={v}' for k,v in parameters.items()],
                '-o','kernel.vvp',*map(str,sources)]
            result=subprocess.run(command,cwd=work,capture_output=True,text=True,timeout=60)
            (build/'compile.log').write_text(result.stdout+result.stderr)
            if result.returncode:raise RuntimeError('Elastic RTL compilation failed: '+result.stdout+result.stderr)
            command=[runtime,'kernel.vvp',f'+grid={c["launch"]["grid_dim"]}',f'+timeout={c["timeout"]}',f'+expected_cycles={c["expected_cycles"]}']
            result=subprocess.run(command,cwd=work,capture_output=True,text=True,timeout=180)
            log=result.stdout+result.stderr;(build/'simulation.log').write_text(log)
            match=re.search(r'^ELASTIC_RESULT PASS cycles=(\d+) checked=(\d+)$',log,re.M)
            if result.returncode or not match:raise RuntimeError('Elastic RTL simulation failed: '+log[-2300:])
            actual=read_hex(work/'physical-actual.hex',physical)
            if __package__:from .atomic_outputs import verify_unordered
            else:from atomic_outputs import verify_unordered
            verify_unordered(actual,c.get('unordered_outputs',[]))
            memory_audit=audit
            if c.get('memory_slots',1)>1:
                if __package__:from .elastic_multi_wave import audit as memory_audit
                else:from elastic_multi_wave import audit as memory_audit
            proof=memory_audit(work,warps,configuration=c,top='tb_elastic_compiled',actual_name='physical-actual.hex')
            if proof['cycles']!=[int(match[1])]:raise RuntimeError('Elastic VCD/log cycle counts disagree')
            simt={}
            if c.get('simt_mode')==SIMT or c.get('shuffle_mode')=='idx-v1' or c.get('memory_slots',1)>1:
                if c.get('memory_slots',1)>1:
                    if __package__:from .simt_multi_wave import audit as simt_audit
                    else:from simt_multi_wave import audit as simt_audit
                else:
                    if __package__:from .simt_wave import audit as simt_audit
                    else:from simt_wave import audit as simt_audit
                simt=simt_audit(work,warps,configuration=c)
                (build/'simt-wave.json').write_text(json.dumps(simt,indent=2)+'\n')
            fp={}
            if c['fp_mode']=='fp32-rne-v1':
                if __package__:from .fp32_wave import audit as fp_audit
                else:from fp32_wave import audit as fp_audit
                fp=fp_audit(work,warps)
                for key,value in (('kernel_flags',c['expected_fp_flags']),('accepted',c['expected_fp_instructions'])):
                    if value is not None and fp[key]!=value:raise ValueError('FP execution contract mismatch '+key)
                (build/'fp32-wave.json').write_text(json.dumps(fp,indent=2)+'\n')
            events=[e for e in proof['events'] if not e['shared']];shared=[e for e in proof['events'] if e['shared']]
            lane=dict(reads=sum(not e['write'] for e in events),writes=sum(e['write'] for e in events),events=events)
            user=[e for e in events if not c['scratch_words'] or e['address']<c['scratch_base']]
            lane.update(user_reads=sum(not e['write'] for e in user),user_writes=sum(e['write'] for e in user))
            for key in ('reads','writes','user_reads','user_writes'):
                expected=c['expected_lane_memory'].get(key)
                if expected is not None and expected!=lane[key]:raise ValueError('Elastic lane count mismatch '+key)
            for key,writing in (('read_ranges',0),('write_ranges',1)):
                ranges=c['expected_lane_memory'].get(key)
                if ranges and any(e['write']==writing and not any(lo<=e['address']<hi for lo,hi in ranges) for e in events):
                    raise ValueError('Elastic physical access escaped allowed memory ranges')
            for key,value in c['expected_branch_events'].items():
                if proof['branch_events'][key]!=value:raise ValueError('Elastic branch event mismatch '+key)
            blocks=proof['blocks'];order=[b['index'] for b in blocks]
            if sorted(order)!=list(range(c['launch']['grid_dim'])):raise ValueError('Elastic block completion/slot reuse mismatch')
            blocks=sorted(blocks,key=lambda b:b['index'])
            if c['expected_block_cycles'] and [b['cycles'] for b in blocks]!=c['expected_block_cycles']:
                raise ValueError('Elastic block cycle contract mismatch')
            (work/'actual.hex').write_text(words(actual[:logical]))
            (build/'elastic-wave.json').write_text(json.dumps(proof,indent=2)+'\n')
            return dict(cycles=int(match[1]),checked_words=int(match[2]),output_words=c['outputs'],
                fetches=proof['fetches'],
                reads=proof['reads'],writes=proof['writes'],dynamic_reads=proof['dynamic_reads'],dynamic_writes=proof['dynamic_writes'],
                branch_events=proof['branch_events'],matrix_events=proof['matrix_events'],lane_memory=lane,shared_lane_events=shared,
                blocks=blocks,completion_order=order,issues=proof['issues'],ownership=dict(status='PASS',mode='elastic-v1',
                    vectors=proof['vectors'],responses=proof['responses'],bank_requests=proof['bank_requests'],bank_responses=proof['bank_responses']),
                multiwarp=dict(slots=warps,completed=len(blocks),memory_overlap=proof['overlap'],fault=0),
                floating_point=fp,simt=simt,shuffle=dict(mode=c.get('shuffle_mode','none'),instructions=simt.get('shuffles',0),integer_reduction=c.get('integer_reduction','none')),atomic=dict(mode=c.get('atomic_mode','none'),vectors=proof.get('atomics',0),fences=proof.get('fences',0)),source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources+dependencies},
                wave='elastic-kernel.vcd',device_mapping=False)
        finally:
            if work!=build:
                for name in ('kernel.vvp','physical-actual.hex','actual.hex','elastic-kernel.vcd'):
                    if (work/name).is_file():shutil.copyfile(work/name,build/name)
