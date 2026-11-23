"""Native cooperative ABI3 acceptance; compiler/runtime integration is separate."""
import argparse,json,re,subprocess,sys,shutil,tempfile
from pathlib import Path
if __package__:
    from .warp32_asm import assemble,hex_image
    from .run_compiled_kernel import find_tool
    from .vcd_stream import falling_edges
else:
    from warp32_asm import assemble,hex_image
    from run_compiled_kernel import find_tool
    from vcd_stream import falling_edges
ROOT=Path(__file__).resolve().parents[1]


def copy_program():
    # V2=warp*32, V1=warp*128 bytes, V5=block*64+warp*32.
    p=['SREG V2,11']+['ADD V2,V2,V2']*5+['MOV V1,V2','ADD V1,V1,V1','ADD V1,V1,V1','SREG V4,8']
    p+=['ADD V4,V4,V4']*6+['ADD V5,V4,V2','LANEID V3','ADD V3,V3,V5','STORES V1,V3',
        'BARRIER','MOVI V6,128','XOR V1,V1,V6','LOADS V3,V1','BARRIER','XOR V1,V1,V6',
        'MOVI V7,1','ADD V3,V3,V7','STORES V1,V3','BARRIER','XOR V1,V1,V6','LOADS V3,V1','STORER V5,256,V3','HALT']
    return '\n'.join(p)


def tail_program(length):
    p=['SREG V2,11']+['ADD V2,V2,V2']*5+['MOV V5,V2','MOV V1,V2','ADD V1,V1,V1','ADD V1,V1,V1',
        'LANEID V4','ADD V4,V4,V2',f'MOVI V7,{length}','CMP.ULT V6,V4,V7','MOVI V3,0','SETMASK V6',
        'LOADG V3,V1','MASKALL','STORES V1,V3','BARRIER','MOVI V7,128','XOR V1,V1,V7',
        'LOADS V4,V1','ADD V3,V3,V4','SETMASK V6','STORER V5,256,V3','MASKALL','HALT']
    return '\n'.join(p)


def wave_audit(path,warps,top='tb_cooperative_kernel'):
    prefix=top+'.dut.'
    names=('busy','done','fault','issue_valid','issue_warp','opcode','is_barrier','barrier_release',
           'execution_fault','is_load','is_shared_load','debug_ir','debug_mask','debug_state','debug_live','debug_finished','debug_block','debug_pc',
           'debug_barrier_generation','load_pending','load_warp','load_rd','load_mask','load_shared','shared_read','shared_write')
    previous=None;arrivals=0;releases=0;returns=0;waiting_cycles=0;generations={};block_lifetimes={}
    for s in falling_edges(path,{'clk':top+'.clk',**{n:prefix+n for n in names}}):
        if not s['busy']:previous=None;continue
        if any(s[n] is None for n in names):raise ValueError('Unknown cooperative control signal')
        states=[(s['debug_state']>>(3*w))&7 for w in range(warps)]
        blocks=[(s['debug_block']>>(32*w))&0xffffffff for w in range(warps)]
        if s['issue_valid'] and (not 0<=s['issue_warp']<warps or states[s['issue_warp']]!=3):raise ValueError('Issued from a non-EXEC warp')
        for w in range(warps):
            if (s['debug_live']>>w)&1:
                if blocks[w]!=blocks[w^1]:raise ValueError('Unpaired block allocation')
                block_lifetimes.setdefault(blocks[w],set()).add(w)
            if states[w]==6:waiting_cycles+=1
        if s['load_pending']:
            if states[s['load_warp']]!=4:raise ValueError('Shared/global return has wrong state')
            returns+=s['load_shared']
        if s['issue_valid'] and s['is_barrier'] and not s['execution_fault']:
            w=s['issue_warp'];pair=w//2;generation=(s['debug_barrier_generation']>>(32*pair))&0xffffffff
            key=(blocks[w],generation)
            seen=generations.setdefault(key,set())
            if w%2 in seen:raise ValueError('Duplicate arrival in barrier generation')
            seen.add(w%2);arrivals+=1
            if s['barrier_release']:
                if seen!={0,1} or states[w^1]!=6:raise ValueError('Premature barrier release')
                releases+=1
        if previous:
            old,old_states,old_blocks=previous
            request=old['issue_valid'] and old['is_load'] and not old['execution_fault']
            if bool(s['load_pending'])!=bool(request):raise ValueError('LOAD writeback is not exactly one cycle after request')
            if request:
                owner=old['issue_warp'];instruction=(old['debug_ir']>>(32*owner))&0xffffffff;mask=(old['debug_mask']>>(32*owner))&0xffffffff
                if (s['load_warp'],s['load_rd'],s['load_mask'],s['load_shared'])!=(owner,(instruction>>25)&7,mask,old['is_shared_load']):
                    raise ValueError('Wave LOAD destination/mask/memory-space tag mismatch')
            for w in range(warps):
                if old_states[w]==6 and blocks[w]==old_blocks[w] and not old['execution_fault']:
                    release=old['barrier_release'] and old['issue_warp']//2==w//2
                    if not release and states[w]!=6:raise ValueError('Warp escaped a barrier without release')
            if old['barrier_release']:
                pair=old['issue_warp']//2
                before=(old['debug_barrier_generation']>>(32*pair))&0xffffffff
                after=(s['debug_barrier_generation']>>(32*pair))&0xffffffff
                if after!=(before+1)&0xffffffff:raise ValueError('Barrier generation did not increment exactly once')
        previous=(s,states,blocks)
    if any(len(slots)!=2 for slots in block_lifetimes.values()):raise ValueError('Block did not own exactly two physical slots')
    return {'arrivals':arrivals,'releases':releases,'shared_returns':returns,'waiting_slot_cycles':waiting_cycles,'blocks':len(block_lifetimes)}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build-dir',type=Path,default=ROOT/'build/cooperative')
    p.add_argument('--iverilog-bin',default='C:/iverilog/bin');a=p.parse_args(argv)
    out=a.build_dir.resolve();out.mkdir(parents=True,exist_ok=True);report={'status':'FAIL','scope':'native ISA/RTL only','cases':[]};path=out/'report.json';path.write_text(json.dumps(report))
    if sys.platform=='win32' and len(str(out))>150:
        # Narrow Win32 fopen in Icarus still applies even to relative paths.
        with tempfile.TemporaryDirectory(prefix='warp32-coop-') as temp:
            try:
                result=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--build-dir',temp,'--iverilog-bin',a.iverilog_bin],
                    capture_output=True,text=True,timeout=240)
                print(result.stdout,end='');print(result.stderr,end='',file=sys.stderr)
                return result.returncode
            finally:shutil.copytree(temp,out,dirs_exist_ok=True)
    try:
        compiler=find_tool('iverilog',a.iverilog_bin);runtime=find_tool('vvp',a.iverilog_bin)
        binaries={}
        def command(args,log):
            r=subprocess.run(list(map(str,args)),cwd=ROOT,capture_output=True,text=True,timeout=120)
            log.write_text(r.stdout+r.stderr,encoding='utf-8')
            if r.returncode:raise ValueError(str(log)+': '+r.stdout[-2000:]+r.stderr[-1000:])
            return r.stdout
        def run(name,source,warps=4,quantum=1,blocks=1,expected=None,initial=None,fault=False,launches=1,reset_wait=False,audit=True):
            folder=out/name;folder.mkdir(exist_ok=True);key=(warps,quantum)
            if key not in binaries:
                binary=out/f'w{warps}-q{quantum}.vvp'
                command([compiler,'-g2012','-s','tb_cooperative_kernel',f'-Ptb_cooperative_kernel.WARPS={warps}',
                    f'-Ptb_cooperative_kernel.ISSUE_QUANTUM={quantum}','-o',binary,*[ROOT/'rtl'/s for s in ('multiwarp_gpu.sv','multiwarp_matrix_unit.sv','banked_bram.sv')],ROOT/'tb/tb_cooperative_kernel.sv'],out/f'w{warps}-q{quantum}-compile.log')
                binaries[key]=binary
            (folder/'program.s').write_text(source,encoding='utf-8');words=assemble(source,128,1024,enforce_abi=True)
            (folder/'program.hex').write_text(hex_image(words,128),encoding='ascii')
            initial=initial or [0xdeadbeef]*1024;expected=expected or initial.copy()
            for filename,data in [('input.hex',initial),('expected.hex',expected)]:
                (folder/filename).write_text(''.join(f'{v&0xffffffff:08x}\n' for v in data),encoding='ascii')
            wave=folder/'wave.vcd'
            log=command([runtime,binaries[key],f'+PROGRAM={folder}/program.hex',f'+INPUT={folder}/input.hex',f'+EXPECTED={folder}/expected.hex',
                f'+ACTUAL={folder}/actual.hex',f'+WAVE={wave}',f'+BLOCKS={blocks}',f'+FAULT={int(fault)}',f'+LAUNCHES={launches}',f'+RESET_WAIT={int(reset_wait)}'],folder/'simulation.log')
            if 'PASS: cooperative' not in log:raise ValueError('Missing completion marker')
            summary={'name':name,'warps':warps,'issue_quantum':quantum,'grid_dim':blocks,'fault_expected':fault,'status':'PASS'}
            if audit:summary['wave_audit']=wave_audit(wave,warps)
            if not fault:
                actual=[int(v,16) for v in (folder/'actual.hex').read_text().splitlines()]
                if actual!=[v&0xffffffff for v in expected]:raise ValueError('Independent raw RAM mismatch')
            report['cases'].append(summary);print('PASS:',name,flush=True)
            path.write_text(json.dumps(report,indent=2)+'\n')
        for warps in (2,4,8):
            for quantum in (1,128):
                blocks=7;gold=[0xdeadbeef]*1024;gold[256:256+blocks*64]=list(range(1,blocks*64+1))
                run(f'copy-w{warps}-q{quantum}',copy_program(),warps,quantum,blocks,gold)
        for length in (0,1,31,32,37,63,64):
            initial=[0xdeadbeef]*1024
            for i in range(length):initial[i]=(i*0x10000007+1)&0xffffffff
            gold=initial.copy()
            for i in range(length):gold[256+i]=(initial[i]+(initial[i^32] if (i^32)<length else 0))&0xffffffff
            run(f'tail-{length}',tail_program(length),expected=gold,initial=initial)
        # An unaligned vector base rotates banks; disabled out-of-range lanes do not request RAM.
        gold=[0xdeadbeef]*1024;gold[256:288]=list(range(32))
        run('unaligned-shared','LANEID V1\nMOVI V2,4\nSTORES V2,V1\nBARRIER\nLOADS V3,V2\nSTORE 256,V3\nHALT',expected=gold)
        run('masked-invalid-shared','SETMASK V0\nMOVI V1,3\nLOADS V2,V1\nSTORES V1,V2\nMASKALL\nBARRIER\nHALT')
        bad_cases={
            'masked-barrier':'SETMASK V0\nBARRIER\nHALT',
            'unaligned-load':'MOVI V1,1\nLOADS V2,V1\nHALT',
            'unaligned-store':'MOVI V1,1\nSTORES V1,V0\nHALT',
            'out-of-range-load':'MOVI V1,256\nLOADS V2,V1\nHALT',
            'out-of-range-store':'MOVI V1,256\nSTORES V1,V0\nHALT',
            'partial-out-of-range':'MOVI V1,132\nLOADS V2,V1\nHALT',
            'halt-before-barrier':'SREG V1,11\nBEQ V1,V0,exit\nBARRIER\nexit: HALT',
            'halt-after-barrier':'SREG V1,11\nBEQ V1,V0,waiter\nMOVI V2,1\nMOVI V2,2\nHALT\nwaiter: BARRIER\nHALT'}
        for name,source in bad_cases.items():run(name,source,fault=True,audit=False)
        gold=[0xdeadbeef]*1024;gold[256:320]=list(range(1,65))
        run('repeat-launch',copy_program(),expected=gold,launches=2,audit=False)
        run('reset-during-barrier',copy_program(),expected=gold,reset_wait=True,audit=False)
        report['status']='PASS';print(f'PASS: {len(report["cases"])} cooperative RTL cases')
    except (ValueError,OSError,subprocess.SubprocessError) as error:
        report['error']=str(error);print('FAIL:',error,file=sys.stderr)
    path.write_text(json.dumps(report,indent=2)+'\n');return 0 if report['status']=='PASS' else 1


if __name__=='__main__':raise SystemExit(main())
