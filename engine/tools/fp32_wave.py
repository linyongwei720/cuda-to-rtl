"""Independent FP packet, numerical, owner/mask/flags/PC and lifetime VCD audit."""
from pathlib import Path
if __package__:
    from .vcd_stream import falling_edges
    from .fp32_reference import evaluate,reference_info
else:
    from vcd_stream import falling_edges
    from fp32_reference import evaluate,reference_info

def audit(folder,warps,*,top='tb_elastic_compiled',wave_name='elastic-kernel.vcd'):
    folder=Path(folder)
    names=('clk','rst_n','busy','done','launch_accept','launch_epoch','memory_flush','memory_draining','soft_abort','execution_fault',
        'issue_valid','issue_warp','ir','debug_pc','debug_block','debug_state','debug_mask','debug_fp_flags','kernel_fp_flags',
        'is_fp','fp_req_ready','fp_rsp_valid','fp_rsp_fault','fp_rsp_tag','fp_rsp_mask','fp_rsp_data','fp_rsp_flags','fp_a','fp_b','fp_c',
        'fp_complete','fp_quiescent','load_writeback','memory_owned','matrix_busy')
    signals={n:top+'.dut.'+n for n in names};pending={};previous=None;cycle=0;epoch=None;launches=0;sequence=0
    flags=[0]*warps;kernel=0;packets=[];slots={};last_accept=-9;run=0
    counts=dict(accepted=0,returned=0,canceled=0,max_pending=0,consecutive_accepts=0,zero_masks=0,
        memory_overlap=0,matrix_overlap=0,simultaneous_load_writeback=0,slot_reuses=0)
    def check(value,message):
        if not value:raise ValueError(str(folder)+': '+message)
    def part(value,i):return value>>(32*i)&0xffffffff
    for current in falling_edges(folder/wave_name,signals):
        if previous and previous['rst_n']:
            s=previous
            if s['fp_complete']:
                check(s['busy'] and s['fp_rsp_valid'] and not s['execution_fault'] and not s['soft_abort'] and not s['memory_draining'],
                    'FP writeback occurred without a successful response')
            if s['launch_accept']:
                check(not pending and s['fp_quiescent'],'FP packet crossed launch boundary')
                launches+=1;cycle=0;sequence=0;epoch=current['launch_epoch'];flags=[0]*warps;kernel=0
                slots={w:part(current['debug_block'],w) for w in range(warps)}
            if s['busy']:
                cycle+=1
                check(s['kernel_fp_flags']==kernel,'Kernel exception status differs from replay')
                check(all((s['debug_fp_flags']>>(5*w)&31)==flags[w] for w in range(warps)),'Warp exception status differs from replay')
                if pending:
                    counts['memory_overlap']+=int(s['memory_owned']);counts['matrix_overlap']+=int(s['matrix_busy'])
            if s['memory_flush']:
                counts['canceled']+=len(pending);pending={}
                check(not s['fp_complete'] and current['fp_quiescent'],'FP flush did not cancel all pipeline work')
            elif s['fp_rsp_valid'] and s['busy']:
                tag=s['fp_rsp_tag'];check(tag in pending,'FP return has no accepted instruction');packet=pending.pop(tag)
                owner=packet['owner'];rd=packet['rd']
                check(not s['fp_rsp_fault'] and s['fp_complete'],'Valid FP result did not complete')
                check(tag&7==rd and tag>>3&7==owner and s['fp_rsp_mask']==packet['mask'],'FP return changed destination/mask')
                check(cycle-packet['cycle']==4,'FP pipeline response latency changed')
                check(s['debug_state']>>(owner*3)&7==4,'FP response owner was not waiting')
                check(part(current['debug_pc'],owner)==packet['pc']+1,'FP writeback did not advance owner once')
                check(part(s['debug_mask'],owner)==packet['mask'],'Pending FP owner changed active mask')
                for lane in range(32):
                    status=s['fp_rsp_flags']>>(lane*5)&31
                    if packet['mask']>>lane&1:flags[owner]|=status;kernel|=status
                    else:check(part(s['fp_rsp_data'],lane)==status==0,'Inactive FP lane returned data/status')
                packet.update(result=s['fp_rsp_data'],flags=s['fp_rsp_flags']);packets.append(packet);counts['returned']+=1
                counts['simultaneous_load_writeback']+=int(s['load_writeback'])
            if s['issue_valid'] and not s['execution_fault']:
                owner=s['issue_warp']
                check(not any(p['owner']==owner for p in pending.values()),'Pending FP warp issued a dependent instruction')
                if s['is_fp']:
                    check(s['fp_req_ready'],'FP issue was not accepted');word=s['ir'];operation=word>>8&3;rd=word>>25&7
                    check(operation<=2 and word&(0xf007fc1f if operation==2 else 0xf007fcff)==0xe000,'Malformed FP issue')
                    tag=(epoch<<32)|(sequence<<6)|(owner<<3)|rd;sequence+=1
                    check(tag not in pending,'Duplicate live FP transaction tag')
                    pending[tag]=dict(owner=owner,rd=rd,operation=operation,mask=part(s['debug_mask'],owner),cycle=cycle,
                        pc=part(s['debug_pc'],owner),a=s['fp_a'],b=s['fp_b'],c=s['fp_c'])
                    check(current['debug_state']>>(owner*3)&7==4,'FP issue did not enter wait state')
                    counts['accepted']+=1;counts['zero_masks']+=int(pending[tag]['mask']==0);counts['max_pending']=max(counts['max_pending'],len(pending))
                    run=run+1 if cycle==last_accept+1 else 1;last_accept=cycle;counts['consecutive_accepts']=max(counts['consecutive_accepts'],run)
            if s['busy']:
                for owner in range(warps):
                    block=part(current['debug_block'],owner)
                    if block!=slots[owner]:
                        check(not any(p['owner']==owner for p in pending.values()),'FP packet survived slot reuse')
                        slots[owner]=block;flags[owner]=0;counts['slot_reuses']+=1
            if current['done']:
                check(not current['busy'] and not pending and current['fp_quiescent'],'Done preceded FP drain')
                check(current['kernel_fp_flags']==kernel,'Final FP status differs from replay')
        previous=current
    check(not pending and launches>0,'Truncated FP lifetime trace')
    rows=[]
    for packet in packets:
        for lane in range(32):
            if packet['mask']>>lane&1:rows.append((packet['operation'],part(packet['a'],lane),part(packet['b'],lane),part(packet['c'],lane)))
    expected=iter(evaluate(rows))
    for packet in packets:
        for lane in range(32):
            if packet['mask']>>lane&1:
                bits,status=next(expected)
                check(part(packet['result'],lane)==bits and packet['flags']>>(5*lane)&31==status,'FP result/status differs from independent SoftFloat')
    info=reference_info()
    return dict(status='PASS',**counts,numerical_lanes=len(rows),kernel_flags=kernel,reference_binary_sha256=info['binary_sha256'])
