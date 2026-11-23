"""Multi-context tag ledger, bank ownership, memory and drain audit."""
from pathlib import Path
import json,sys
if __package__:from .vcd_stream import falling_edges
else:from vcd_stream import falling_edges

def audit(folder,warps,*,configuration=None,top='tb_elastic_kernel',wave_name='elastic-kernel.vcd',actual_name='actual.hex'):
    core=('clk','rst_n','busy','done','fault','soft_abort','memory_draining','memory_owned','memory_owner',
        'issue_valid','issue_warp','ir','redirect','base','execution_fault','debug_pc','debug_prefetch_valid',
        'vreq_valid','vreq_ready','vreq_write','vreq_space','vreq_tag','vreq_mask','vreq_addr','vreq_data',
        'vrsp_valid','vrsp_ready','vrsp_fault','vrsp_tag','vrsp_data','memory_flush','memory_quiescent',
        'load_writeback','writeback_owner','writeback_rd','writeback_mask','memory_complete',
        'launch_accept','launch_epoch','debug_block','debug_state','debug_mask','debug_live','debug_finished',
        'completed_blocks','fetch_en','is_branch','is_matrix','matrix_op','matrix_busy','matrix_done','matrix_owner','matrix_done_warp',
        'is_load','is_store','is_dynamic','halt','debug_prefetch_pc','fetch_pending','pending_warp','pending_pc','instruction')
    bank=('bank_req_valid','bank_req_ready','bank_req_write','bank_req_space','bank_req_row','bank_req_wdata',
        'bank_rsp_valid','bank_rsp_ready','bank_rsp_fault','bank_rsp_data')
    signals={name:top+'.dut.'+name for name in core}
    signals.update({name:top+'.lsu.'+name for name in bank})
    signals['debug_bank_tags']=top+'.lsu.multi_context.debug_bank_tags'
    signals['debug_bank_lanes']=top+'.lsu.multi_context.debug_bank_lanes'
    if configuration and configuration.get('atomic_mode')=='global-add-v1':signals['vreq_atomic']=top+'.dut.vreq_atomic'
    initial=[int(x,16) for x in (folder/'input.hex').read_text().splitlines()]
    program=[int(x,16) for x in (folder/'program.hex').read_text().splitlines()]
    memory={False:dict(enumerate(initial)),True:{}};transactions={};seen_tags=set();pending=None;beats={};previous=None
    configuration=configuration or {};scratch_base=configuration.get('scratch_base',0);scratch_words=configuration.get('scratch_words',0)
    if __package__:from .atomic_isa import encode_fence
    else:from atomic_isa import encode_fence
    fence_word=encode_fence(configuration.get('atomic_encoding','canonical-a-v1')) if configuration.get('atomic_mode')=='global-add-v1' else None
    shared_words=configuration.get('shared_words',128);block_dim=configuration.get('launch',{}).get('block_dim',32)
    issues=[];events=[];blocks=[];slot_start={};slot_reads={};slot_writes={};last_memory={};launch=-1;cycle=0;finished_cycles=[]
    matrix=None;matrix_intervals=[];matrix_stats=dict(starts=0,completed=0,mac_cycles=0,wait_cycles=0)
    branch_stats=dict(total=0,taken=0,flushes=0,squashed_stores=0,squashed_halts=0)
    vector_stats=dict(reads=0,writes=0,dynamic_reads=0,dynamic_writes=0)
    counts=dict(vectors=0,responses=0,bank_requests=0,bank_responses=0,loads=0,stores=0,branches=0,canceled=0,overlap=0,fetches=0,atomics=0,fences=0)
    counts.update(peak_vectors=0,peak_bank_contexts=0)
    def check(value,message):
        if not value:raise ValueError(str(folder)+': '+message)
    def part(value,index):return (value>>(index*32))&0xffffffff
    def store_word(word):
        return word>>28 in (3,12) or (word>>28==0 and ((word>>16&7)==6 or (word>>16&7)==0 and
            ((word>>12&15)==11 and (word>>8&15)==1 or (word>>12&15)==13 and bool(word&0x100))))
    for current in falling_edges(folder/wave_name,signals):
        if previous and previous['rst_n']:
            s=previous
            if s['launch_accept']:
                launch+=1;cycle=0;slot_start={w:0 for w in range(warps)};slot_reads={w:0 for w in range(warps)};slot_writes={w:0 for w in range(warps)}
                check(not transactions and not beats,'New launch crossed old memory')
            if s['busy']:
                cycle+=1
                if s['fetch_en']:counts['fetches']+=1
                if s['matrix_busy']:
                    check(matrix is not None,'Unowned matrix engine activity');matrix_stats['mac_cycles']+=1;matrix['ticks']+=1
                matrix_stats['wait_cycles']+=sum((s['debug_state']>>(w*3)&7)==5 for w in range(warps))
                if s['matrix_done']:
                    check(matrix is not None and s['matrix_done_warp']==matrix['owner'],'Wrong matrix response owner')
                    check(matrix['ticks']==4096//configuration.get('matrix_macs',32),'Wrong matrix compute latency')
                    matrix_intervals.append(dict(launch=launch,warp=matrix['owner'],start=matrix['start'],end=cycle,mac_cycles=matrix['ticks']))
                    matrix_stats['completed']+=1;matrix=None
            if s['issue_valid']:
                w=s['issue_warp'];block=part(s['debug_block'],w);pc=part(s['debug_pc'],w)
                if launch==0:
                    check(pc<len(program) and s['ir']==program[pc],'Wrong instruction/PC owner')
                issues.append(dict(launch=launch,cycle=cycle,warp=w,block=block,pc=pc,ir=s['ir'],mask=part(s['debug_mask'],w)))
                if (s['is_load'] or s['is_store']) and not s['execution_fault']:
                    last_memory[w]=dict(launch=launch,cycle=cycle,warp=w,block=block,pc=pc,ir=s['ir'],mask=part(s['debug_mask'],w),dynamic=s['is_dynamic'])
                if s['is_matrix'] and s['matrix_op']==4 and not s['execution_fault']:
                    check(matrix is None,'Concurrent matrix owners');matrix={'owner':w,'ticks':0,'start':cycle};matrix_stats['starts']+=1
                if s['ir']==fence_word and not s['execution_fault']:
                    check(s['memory_quiescent'] and not s['memory_owned'] and not transactions and not beats,'Fence retired before memory drain');counts['fences']+=1
                if s['is_branch']:branch_stats['total']+=1
                if s['halt'] and current['completed_blocks']==s['completed_blocks']+1:
                    slots=[w] if block_dim==32 else [w//2*2,w//2*2+1]
                    blocks.append(dict(launch=launch,index=block,cycles=cycle-slot_start[slots[0]],
                        lane_reads=sum(slot_reads[x] for x in slots),lane_writes=sum(slot_writes[x] for x in slots)))
                    for x in slots:slot_start[x]=cycle;slot_reads[x]=0;slot_writes[x]=0
                if s['memory_owned']:
                    check(all(q['owner']!=s['issue_warp'] for q in transactions.values()),'Waiting memory owner issued')
                    counts['overlap']+=1
                if s['redirect']:
                    w=s['issue_warp'];check(not (current['debug_prefetch_valid']>>w&1),'Branch retained wrong-path prefetch')
                    target=s['base']
                    if configuration.get('simt_mode')=='simt-v1' and (s['ir']&0xf007f000)==0xf000:
                        word=s['ir'];target=((word>>25&7)<<13)|((word>>19&7)<<10)|((word>>10&3)<<8)|(word&255)
                    check(part(current['debug_pc'],w)==target,'Redirect PC differs from decoded target');counts['branches']+=1
                    branch_stats['taken']+=1;branch_stats['flushes']+=1
                    killed=[]
                    if s['debug_prefetch_valid']>>w&1:
                        p=part(s['debug_prefetch_pc'],w);check(p<len(program),'Buffered PC escaped ROM');killed.append(program[p])
                    if s['fetch_pending'] and s['pending_warp']==w:killed.append(s['instruction'])
                    branch_stats['squashed_stores']+=sum(store_word(x) for x in killed)
                    branch_stats['squashed_halts']+=sum(x>>28==15 for x in killed)
            if s['vreq_valid'] and s['vreq_ready']:
                check(s['vreq_tag'] not in seen_tags and len(transactions)<configuration.get('memory_slots',1),'Duplicate tag or vector capacity exceeded')
                owner=s['vreq_tag']&7;check(owner<warps and owner==s['memory_owner'],'Vector tag/owner mismatch')
                check(s['vreq_tag']>>32==s['launch_epoch'],'Vector tag belongs to stale launch epoch')
                check(owner in last_memory,'Vector request has no issuing instruction')
                origin=last_memory[owner]
                last_memory.pop(owner)
                check(s['vreq_mask']==origin['mask'],'Vector request lost issue mask')
                pending=dict(tag=s['vreq_tag'],mask=s['vreq_mask'],addr=s['vreq_addr'],data=s['vreq_data'],
                    write=s['vreq_write'],space=bool(s['vreq_space']),remaining=s['vreq_mask'],owner=owner,
                    canceled=False,fault=False,result=0,origin=origin,atomic=bool(s.get('vreq_atomic',0)),atomic_reads={})
                check(all(q['owner']!=owner for q in transactions.values()),'Warp owns two accepted transactions')
                transactions[pending['tag']]=pending;seen_tags.add(pending['tag'])
                if pending['atomic']:
                    check(not pending['write'] and not pending['space'],'Invalid atomic request flags')
                    counts['atomics']+=1
                if pending['mask'] and not pending['space']:
                    kind='writes' if pending['write'] else 'reads';vector_stats[kind]+=1
                    if pending['atomic']:vector_stats['writes']+=1
                    if origin['dynamic']:vector_stats['dynamic_'+kind]+=1
                counts['vectors']+=1
            for b in range(32):
                if s['bank_req_valid']>>b&1 and s['bank_req_ready']>>b&1:
                    tag=s['debug_bank_tags']>>(64*b)&0xffffffffffffffff
                    check(tag in transactions and b not in beats,'Physical beat has no unique captured tag')
                    pending=transactions[tag]
                    owner=pending['owner']
                    writing=s['bank_req_write']>>b&1
                    second=pending['atomic'] and bool(writing)
                    locked=[q['tag'] for q in transactions.values() if b in q['atomic_reads']]
                    check(not locked or locked==[tag] and second,'Atomic bank ownership crossed transaction')
                    lanes=[l for l in range(32) if pending['remaining']>>l&1 and (part(pending['addr'],l)//4)%32==b]
                    if second:
                        check(b in pending['atomic_reads'],'Atomic write has no successful locked read')
                        lane,word,old=pending['atomic_reads'][b];check(old is not None,'Atomic write preceded read response')
                        pointer=part(pending['addr'],lane)
                    else:
                        check(bool(lanes),'Physical beat belongs to inactive/already-issued lane')
                        check(not pending['atomic'] or b not in pending['atomic_reads'],'Bank ownership lost between atomic read and write')
                        lane=lanes[0];pointer=part(pending['addr'],lane);word=pointer//4
                        if pending['atomic']:pending['atomic_reads'][b]=(lane,word,None)
                    check((s['debug_bank_lanes']>>(5*b)&31)==lane,'Bank lane owner differs from pending request')
                    check(pointer%4==0 and part(s['bank_req_row'],b)==word//32,'Wrong bank row / alignment')
                    check(writing==(1 if second else pending['write']) and bool(s['bank_req_space']>>b&1)==pending['space'],'Wrong bank operation/space')
                    payload=((old+part(pending['data'],lane))&0xffffffff) if second else part(pending['data'],lane)
                    check(part(s['bank_req_wdata'],b)==payload,'Wrong bank write payload')
                    if configuration:
                        if pending['space']:
                            lo=owner//2*shared_words;check(lo<=word<lo+shared_words,'Shared access crossed block slot')
                        elif scratch_words and word>=scratch_base:
                            check(scratch_base+owner*scratch_words<=word<scratch_base+(owner+1)*scratch_words,'Scratch access crossed warp slot')
                            check(pending['origin']['ir']>>28 in (1,3),'Dynamic/gather memory entered private scratch')
                    event=dict(launch=launch,cycle=cycle,warp=owner,block=pending['origin']['block'],pc=pending['origin']['pc'],
                        write=writing,lane=lane,address=word,shared=int(pending['space']))
                    if pending['atomic']:event['atomic']=True
                    events.append(event)
                    if not pending['space']:
                        slots=slot_writes if writing else slot_reads;slots[owner]+=1
                    if not second:pending['remaining']&=~(1<<lane)
                    beats[b]=(tag,lane,word,writing,payload);counts['bank_requests']+=1
                if s['bank_rsp_valid']>>b&1 and s['bank_rsp_ready']>>b&1:
                    check(b in beats,'Bank response has no owner')
                    tag,lane,word,writing,payload=beats.pop(b);check(tag in transactions,'Bank context disappeared')
                    check(s['debug_bank_tags']>>(64*b)&0xffffffffffffffff==tag and s['debug_bank_lanes']>>(5*b)&31==lane,'Bank owner changed before response')
                    pending=transactions[tag];bad=bool(s['bank_rsp_fault']>>b&1)
                    if bad:pending['fault']=True
                    elif writing:memory[pending['space']][word]=payload
                    else:
                        check(word in memory[pending['space']],'Read uninitialized shared/global location')
                        expected=memory[pending['space']][word]
                        check(part(s['bank_rsp_data'],b)==expected,'Bank read differs from independent memory')
                        pending['result']|=expected<<(lane*32)
                        if pending['atomic']:pending['atomic_reads'][b]=(lane,word,expected)
                    if pending['atomic'] and writing:pending['atomic_reads'].pop(b)
                    counts['bank_responses']+=1
            if s['memory_flush']:
                for packet in transactions.values():packet['canceled']=True
                matrix=None
            if s['vrsp_valid'] and not s['vrsp_fault']:
                check(s['vrsp_tag'] in transactions,'Offered result has no accepted tag');packet=transactions[s['vrsp_tag']]
                check(packet['remaining']==0 and not packet['atomic_reads'] and not any(beat[0]==s['vrsp_tag'] for beat in beats.values()),'Offered result preceded its physical completion')
                check(s['vrsp_data']==(0 if packet['write'] else packet['result']),'Offered vector payload differs from completed beats')
            if s['vrsp_valid'] and s['vrsp_ready']:
                check(s['vrsp_tag'] in transactions,'Vector response has no accepted tag');pending=transactions[s['vrsp_tag']]
                check(not any(beat[0]==s['vrsp_tag'] for beat in beats.values()),'Vector response preceded its bank drain')
                if s['vrsp_fault']:check(not beats,'Fault response preceded global bank drain')
                if not s['execution_fault'] and not s['soft_abort'] and not s['memory_draining']:
                    check(s['vrsp_tag']==pending['tag'] and not s['vrsp_fault'],'Success response changed tag/error')
                    check(s['memory_complete'],'Accepted success response did not complete owner')
                    check(pending['remaining']==0 and not pending['atomic_reads'],'Response omitted active lanes or an atomic write')
                    if pending['write']:
                        check(not s['load_writeback'],'STORE wrote register file');counts['stores']+=1
                    else:
                        check(s['load_writeback'] and s['writeback_owner']==pending['owner'] and s['writeback_mask']==pending['mask'],'LOAD wrote wrong owner/mask')
                        check(s['vrsp_data']==pending['result'],'LOAD vector routing differs from bank returns');counts['loads']+=1
                    check(part(current['debug_pc'],pending['owner'])==part(s['debug_pc'],pending['owner'])+1,'Response did not advance owner exactly once')
                else:check(not s['load_writeback'],'Fault/canceled response wrote register file')
                counts['responses']+=1;transactions.pop(s['vrsp_tag']);pending=None
            counts['peak_vectors']=max(counts['peak_vectors'],len(transactions))
            counts['peak_bank_contexts']=max(counts['peak_bank_contexts'],len({beat[0] for beat in beats.values()}))
            if s['vreq_valid'] and not s['vreq_ready']:
                check(all(current[n]==s[n] for n in ('vreq_valid','vreq_write','vreq_space','vreq_tag','vreq_mask','vreq_addr','vreq_data')),'Held core vector request changed')
                if 'vreq_atomic' in s:check(current['vreq_atomic']==s['vreq_atomic'],'Held atomic request kind changed')
            if s['vrsp_valid'] and not s['vrsp_ready']:
                check(all(current[n]==s[n] for n in ('vrsp_valid','vrsp_fault','vrsp_tag','vrsp_data')),'Held vector response changed')
            for b in range(32):
                if s['bank_req_valid']&~s['bank_req_ready']&(1<<b):
                    check(current['bank_req_valid']>>b&1,'Held bank VALID withdrawn')
                    check(all((current[n]^s[n])>>b&1==0 for n in ('bank_req_write','bank_req_space')) and
                        all((current[n]^s[n])>>(32*b)&0xffffffff==0 for n in ('bank_req_row','bank_req_wdata')),'Held bank payload changed')
                    check((current['debug_bank_tags']^s['debug_bank_tags'])>>(64*b)&0xffffffffffffffff==0 and
                        (current['debug_bank_lanes']^s['debug_bank_lanes'])>>(5*b)&31==0,'Held bank owner changed')
        if current['rst_n']:
            if current['memory_quiescent']:
                check(not beats and current['bank_req_valid']==0,'Quiescence preceded offered/inflight drain')
                if transactions:
                    check(all(q['canceled'] for q in transactions.values()),'Non-canceled transaction disappeared');counts['canceled']+=len(transactions);transactions.clear();pending=None
            if current['done']:
                check(not current['busy'] and current['memory_quiescent'],'Done exposed busy memory')
                if previous and previous['busy']:finished_cycles.append(cycle)
        previous=current
    check(not transactions and not beats,'Trace ended with outstanding memory')
    actual=[int(x,16) for x in (folder/actual_name).read_text().splitlines() if x and not x.startswith('//')]
    check(actual==[memory[False][i] for i in range(len(initial))],'Committed physical writes differ from entire raw RAM including aborted tails')
    return {'status':'PASS',**counts,'cycles':finished_cycles,'issues':issues,'events':events,'blocks':blocks,
        'matrix_events':matrix_stats,'matrix_intervals':matrix_intervals,'branch_events':branch_stats,**vector_stats}
