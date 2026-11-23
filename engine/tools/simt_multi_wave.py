"""Positive-kernel PC/RF/path replay, paired with bank/RAM and FP audits.

Integer operations and FP source operands are replayed independently. FP results
are checked by fp32_wave against SoftFloat; matrix read payloads continue to use
the existing matrix engine and end-to-end RAM reference, not a new matrix model.
"""
from pathlib import Path
if __package__:
    from .vcd_stream import falling_edges
    from .simt_isa import decode_simt
else:
    from vcd_stream import falling_edges
    from simt_isa import decode_simt
FULL=0xffffffff
def part(v,i):return v>>(32*i)&FULL
def signed(v,n):return v-(1<<n) if v>>(n-1)&1 else v
def audit(folder,warps,*,configuration=None,top='tb_elastic_compiled',wave_name='elastic-kernel.vcd'):
    folder=Path(folder);configuration=configuration or {};launch=configuration.get('launch',{})
    arguments=launch.get('arguments')
    if arguments is None:
        packed=int((folder/'args.hex').read_text().strip(),16);arguments=[part(packed,i) for i in range(8)]
    arguments=list(arguments)+[0]*8
    grid=launch.get('grid_dim');block_threads=launch.get('block_dim',32);shared_words=max(32,configuration.get('shared_words',64))
    scratch_base=configuration.get('scratch_base',0);scratch_words=configuration.get('scratch_words',0)
    names=('clk','rst_n','busy','done','fault','launch_accept','issue_valid','issue_warp','ir','execution_fault','debug_pc','debug_block','debug_mask',
        'debug_path_mask','debug_local_mask','debug_simt_depth','debug_live','debug_prefetch_valid','redirect','load_writeback','writeback_owner','writeback_rd',
        'writeback_mask','vrsp_data','vrsp_tag','memory_complete','memory_return_owner','execute_writes_register','execute_result','vreq_valid','vreq_ready','vreq_tag','vreq_mask','vreq_addr','vreq_data','vreq_write','vreq_space',
        'fp_complete','fp_rsp_data','fp_rsp_mask','fp_owner','fp_a','fp_b','fp_c','fp_req_ready','context_grid_dim',
        'matrix_done','matrix_done_warp')
    signals={n:top+'.dut.'+n for n in names};previous=None
    atomic_mode=configuration.get('atomic_mode','none')
    if atomic_mode not in ('none','global-add-v1'):raise ValueError('Unknown atomic architectural replay mode')
    if atomic_mode=='global-add-v1':
        if __package__:
            from .atomic_mode import atomic_configuration
            from .atomic_isa import decode_atomic
        else:
            from atomic_mode import atomic_configuration
            from atomic_isa import decode_atomic
        atomic_settings=atomic_configuration(configuration)
        atomic_encoding=atomic_settings['atomic_encoding'];atomic_page=9 if atomic_encoding=='page9-prototype-v1' else 10
        signals['vreq_atomic']=top+'.dut.vreq_atomic'
        signals['memory_quiescent']=top+'.dut.memory_quiescent'
    regs=[[[0]*8 for _ in range(32)] for _ in range(warps)];paths=[FULL]*warps;locals=[FULL]*warps;stacks=[[] for _ in range(warps)];pcs=[0]*warps;blocks=[0]*warps;pending={}
    fp_pending={};barriers=set();matrix=None
    counts=dict(issues=0,splits=0,elses=0,joins=0,max_depth=0,empty_then=0,empty_else=0,redirects=0,recycles=0,branch_no_lane0=0,address_no_lane0=0,
        fp_issues=0,fp_returns=0,barrier_releases=0,matrix_starts=0,matrix_returns=0,matrix_reads_hardware=0)
    shuffle_mode=configuration.get('shuffle_mode','none')
    if shuffle_mode not in ('none','idx-v1'):raise ValueError('Unknown shuffle replay mode')
    if shuffle_mode=='idx-v1':counts['shuffles']=0
    if atomic_mode=='global-add-v1':counts.update(atomics=0,fences=0)
    program=[int(x,16) for x in (folder/'program.hex').read_text().splitlines()]
    def require(v,m):
        if not v:raise ValueError(str(folder)+': '+m)
    for current in falling_edges(folder/wave_name,signals):
        if previous and previous['rst_n']:
            s=previous
            if s['launch_accept']:
                regs=[[[0]*8 for _ in range(32)] for _ in range(warps)];paths=[FULL]*warps;locals=[FULL]*warps;stacks=[[] for _ in range(warps)];pcs=[0]*warps
                blocks=[part(current['debug_block'],w) for w in range(warps)];fp_pending={};barriers=set();matrix=None;pending={}
            if s['busy']:
                for w in range(warps):
                    require(part(s['debug_path_mask'],w)==paths[w] and part(s['debug_local_mask'],w)==locals[w],'Path/local masks differ from replay')
                    require(part(s['debug_mask'],w)==paths[w]&locals[w],'Effective mask widened path')
                    require((s['debug_simt_depth']>>(5*w)&31)==len(stacks[w]),'Stack depth differs from replay')
                if s['load_writeback']:
                    w=s['writeback_owner'];rd=s['writeback_rd'];mask=s['writeback_mask']
                    require(w in pending and pending[w].get('accepted') and pending[w]['tag']==s['vrsp_tag'] and not pending[w]['write'] and pending[w]['mask']==mask and pending[w]['rd']==rd,'LOAD lost issue owner/mask/rd')
                    for lane in range(32):
                        if mask>>lane&1:regs[w][lane][rd]=part(s['vrsp_data'],lane)
                if s['fp_complete']:
                    w=s['fp_owner'];require(w in fp_pending,'Unowned FP writeback');packet=fp_pending.pop(w)
                    require(s['fp_rsp_mask']==packet['mask'],'FP changed captured path/tail mask')
                    for lane in range(32):
                        if packet['mask']>>lane&1:regs[w][lane][packet['rd']]=part(s['fp_rsp_data'],lane)
                    pcs[w]+=1;counts['fp_returns']+=1
                if s['memory_complete']:
                    w=s['memory_return_owner'];require(w in pending and pending[w].get('accepted') and pending[w]['tag']==s['vrsp_tag'],'Unowned completion');pcs[w]+=1;pending.pop(w)
                if s['matrix_done']:
                    require(matrix is not None and matrix==s['matrix_done_warp'],'Unowned matrix completion');pcs[matrix]+=1;matrix=None;counts['matrix_returns']+=1
                if s['issue_valid']:
                    require(not s['execution_fault'],'Unexpected execution fault');w=s['issue_warp'];word=s['ir'];op=word>>28;rd=word>>25&7;a=word>>22&7;b=word>>19&7;ext=word>>16&7;page=word>>12&15
                    require(part(s['debug_pc'],w)==pcs[w] and word==program[pcs[w]],'PC/ROM stream differs from independent control flow');counts['issues']+=1
                    mask=paths[w]&locals[w];active=[i for i in range(32) if mask>>i&1];path_lanes=[i for i in range(32) if paths[w]>>i&1]
                    require(w not in fp_pending and w not in pending and w not in barriers and matrix!=w,'Waiting owner issued another instruction')
                    nextpc=pcs[w]+1;result=None;redirect=False
                    if op==0 and ext==0 and page==15:
                        if word>>8&3==3:
                            require(word & 0xf03fffff == 0xf300,'Invalid BALLOT encoding')
                            operation,predicate,target=3,a,0
                            result=[sum(1<<i for i in active if regs[w][i][a]!=0)]*32
                            counts['ballots']=counts.get('ballots',0)+1
                        else:
                            operation,predicate,target=decode_simt(word,len(program))
                            require(locals[w]==FULL,'Structured control inherited temporary mask')
                        if operation==3:pass
                        elif operation==0:
                            require(len(stacks[w])<8 and paths[w]!=0,'Invalid SPLIT depth/path')
                            yes=sum(1<<i for i in path_lanes if regs[w][i][a]!=0);no=paths[w]&~yes
                            stacks[w].append(dict(parent=paths[w],other=no,else_pc=target,phase=0));paths[w]=yes;counts['splits']+=1;counts['max_depth']=max(counts['max_depth'],len(stacks[w]))
                            if not yes:nextpc=target;redirect=True;counts['empty_then']+=1
                        elif operation==1:
                            require(stacks[w] and not stacks[w][-1]['phase'] and stacks[w][-1]['else_pc']==pcs[w],'ELSE mismatch')
                            frame=stacks[w][-1];frame.update(phase=1,join_pc=target);paths[w]=frame['other'];counts['elses']+=1
                            if not paths[w]:nextpc=target;redirect=True;counts['empty_else']+=1
                        elif operation==2:
                            require(stacks[w] and stacks[w][-1]['phase'] and stacks[w][-1]['join_pc']==pcs[w],'JOIN mismatch')
                            paths[w]=stacks[w].pop()['parent'];counts['joins']+=1
                        else:raise ValueError('Unexpected SIMT operation')
                    elif op==0 and ext==2:locals[w]=sum(1<<i for i in range(32) if regs[w][i][a]!=0)
                    elif op==0 and ext==3:locals[w]=FULL
                    elif op==0 and ext==1:result=list(range(32))
                    elif op==0 and ext==4:
                        selector=word&15;require(selector<=(11 if block_threads==64 else 10),'Invalid SREG')
                        value=arguments[selector] if selector<8 else blocks[w] if selector==8 else (grid if grid is not None else s['context_grid_dim']) if selector==9 else block_threads if selector==10 else w%2
                        result=[value]*32
                    elif op==0 and ext==0 and page==12:
                        operation=word>>8&3
                        def integer(r):
                            x,y=r[a],r[b]
                            if operation==0:return x*y&FULL
                            if operation==1:return x<<y&FULL if y<32 else 0
                            if operation==2:return x>>y if y<32 else 0
                            return signed(x,32)>>y&FULL if y<32 else FULL if x>>31 else 0
                        result=[integer(r) for r in regs[w]]
                    elif op==0 and ext==0 and atomic_mode=='global-add-v1' and page==atomic_page:
                        decoded=decode_atomic(word,enforce_abi=False,encoding=atomic_encoding)
                        if decoded[0]=='fence':
                            require(not pending and s['memory_quiescent'],'Fence crossed pending memory')
                            counts['fences']+=1
                        else:
                            require(w not in pending,'Two atomic/memory issues for one warp')
                            pending[w]=dict(owner=w,mask=mask,addresses=[r[a] for r in regs[w]],space=False,
                                         write=False,atomic=True,rd=rd,data=[r[b] for r in regs[w]])
                            nextpc=pcs[w];counts['atomics']+=1
                    elif op==0 and ext==0 and page==1:
                        require(shuffle_mode=='idx-v1' and word&0xf007ffff==0x1000,'Invalid/disabled canonical shuffle replay')
                        source=[r[a] for r in regs[w]];indices=[r[b] for r in regs[w]]
                        require(all(indices[i]<32 and mask>>indices[i]&1 for i in active),'Invalid shuffle source participation/index')
                        result=[source[indices[i]] if mask>>i&1 else regs[w][i][rd] for i in range(32)]
                        counts['shuffles']+=1
                    elif op==0 and ext==0 and page==14:
                        require(w not in fp_pending and s['fp_req_ready'],'FP owner already pending or not accepted');c=word>>5&7
                        for lane in range(32):
                            if mask>>lane&1:
                                require((part(s['fp_a'],lane),part(s['fp_b'],lane),part(s['fp_c'],lane))==(regs[w][lane][a],regs[w][lane][b],regs[w][lane][c]),'FP operands differ from independent RF replay')
                        fp_pending[w]=dict(mask=mask,rd=rd);nextpc=pcs[w];counts['fp_issues']+=1
                    elif op in (2,7,8,9,10):
                        result=[((r[a]+r[b]) if op==2 else (r[a]-r[b]) if op==7 else (r[a]&r[b]) if op==8 else (r[a]|r[b]) if op==9 else (r[a]^r[b]))&FULL for r in regs[w]]
                    elif op==6:result=[signed(word&0x1ffffff,25)&FULL]*32
                    elif op==13:
                        predicate=word>>15&15;require(predicate<10,'Invalid comparison')
                        def comparison(r):
                            x,y=r[a],r[b];sx,sy=signed(x,32),signed(y,32)
                            return (x==y,x!=y,sx<sy,sx<=sy,sx>sy,sx>=sy,x<y,x<=y,x>y,x>=y)[predicate]
                        result=[FULL if comparison(r) else 0 for r in regs[w]]
                    elif op==14:result=[r[a] if r[ext]!=0 else r[b] for r in regs[w]]
                    elif op in (4,5):
                        values=[regs[w][i][a]==regs[w][i][b] for i in path_lanes];require(values and len(set(values))==1,'Nonuniform branch')
                        take=values[0] if op==4 else not values[0]
                        if take:nextpc=word&0x7ffff;redirect=True
                        if not paths[w]&1:counts['branch_no_lane0']+=1
                    elif op in (1,3,11,12) or (op==0 and (ext in (5,6) or ext==0 and page in (11,13) and not(page==11 and word>>8&15==2))):
                        require(w not in pending,'Two memory issues for one warp')
                        lane_memory=op==0 and ext==0 and page==13;shared=op==0 and ext==0 and (page==11 or lane_memory and bool(word&0x200))
                        writing=op in (3,12) or op==0 and (ext==6 or ext==0 and bool(word&0x100))
                        data_reg=b if op==0 and (ext==6 or page in (11,13)) else a
                        if lane_memory:addresses=[r[a]+(w//2*shared_words*4 if shared else 0) for r in regs[w]]
                        else:
                            base_reg=a if op==11 or op==0 else b
                            dynamic=op in (11,12) or op==0
                            if dynamic:
                                value=regs[w][active[0]][base_reg] if active else 0
                                require(all(regs[w][i][base_reg]==value for i in active),'Nonuniform memory base')
                                base=value+signed(word&0x7ffff,19) if op in (11,12) else value//4
                                if op==0 and active:require(value%4==0,'Unaligned byte base')
                            else:
                                base=word&0x7ffff
                                if scratch_words and scratch_base<=base<scratch_base+scratch_words:base+=w*scratch_words
                            addresses=[(base+i)*4+(w//2*shared_words*4 if shared else 0) for i in range(32)]
                        pending[w]=dict(owner=w,mask=mask,addresses=addresses,space=shared,write=writing,rd=rd,data=[regs[w][i][data_reg] for i in range(32)])
                        nextpc=pcs[w]
                        if active and not mask&1:counts['address_no_lane0']+=1
                    elif op==0 and ext==0 and page==11 and word>>8&15==2:
                        require(block_threads==64 and not stacks[w] and mask==FULL,'Barrier used a partial path/block')
                        peer=w^1
                        if peer in barriers:
                            require(blocks[peer]==blocks[w],'Barrier crossed logical blocks');barriers.remove(peer);pcs[peer]+=1;counts['barrier_releases']+=1
                        else:barriers.add(w);nextpc=pcs[w]
                    elif op==0 and ext==7 and page==10:
                        require(not stacks[w] and mask==FULL,'Matrix instruction used a partial path');operation=word>>8&15
                        if operation==4:
                            require(matrix is None,'Two matrix owners');matrix=w;nextpc=pcs[w];counts['matrix_starts']+=1
                        elif operation==5:
                            result=[part(s['execute_result'],i) for i in range(32)];counts['matrix_reads_hardware']+=1
                        else:require(operation in (0,1,2,3),'Invalid matrix operation')
                    elif op==15:
                        require(not stacks[w] and (w^1) not in barriers,'HALT abandoned path/block barrier');nextpc=pcs[w]
                    else:raise ValueError('Unexpected replay opcode '+hex(word))
                    require(bool(s['execute_writes_register'])==(result is not None),'RF write enable differs')
                    if result is not None:
                        for i in active:
                            require(part(s['execute_result'],i)==result[i],'ALU result differs from independent RF replay');regs[w][i][rd]=result[i]
                    require(bool(s['redirect'])==redirect,'Redirect enable differs from decoded path');pcs[w]=nextpc
                    if redirect:
                        require(not current['debug_prefetch_valid']>>w&1,'Redirect retained prefetched instruction');counts['redirects']+=1
                if s['vreq_valid'] and s['vreq_ready']:
                    owner=s['vreq_tag']&7;require(owner in pending,'Request has no issuing warp');packet=pending[owner]
                    require(not packet.get('accepted') and packet['mask']==s['vreq_mask'] and packet['write']==bool(s['vreq_write']) and packet['space']==bool(s['vreq_space']),'Memory request mask/type/space differs')
                    packet.update(accepted=True,tag=s['vreq_tag'])
                    if atomic_mode=='global-add-v1':require(bool(s['vreq_atomic'])==packet.get('atomic',False),'Atomic request kind differs')
                    for i in range(32):
                        if packet['mask']>>i&1:
                            require(part(s['vreq_addr'],i)==packet['addresses'][i],'Memory address differs from RF/path/context replay')
                            if packet['write'] or packet.get('atomic',False):require(part(s['vreq_data'],i)==packet['data'][i],'STORE/atomic data differs from independent RF')
                for w in range(warps):
                    newblock=part(current['debug_block'],w)
                    if newblock!=blocks[w]:
                        require(not stacks[w] and w not in pending and w not in fp_pending and w not in barriers and matrix!=w,'Path/engine state survived block recycle');blocks[w]=newblock;pcs[w]=0;paths[w]=FULL;locals[w]=FULL;regs[w]=[[0]*8 for _ in range(32)];counts['recycles']+=1
                for w in range(warps):
                    require(part(current['debug_pc'],w)==pcs[w],'Post-edge PC differs from replay')
                    require(part(current['debug_path_mask'],w)==paths[w] and part(current['debug_local_mask'],w)==locals[w],'Post-edge masks differ')
                    require((current['debug_simt_depth']>>(5*w)&31)==len(stacks[w]),'Post-edge stack differs')
            if current['done']:require(not pending and not fp_pending and not barriers and matrix is None and all(not stack for stack in stacks),'Done before memory/FP/matrix/barrier/paths drained')
        previous=current
    require(counts['issues'] and counts['splits']==counts['elses']==counts['joins'] and counts['fp_issues']==counts['fp_returns'],'Truncated structured control/FP trace')
    return dict(status='PASS',**counts)
