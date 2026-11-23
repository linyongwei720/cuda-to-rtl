"""Independent checks of issue/return ownership and shared-unit overlap logs."""
import re


def verify_trace(report,log):
    if report.get('memory_mode','legacy')!='legacy':raise ValueError('Elastic memory requires the variable-latency elastic_wave verifier')
    slots=report['warps'];grid=report['launch']['grid_dim'];issues=report['issues']
    if not issues or any(a['cycle']>=b['cycle'] for a,b in zip(issues,issues[1:])):
        raise ValueError('Shared SIMD path issued more than once per cycle or has no trace')
    owners={};resident={};finished=[];first_pc={};by_cycle={e['cycle']:e for e in issues}
    assigned={w:w for w in range(min(slots,grid))};next_block=min(slots,grid);next_pc={}
    redirects={int(c):(int(w),int(b),int(p),int(t)) for c,w,b,p,t in re.findall(
        r'^BRANCH cycle=(\d+) warp=(\d+) block=(\d+) pc=(\d+) target=(\d+)$',log,re.M)}
    for e in issues:
        w,b=e['warp'],e['block']
        if not 0<=w<slots or not 0<=b<grid:raise ValueError('Issue has invalid slot/block')
        if assigned.get(w)!=b:raise ValueError('Wrong live resident block owner')
        if b not in owners:
            if w in resident:raise ValueError('Reused a live resident slot')
            owners[b]=w;resident[w]=b;first_pc[b]=e['pc']
        if owners[b]!=w or resident.get(w)!=b:raise ValueError('Instruction executed on wrong block owner')
        if e['pc']!=next_pc.get(b,0):raise ValueError('Per-warp PC did not follow retirement/branch order')
        next_pc[b]=e['pc']+1
        if e['cycle'] in redirects:
            rw,rb,rp,target=redirects[e['cycle']]
            if (w,b,e['pc'])!=(rw,rb,rp) or e['ir']>>28 not in (4,5) or target!=(e['ir']&0x7ffff):raise ValueError('Branch trace has wrong owner/target')
            next_pc[b]=target
        if e['ir']>>28==15:
            finished.append(b);resident.pop(w)
            if next_block<grid:assigned[w]=next_block;next_block+=1
            else:assigned.pop(w)
    if resident or sorted(finished)!=list(range(grid)) or any(v!=0 for v in first_pc.values()):raise ValueError('Missing/reset-corrupted block contexts')
    if finished!=report['completion_order']:raise ValueError('HALT/completion records disagree')
    returns=re.findall(r'^LOAD_RETURN cycle=(\d+) warp=(\d+) block=(\d+) rd=(\d+) mask=([0-9a-f]+)$',log,re.M)
    loads=[e for e in issues if e['ir']>>28 in (1,11) or (e['ir']>>28==0 and (e['ir']>>16)&7==5)]
    load_cycles={e['cycle'] for e in loads}
    if len(returns)!=len(loads):raise ValueError('Missing/extra LOAD return')
    overlap=0
    for c,w,b,rd,mask in returns:
        c,w,b,rd,mask=int(c),int(w),int(b),int(rd),int(mask,16);request=by_cycle.get(c-1)
        if c-1 not in load_cycles or request is None or (request['warp'],request['block'],(request['ir']>>25)&7,request['mask'])!=(w,b,rd,mask):
            raise ValueError('LOAD response does not belong to previous-cycle request')
        if c in by_cycle and by_cycle[c]['warp']!=w:overlap+=1
    if overlap!=report['multiwarp']['load_overlap']:raise ValueError('LOAD overlap count disagrees with actual trace')
    scratch_events=[]
    base,size=report['scratch_base'],report['scratch_words']
    for e in report['lane_memory']['events']:
        if size and e['address']>=base:
            w=owners[e['block']]
            if not base+w*size<=e['address']<base+(w+1)*size:raise ValueError('Spill accessed another resident warp slice')
            scratch_events.append(e)
    starts=[tuple(map(int,m)) for m in re.findall(r'^MATRIX_START block=(\d+) pc=(\d+) cycle=(\d+)$',log,re.M)]
    dones=[tuple(map(int,m)) for m in re.findall(r'^MATRIX_DONE block=(\d+) pc=(\d+) cycle=(\d+)$',log,re.M)]
    if len(starts)!=len(dones):raise ValueError('Missing matrix completion')
    if 'branch_events' in report and len(redirects)!=report['branch_events']['flushes']:raise ValueError('Branch flush evidence disagrees')
    if 'matrix_events' in report and (len(starts)!=report['matrix_events']['starts'] or len(dones)!=report['matrix_events']['completed']):raise ValueError('Matrix event counts disagree')
    matrix_overlap=0;previous_end=0
    for (b,p,c),(db,dp,dc) in zip(starts,dones):
        if (b,p)!=(db,dp) or c<previous_end or dc-c!=4096//report['matrix_macs']+1:raise ValueError('Matrix owner/latency/serialization mismatch')
        previous_end=dc
        matrix_overlap+=sum(c<e['cycle']<dc and e['warp']!=owners[b] for e in issues)
    if matrix_overlap!=report['multiwarp']['matrix_overlap']:raise ValueError('MMA overlap count disagrees with actual trace')
    return {'status':'PASS','blocks':grid,'slots_used':len(set(owners.values())),'issues':len(issues),
        'load_returns':len(returns),'load_overlap':overlap,'matrix_overlap':matrix_overlap,
        'scratch_lane_events':len(scratch_events),'owner_by_block':owners}
