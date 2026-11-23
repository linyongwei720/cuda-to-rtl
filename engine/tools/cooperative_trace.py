"""ABI3 pair allocation, PC, load tags, shared isolation and barrier proof."""
import re
if __package__:from .test_cooperative import wave_audit
else:from test_cooperative import wave_audit


def verify_cooperative(report,log,wave):
    if report.get('memory_mode','legacy')!='legacy':raise ValueError('Elastic memory requires the variable-latency elastic_wave verifier')
    slots=report['warps'];grid=report['launch']['grid_dim'];issues=report['issues']
    if not issues or any(a['cycle']>=b['cycle'] for a,b in zip(issues,issues[1:])):raise ValueError('Shared issue path lost single-issue ordering')
    assigned={w:w//2 for w in range(min(slots,grid*2))};next_block=min(slots//2,grid)
    next_pc={};done={};finished=[];by_cycle={e['cycle']:e for e in issues};parked={};generations={}
    redirects={int(c):(int(w),int(b),int(p),int(t)) for c,w,b,p,t in re.findall(
        r'^BRANCH cycle=(\d+) warp=(\d+) block=(\d+) pc=(\d+) target=(\d+)$',log,re.M)}
    barriers={int(c):tuple(map(int,(w,b,p,g,r))) for c,w,b,p,g,r in re.findall(
        r'^BARRIER cycle=(\d+) warp=(\d+) block=(\d+) pc=(\d+) generation=(\d+) release=(\d+)$',log,re.M)}
    for e in issues:
        c,w,b=e['cycle'],e['warp'],e['block'];key=(b,w%2)
        if assigned.get(w)!=b or w in done.get(b,set()):raise ValueError('Wrong cooperative slot lifetime')
        if e['pc']!=next_pc.get(key,0) or key in parked:raise ValueError('Cooperative PC/release mismatch')
        next_pc[key]=e['pc']+1
        if c in redirects:
            rw,rb,rp,t=redirects[c]
            if (rw,rb,rp)!=(w,b,e['pc']):raise ValueError('Wrong branch owner')
            next_pc[key]=t
        if e['ir']==0xb200:
            if c not in barriers:raise ValueError('Missing barrier record')
            bw,bb,bp,g,release=barriers[c]
            if (bw,bb,bp)!=(w,b,e['pc']) or g!=generations.get(b,0):raise ValueError('Wrong barrier generation/owner')
            peer=(b,(w^1)%2)
            if release:
                if peer not in parked:raise ValueError('Barrier released without peer')
                parked.pop(peer);generations[b]=g+1
            else:parked[key]=g
        if e['ir']>>28==15:
            done.setdefault(b,set()).add(w)
            if len(done[b])==2:
                finished.append(b)
                for slot in (w&~1,(w&~1)+1):
                    if next_block<grid:assigned[slot]=next_block
                    else:assigned.pop(slot)
                if next_block<grid:next_block+=1
    if parked or assigned or sorted(finished)!=list(range(grid)) or finished!=report['completion_order']:raise ValueError('Incomplete cooperative block lifetime')
    requests=[e for e in issues if e['ir']>>28 in (1,11) or (e['ir']>>28==0 and ((e['ir']>>16)&7)==5) or (e['ir']&0xf03fffff)==0xb000]
    returns=re.findall(r'^LOAD_RETURN cycle=(\d+) warp=(\d+) block=(\d+) rd=(\d+) mask=([0-9a-f]+)$',log,re.M)
    spaces={int(c):(int(w),int(s)) for c,w,s in re.findall(r'^COOP_RETURN cycle=(\d+) warp=(\d+) shared=(\d+)$',log,re.M)}
    if len(returns)!=len(requests) or len(spaces)!=len(requests):raise ValueError('Missing cooperative LOAD return')
    for c,w,b,rd,mask in returns:
        c,w,b,rd,mask=int(c),int(w),int(b),int(rd),int(mask,16);request=by_cycle.get(c-1)
        if request not in requests or (request['warp'],request['block'],(request['ir']>>25)&7,request['mask'])!=(w,b,rd,mask):raise ValueError('Wrong cooperative LOAD tag')
        shared=int((request['ir']&0xf03fffff)==0xb000)
        if spaces.get(c)!=(w,shared):raise ValueError('LOAD memory-space tag mismatch')
    shared_events=re.findall(r'^SHARED_LANE cycle=(\d+) warp=(\d+) block=(\d+) write=(\d+) lane=(\d+) address=(\d+)$',log,re.M)
    for row in shared_events:
        c,w,b,write,lane,address=map(int,row);e=by_cycle.get(c)
        if not e or (e['warp'],e['block'])!=(w,b) or not (e['mask']>>lane)&1 or not (w//2)*report['shared_words']<=address<(w//2+1)*report['shared_words']:
            raise ValueError('Shared access escaped block allocation/mask')
    for row in re.findall(r'^COOP_LANE cycle=(\d+) warp=(\d+) block=(\d+) write=(\d+) lane=(\d+) address=(\d+)$',log,re.M):
        c,w,b,write,lane,address=map(int,row);e=by_cycle.get(c)
        if not e or (e['warp'],e['block'])!=(w,b) or not (e['mask']>>lane)&1:raise ValueError('Global access escaped warp mask/owner')
        if report['scratch_words'] and address>=report['scratch_base']:
            start=report['scratch_base']+w*report['scratch_words']
            if not start<=address<start+report['scratch_words']:raise ValueError('Scratch escaped physical slot')
    audit=wave_audit(wave,slots,top='tb_multiwarp_kernel')
    if audit['arrivals']!=len(barriers) or audit['blocks']!=grid:raise ValueError('Wave/log barrier or lifetime mismatch')
    if audit['shared_returns']!=sum((e['ir']&0xf03fffff)==0xb000 for e in requests):raise ValueError('Wave/log shared return mismatch')
    starts=[tuple(map(int,row)) for row in re.findall(r'^MATRIX_START block=(\d+) pc=(\d+) cycle=(\d+)$',log,re.M)]
    dones=[tuple(map(int,row)) for row in re.findall(r'^MATRIX_DONE block=(\d+) pc=(\d+) cycle=(\d+)$',log,re.M)]
    expected=[e for e in issues if e['ir']==0x7a400]
    if len(expected)!=len(starts) or len(starts)!=len(dones):raise ValueError('Missing cooperative MMA completion')
    previous_end=0
    for e,start,completion in zip(expected,starts,dones):
        b,p,c=start;db,dp,dc=completion
        if (b,p,c)!=(e['block'],e['pc'],e['cycle']) or (db,dp)!=(b,p) or c<previous_end or dc-c!=4096//report['matrix_macs']+1:
            raise ValueError('Cooperative MMA ownership/serialization/latency mismatch')
        previous_end=dc
    return {'status':'PASS','block_completions':len(finished),'warp_completions':sum(map(len,done.values())),
        'load_returns':len(returns),'shared_lane_events':len(shared_events),'wave':audit}
