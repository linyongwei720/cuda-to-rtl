"""Conservative spatial certificates, evaluated without executing a CUDA kernel."""
LIMITS={False:(-(1<<31),(1<<31)-1),True:(0,(1<<32)-1)}
OPS={'add','sub','mul','and','or','xor','shl','lshr','ashr'}
COMPARE={'<','<=','>','>=','==','!='}
def const(value,unsigned=False):return dict(op='const',value=value,unsigned=bool(unsigned))
def unknown(token,unsigned=False):return dict(op='unknown',token=token,unsigned=bool(unsigned))
def cast(expr,unsigned):
    if expr is None:return None
    if expr.get('unsigned')==unsigned:return expr
    if expr.get('op')=='cast' and expr['value'].get('unsigned')==unsigned:return expr['value']
    return dict(op='cast',value=expr,unsigned=bool(unsigned))
def binary(op,a,b,unsigned):
    if op=='add' and a==const(0,unsigned):return b
    if op=='add' and b==const(0,unsigned):return a
    return dict(op=op,args=[a,b],unsigned=bool(unsigned))
def inverse(guards):
    if len(guards)!=1:return ()
    g=guards[0]
    return ({**g,'op':{'<':'>=','<=':'>','>':'<=','>=':'<','==':'!=','!=':'=='}[g['op']]},)

def pointer_sum(a,b,unsigned=False):
    # Pointer additions are wider than the32-bit integer offsets they consume.
    # Only erase a zero when the retained type annotation is also unchanged.
    if a.get('op')=='const' and a['value']==0 and b.get('unsigned')==unsigned:return b
    if b.get('op')=='const' and b['value']==0 and a.get('unsigned')==unsigned:return a
    return dict(op='ptr-add',args=[a,b],unsigned=bool(unsigned))
def _type(node):
    u=node.get('unsigned')
    if type(u) is not bool:raise ValueError('Bounds expression requires a boolean integer signedness')
    return u
def _bits(value,unsigned):
    value&=0xffffffff
    return value if unsigned or value<1<<31 else value-(1<<32)
def interval(node,args,grid,block,depth=0):
    if depth>64 or not isinstance(node,dict):raise ValueError('Invalid/too deep atomic bounds expression')
    op=node.get('op');u=_type(node);limits=LIMITS[u]
    def child(x):return interval(x,args,grid,block,depth+1)
    if op=='const':
        if set(node)!={'op','value','unsigned'} or type(node['value']) is not int or not -(1<<31)<=node['value']<1<<32:raise ValueError('Invalid bounds constant')
        n=_bits(node['value'],u);return n,n
    if op=='arg':
        if set(node)!={'op','slot','unsigned'} or type(node['slot']) is not int or not 0<=node['slot']<len(args):raise ValueError('Invalid bounds argument')
        n=_bits(args[node['slot']],u);return n,n
    if op=='unknown':
        if set(node)!={'op','token','unsigned'} or not isinstance(node['token'],str) or not node['token']:raise ValueError('Invalid unknown bounds value')
        return limits
    if op=='builtin':
        if set(node)!={'op','name','unsigned'} or not u:raise ValueError('Invalid bounds builtin')
        n=node['name']
        if n=='threadIdx':return 0,block-1
        if n=='blockIdx':return 0,grid-1
        if n=='blockDim':return block,block
        if n=='gridDim':return grid,grid
        raise ValueError('Unknown bounds builtin')
    if op=='cast':
        if set(node)!={'op','value','unsigned'}:raise ValueError('Invalid bounds cast')
        lo,hi=child(node['value'])
        if lo==hi:n=_bits(lo,u);return n,n
        if u:
            if lo>=0:return lo,hi
            if hi<0:return lo+(1<<32),hi+(1<<32)
        else:
            if -(1<<31)<=lo<=hi<1<<31:return lo,hi
            if lo>=1<<31:return lo-(1<<32),hi-(1<<32)
        return limits
    if op=='wide-add':
        if not u or set(node)!={'op','args','unsigned'} or not isinstance(node['args'],list) or len(node['args'])!=2:raise ValueError('Invalid wide address expression')
        a,b=map(child,node['args'])
        if a[0]<0 or b[0]<0 or a[1]+b[1]>=1<<62:raise ValueError('Wide address sum exceeds symbolic byte-address capacity')
        return a[0]+b[0],a[1]+b[1]
    if op=='ptr-add':
        if set(node)!={'op','args','unsigned'} or not isinstance(node['args'],list) or len(node['args'])!=2:raise ValueError('Invalid pointer sum expression')
        a,b=map(child,node['args']);lo,hi=a[0]+b[0],a[1]+b[1]
        if lo<-(1<<61) or hi>=1<<61:raise ValueError('Pointer sum exceeds symbolic byte-address capacity')
        return lo,hi
    if op not in OPS or set(node)!={'op','args','unsigned'} or not isinstance(node['args'],list) or len(node['args'])!=2:raise ValueError('Invalid bounds arithmetic')
    a,b=map(child,node['args']);al,ah=a;bl,bh=b
    if al==ah and bl==bh:
        x,y=al,bl
        if op=='add':n=x+y
        elif op=='sub':n=x-y
        elif op=='mul':n=x*y
        elif op=='and':n=x&y
        elif op=='or':n=x|y
        elif op=='xor':n=x^y
        else:
            if not 0<=y<32:raise ValueError('Bounds shift count must be0..31')
            n=x<<y if op=='shl' else (x&0xffffffff)>>y if op=='lshr' else _bits(x,False)>>y
        n=_bits(n,u);return n,n
    if op=='and':
        masks=[x for x,y in (a,b) if x==y and 0<=x<1<<31]
        if masks:return 0,min(masks)
        return limits
    if op=='add':lo,hi=al+bl,ah+bh
    elif op=='sub':lo,hi=al-bh,ah-bl
    elif op=='mul':
        products=[x*y for x in a for y in b];lo,hi=min(products),max(products)
    elif op in ('shl','lshr','ashr'):
        if bl!=bh or not 0<=bl<32:raise ValueError('Cannot prove bounds for variable shift')
        if op=='shl':lo,hi=al<<bl,ah<<bl
        elif op=='lshr' and al>=0:lo,hi=al>>bl,ah>>bl
        elif op=='ashr' and al>=-(1<<31) and ah<1<<31:lo,hi=al>>bl,ah>>bl
        else:return limits
    else:return limits
    return (lo,hi) if limits[0]<=lo<=hi<=limits[1] else limits
def _same(a,b,args,grid,block):
    if a==b:return True
    def unwrap(n):
        while n.get('op')=='cast':n=n['value']
        return n
    if unwrap(a)!=unwrap(b):return False
    # Reinterpreting a known nonnegative small index preserves its value.
    x=interval(a,args,grid,block);y=interval(b,args,grid,block)
    return x==y and 0<=x[0]<=x[1]<1<<31
def access_interval(access,args,grid,block):
    if not isinstance(access,dict) or set(access)!={'kind','index','guards'} or access['kind'] not in ('read','write','atomic') or not isinstance(access['guards'],list) or len(access['guards'])>64:raise ValueError('Invalid atomic access certificate')
    lo,hi=interval(access['index'],args,grid,block)
    prepared=[]
    for g in access['guards']:
        if not isinstance(g,dict) or set(g)!={'op','a','b','unsigned'} or g['op'] not in COMPARE or type(g['unsigned']) is not bool:raise ValueError('Invalid bounds guard')
        a=interval(cast(g['a'],g['unsigned']),args,grid,block);b=interval(cast(g['b'],g['unsigned']),args,grid,block)
        prepared.append((g,a,b))
    for g,a,b in prepared:
        op=g['op']
        impossible=(op=='<' and a[0]>=b[1]) or (op=='<=' and a[0]>b[1]) or (op=='>' and a[1]<=b[0]) or (op=='>=' and a[1]<b[0]) or (op=='==' and (a[1]<b[0] or b[1]<a[0])) or (op=='!=' and a[0]==a[1]==b[0]==b[1])
        if impossible:return None
        if _same(access['index'],g['a'],args,grid,block):
            if op=='<':hi=min(hi,b[1]-1)
            elif op=='<=':hi=min(hi,b[1])
            elif op=='>':lo=max(lo,b[0]+1)
            elif op=='>=':lo=max(lo,b[0])
            elif op=='==':lo,hi=max(lo,b[0]),min(hi,b[1])
        if _same(access['index'],g['b'],args,grid,block):
            if op=='<':lo=max(lo,a[0]+1)
            elif op=='<=':lo=max(lo,a[0])
            elif op=='>':hi=min(hi,a[1]-1)
            elif op=='>=':hi=min(hi,a[1])
            elif op=='==':lo,hi=max(lo,a[0]),min(hi,a[1])
    return None if lo>hi else (lo,hi)
def verify_parameter(parameter,pointer,available_bytes,args,grid,block,available_before_bytes=0):
    accesses=parameter.get('access_bounds')
    if not isinstance(accesses,list) or not accesses or len(accesses)>512:raise ValueError('Atomic pointer requires complete access certificates')
    kinds=set();read=[];write=[]
    for access in accesses:
        span=access_interval(access,args,grid,block);kind=access['kind'];kinds|={'read','write'} if kind=='atomic' else {kind}
        if span is None:continue
        lo,hi=span
        if lo*4 < -available_before_bytes or (hi+1)*4>available_bytes:raise ValueError('Atomic source access exceeds logical allocation: '+parameter.get('name','pointer'))
        bounds=[pointer//4+lo,pointer//4+hi+1]
        if kind in ('read','atomic'):read.append(bounds)
        if kind in ('write','atomic'):write.append(bounds)
    role='readwrite' if kinds=={'read','write'} else next(iter(kinds))
    if parameter.get('access')!=role:raise ValueError('Atomic pointer role/certificate differs')
    return read,write
