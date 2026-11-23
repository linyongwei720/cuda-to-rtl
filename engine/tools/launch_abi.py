"""Kernel v2 launch validation. Device pointers are 32-bit byte addresses."""
ABI_V1='warp32-kernel-v1'
ABI_V2='warp32-kernel-v2'
ABI_V3='warp32-kernel-v3'

def validate_launch(manifest,signature=None):
    if __package__:from .memory_mode import validate_memory_mode,ELASTIC
    else:from memory_mode import validate_memory_mode,ELASTIC
    mode=validate_memory_mode(manifest.get('memory_mode','legacy'))
    required=validate_memory_mode(signature.get('memory_mode','legacy')) if signature else 'legacy'
    if required==ELASTIC and mode!=ELASTIC:raise ValueError('Compiled kernel requires elastic-v1 memory mode')
    if __package__:from .fp_mode import fp_configuration,FP32
    else:from fp_mode import fp_configuration,FP32
    fp=fp_configuration(manifest)['fp_mode']
    required_fp=fp_configuration(signature)['fp_mode'] if signature else 'none'
    if __package__:from .simt_mode import simt_configuration,SIMT
    else:from simt_mode import simt_configuration,SIMT
    simt=simt_configuration(manifest)['simt_mode'];required_simt=simt_configuration(signature)['simt_mode'] if signature else 'none'
    if signature and simt!=required_simt:raise ValueError('Kernel/launch simt_mode differs')
    if required_fp==FP32 and fp!=FP32:raise ValueError('Compiled kernel requires fp32-rne-v1 execution mode')
    if __package__:from .atomic_mode import atomic_configuration,GLOBAL_ADD
    else:from atomic_mode import atomic_configuration,GLOBAL_ADD
    atomic=atomic_configuration(manifest)['atomic_mode']
    if signature and atomic!=atomic_configuration(signature)['atomic_mode']:raise ValueError('Kernel/launch atomic_mode differs')
    if __package__:from .shuffle_mode import shuffle_configuration,validate_shuffle_binding
    else:from shuffle_mode import shuffle_configuration,validate_shuffle_binding
    shuffle_configuration(manifest)
    if signature is not None:validate_shuffle_binding(manifest,signature)
    abi=manifest.get('abi')
    if abi not in (ABI_V1,ABI_V2,ABI_V3):raise ValueError('Unsupported kernel ABI')
    if signature and signature.get('abi')!=abi:raise ValueError('Compiled kernel ABI differs from manifest')
    if abi==ABI_V1:
        if manifest.get('shared_words',0)!=0:raise ValueError('Shared memory requires kernel ABI3')
        if 'launch' in manifest:raise ValueError('kernel v1 does not accept launch parameters')
        return {'grid_dim':1,'block_dim':32,'arguments':[0]*8,'parameter_types':[]}
    launch=manifest.get('launch')
    if not isinstance(launch,dict) or set(launch)-{'grid_dim','block_dim','arguments','length_arg'}:
        raise ValueError('Invalid v2 launch object')
    grid,block=launch.get('grid_dim'),launch.get('block_dim')
    block_size=64 if abi==ABI_V3 else 32
    if type(grid) is not int or not 1<=grid<=32768 or type(block) is not int or block!=block_size:
        raise ValueError(f'Launch requires a one-dimensional grid and block_dim={block_size}')
    if abi==ABI_V3:
        warps=manifest.get('warps');shared=manifest.get('shared_words')
        if type(warps) is not int or warps not in (2,4,8):raise ValueError('ABI3 requires 2/4/8 resident warp slots')
        if type(shared) is not int or not 32<=shared<=4096 or shared%32:raise ValueError('ABI3 shared_words must be aligned in 32..4096')
        if signature and (signature.get('shared_words')!=shared or signature.get('block_dim')!=64):raise ValueError('Compiled cooperative shared/block layout differs from manifest')
    elif manifest.get('shared_words',0)!=0:raise ValueError('Shared memory requires kernel ABI3')
    args=launch.get('arguments')
    if not isinstance(args,list) or len(args)>8:raise ValueError('Launch supports at most 8 arguments')
    if any(not isinstance(a,dict) for a in args):raise ValueError('Invalid launch argument')
    if signature and [a.get('kind') for a in args]!=[a.get('kind') for a in signature.get('arguments',[])]:
        raise ValueError('Launch argument count/types differ from compiled signature')
    regions={r['name']:r for r in manifest['regions']}
    values=[];types=[];extents=[]
    for arg in args:
        if not isinstance(arg,dict):raise ValueError('Invalid launch argument')
        kind=arg.get('kind');types.append(kind)
        if kind=='i32':
            if set(arg)!={'kind','value'} or type(arg['value']) is not int or not -(1<<31)<=arg['value']<1<<32:
                raise ValueError('i32 argument must be a 32-bit integer')
            values.append(arg['value']&0xffffffff)
        elif kind=='pointer':
            if set(arg)!={'kind','region','offset_bytes','element_count','access'}:
                raise ValueError('Pointer argument requires region/offset_bytes/element_count/access')
            if not isinstance(arg['region'],str):raise ValueError('Invalid pointer region')
            region=regions.get(arg['region']);offset=arg['offset_bytes'];count=arg['element_count'];access=arg['access']
            if not region or region['kind']=='scratch' or access not in ('read','write','readwrite'):
                raise ValueError('Invalid pointer region/access or private scratch pointer')
            if access=='readwrite' and (atomic!=GLOBAL_ADD or region['kind']!='output' or 'init_hex' not in region):raise ValueError('readwrite pointer requires initialized output and global-add-v1')
            if (access=='read' and region['kind'] not in ('input','constant')) or (access=='write' and region['kind']!='output'):
                raise ValueError('Pointer access conflicts with region kind')
            if type(offset) is not int or offset<0 or offset%4 or type(count) is not int or count<0 or offset//4+count>region['word_count']:
                raise ValueError('Pointer is misaligned or extent is outside region')
            address=4*region['base_word']+offset
            if address>=1<<32:raise ValueError('Device pointer exceeds 32 bits')
            values.append(address);extents.append(count)
        else:raise ValueError('Unsupported argument kind')
    if 'length_arg' in launch:
        slot=launch['length_arg']
        if type(slot) is not int or not 0<=slot<len(args) or types[slot]!='i32':raise ValueError('Invalid length_arg slot')
        length=values[slot]
        if any(length>n for n in extents):raise ValueError('Length exceeds pointer extent')
        if grid*block_size<length:raise ValueError('Grid does not cover the requested length')
    return {'grid_dim':grid,'block_dim':block_size,'arguments':values+[0]*(8-len(values)),'parameter_types':types}
