"""Apply source spatial certificates to direct manifests before LLVM/RTL launch."""
import json
from pathlib import Path
if __package__:
    from .kernel_layout import validate_layout
    from .launch_abi import validate_launch,ABI_V2,ABI_V3
    from .cuda_atomic_bounds import verify_parameter
else:
    from kernel_layout import validate_layout
    from launch_abi import validate_launch,ABI_V2,ABI_V3
    from cuda_atomic_bounds import verify_parameter

def validate_atomic_manifest(metadata,path,data_words):
    manifest=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    contracts={'clang-ast-i32-v1':'index-interval-v1','clang-ast-i32-v2':'index-interval-v3','ptx-i32-v1':'index-interval-v2','triton-tensor-i32-v1':'index-interval-v3'}
    if metadata.get('atomic_source') not in contracts or metadata.get('bounds_contract')!=contracts[metadata['atomic_source']]:raise ValueError('Direct atomic launch requires a checked source/bounds contract')
    if metadata.get('atomic_source')=='triton-tensor-i32-v1':
        if __package__:from .triton_atomic_ordering import validate_ordering
        else:from triton_atomic_ordering import validate_ordering
        validate_ordering(metadata)
    if manifest.get('data_words')!=data_words:raise ValueError('Atomic manifest/compiler data layout differs')
    validate_layout(manifest.get('regions'),data_words)
    if manifest.get('atomic_mode')!='global-add-v1' or manifest.get('memory_mode')!='elastic-v1':raise ValueError('Atomic manifest requires matching global-add-v1/elastic-v1 modes')
    block=metadata.get('block_dim',32);abi=ABI_V3 if block==64 else ABI_V2
    if manifest.get('abi')!=abi:raise ValueError('Atomic source/manifest ABI differs')
    launch=validate_launch(manifest);parameters=metadata['parameters'];arguments=manifest['launch']['arguments']
    if launch['block_dim']!=block or len(arguments)!=len(parameters):raise ValueError('Atomic source/manifest argument geometry differs')
    regions={r['name']:r for r in manifest['regions']};roles={};proofs=[]
    for slot,(parameter,arg) in enumerate(zip(parameters,arguments)):
        if parameter['kind']!=arg['kind']:raise ValueError('Atomic source/manifest parameter types differ')
        if arg['kind']=='i32':continue
        role=parameter['access'];name=arg['region']
        if role!=arg['access']:raise ValueError('Atomic source/manifest pointer role differs')
        if name in roles and roles[name]!=role:raise ValueError('Conflicting atomic source pointer alias roles')
        roles[name]=role
        reads,writes=verify_parameter(parameter,launch['arguments'][slot],arg['element_count']*4,launch['arguments'],launch['grid_dim'],block,arg['offset_bytes'])
        proofs.append(dict(parameter=parameter['name'],role=role,logical_elements=arg['element_count'],region=name,reads=reads,writes=writes))
    return dict(status='PASS',manifest=str(Path(path).resolve()),contract=metadata['bounds_contract'],parameters=proofs)
