#!/usr/bin/env python3
"""Validate a runtime launch, protect allocations/guards, and execute real RTL."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

def native_path(value):
    if os.name=='nt' and re.match(r'^/mnt/[a-z]/',value):value=value[5].upper()+':/'+value[7:]
    return Path(value)

def prepare_runtime(path,build,prepare):
    request=json.loads(path.read_text(encoding='utf-8'));module=json.loads(native_path(request['module']).read_text(encoding='utf-8'))
    if module.get('format')!='warp32-cuda-module-v1':raise ValueError('Invalid CUDA module')
    if __package__:from .memory_mode import memory_configuration,ELASTIC
    else:from memory_mode import memory_configuration,ELASTIC
    memory_config=memory_configuration(module)
    if __package__:from .fp_mode import fp_configuration,NONE
    else:from fp_mode import fp_configuration,NONE
    fp_config=fp_configuration(module)
    if __package__:from .simt_mode import simt_configuration
    else:from simt_mode import simt_configuration
    simt_config=simt_configuration(module)
    if __package__:from .shuffle_mode import shuffle_configuration,validate_shuffle_binding
    else:from shuffle_mode import shuffle_configuration,validate_shuffle_binding
    shuffle_config=shuffle_configuration(module)
    if 'kernel_abi' in module:validate_shuffle_binding(module,module['kernel_abi'])
    for key,value in shuffle_config.items():
        if key in request and (type(request[key]) is not str or request[key]!=value):raise ValueError('Runtime request/module '+key+' differs')
    if shuffle_config['shuffle_mode']!='none':
        if __package__:from .triton_reduce_frontend import validate_reduction_module
        else:from triton_reduce_frontend import validate_reduction_module
        validate_reduction_module(module)
        if any(request.get(k)!=v for k,v in shuffle_config.items()):raise ValueError('Triton reduction request requires explicit matching shuffle contract')
    if __package__:from .atomic_mode import atomic_configuration,atomic_image_configuration,GLOBAL_ADD
    else:from atomic_mode import atomic_configuration,atomic_image_configuration,GLOBAL_ADD
    atomic_config=atomic_image_configuration(module,require_explicit=True)
    atomic=atomic_config['atomic_mode']
    if 'atomic_mode' in request and request['atomic_mode']!=atomic:raise ValueError('Runtime request/module atomic_mode differs')
    if 'atomic_encoding' in request and request['atomic_encoding']!=atomic_config.get('atomic_encoding','none'):raise ValueError('Runtime request/module atomic_encoding differs')
    atomic_contracts={'clang-ast-i32-v1':'index-interval-v1','clang-ast-i32-v2':'index-interval-v3','ptx-i32-v1':'index-interval-v2','triton-tensor-i32-v1':'index-interval-v3'}
    if atomic==GLOBAL_ADD and (module.get('atomic_source') not in atomic_contracts or module.get('bounds_contract')!=atomic_contracts[module['atomic_source']]):
        raise ValueError('Atomic CUDA runtime requires a checked source and matching index-interval bounds contract')
    for key in ('memory_mode','memory_backend','memory_seed'):
        if key in request and (type(request[key]) is not type(memory_config[key]) or request[key]!=memory_config[key]):
            raise ValueError('Runtime request/module memory configuration differs: '+key)
    if 'memory_slots' in request:
        requested=memory_configuration({**module,'memory_slots':request['memory_slots']})
        if requested['memory_slots']!=memory_config.get('memory_slots',1):raise ValueError('Runtime request/module memory configuration differs: memory_slots')
    if 'fp_mode' in request and request['fp_mode']!=fp_config['fp_mode']:
        raise ValueError('Runtime request/module fp_mode differs')
    if 'simt_mode' in request and request['simt_mode']!=simt_config['simt_mode']:
        raise ValueError('Runtime request/module simt_mode differs')
    program=native_path(module['program_hex']).resolve()
    if hashlib.sha256(program.read_bytes()).hexdigest()!=module['program_sha256']:raise ValueError('CUDA module image hash changed')
    if atomic==GLOBAL_ADD and module.get('source_language')=='triton' and module.get('atomic_source')!='triton-tensor-i32-v1':raise ValueError('Triton atomic module requires checked TTIR source')
    if atomic==GLOBAL_ADD and module.get('atomic_source')=='triton-tensor-i32-v1':
        if __package__:from .triton_atomic_ordering import validate_ordering
        else:from triton_atomic_ordering import validate_ordering
        ordering=validate_ordering(module,program)
        if 'atomic_ordering' in request and request['atomic_ordering']!=ordering['contract']:raise ValueError('Runtime request/module atomic ordering differs')
    elif 'atomic_ordering' in request:raise ValueError('Requested atomic ordering is outside the source contract')
    words=module['data_words'];scratch=module['scratch'];base=scratch['base_word'];size=scratch['word_count']
    if __package__:from .kernel_layout import multiwarp_layout
    else:from kernel_layout import multiwarp_layout
    warps=module.get('warps',1)
    multiwarp_layout(warps,words,base,size)
    multiwarp_layout(request.get('warps',warps),words,base,size)
    if request.get('warps',warps)!=warps:raise ValueError('Runtime request/module warp configuration differs')
    quantum=module.get('issue_quantum',1);requested_quantum=request.get('issue_quantum',quantum)
    if type(quantum) is not int or not 1<=quantum<=256 or type(requested_quantum) is not int or requested_quantum!=quantum:
        raise ValueError('Invalid or mismatched runtime issue quantum')
    if warps==1 and quantum!=1:raise ValueError('Runtime issue quantum requires multiple shared-core slots')
    block_dim=module.get('block_dim',32)
    if type(block_dim) is not int or block_dim not in (32,64) or type(request.get('block_dim',32)) is not int or request.get('block_dim',32)!=block_dim:
        raise ValueError('Runtime request/module block dimension differs')
    if block_dim==64 and (warps<2 or type(module.get('shared_words')) is not int):raise ValueError('Cooperative runtime requires paired slots and shared allocation')
    if not size or base%32 or size%32 or base+size>words:raise ValueError('CUDA runtime requires reserved scratch')
    allocations=request.get('allocations');arguments=request.get('arguments');parameters=module['parameters']
    if not isinstance(allocations,list) or not isinstance(arguments,list) or len(arguments)!=len(parameters):raise ValueError('Invalid runtime argument list')
    if atomic==GLOBAL_ADD:
        signature=module.get('kernel_abi',{})
        entry=module.get('mangled_name') if module['atomic_source']=='ptx-i32-v1' else module.get('kernel')
        if not entry or signature.get('entry')!=entry or signature.get('abi')!=('warp32-kernel-v3' if block_dim==64 else 'warp32-kernel-v2') or signature.get('pointer_bits')!=32 or signature.get('pointer_unit')!='byte' or signature.get('atomic_mode')!=GLOBAL_ADD or signature.get('memory_mode')!='elastic-v1':raise ValueError('Atomic module/compiler kernel ABI binding differs')
        recorded=signature.get('arguments')
        if not isinstance(recorded,list) or len(recorded)!=len(parameters) or any(p.get('kind')!=q.get('kind') or q.get('slot')!=i for i,(p,q) in enumerate(zip(parameters,recorded))):raise ValueError('Atomic runtime parameter types differ from compiled kernel ABI')
        if type(request.get('grid_dim')) is not int or not 1<=request['grid_dim']<=32768:raise ValueError('Invalid atomic runtime grid')
        if any(type(v) is not int or not 0<=v<1<<32 for v in arguments):raise ValueError('Invalid atomic argument bits')
        if module.get('matrix') is not None:raise ValueError('Atomic source does not accept matrix runtime metadata')
    if module.get('matrix') is not None and module['matrix'].get('grid_policy')!='output-tiles' and request.get('grid_dim')!=1:raise ValueError('Matrix runtime requires a single program')
    occupied=[]
    for a in allocations:
        start,count,n=a.get('base_word'),a.get('storage_words'),a.get('size_bytes')
        if any(type(x) is not int for x in (start,count,n)) or start<32 or start%32 or count<=0 or count%32 or n<=0 or n%4 or n>count*4 or start+count>base:
            raise ValueError('Invalid runtime allocation')
        if any(start<e and b<start+count for b,e in occupied):raise ValueError('Overlapping runtime allocations')
        occupied.append((start,start+count))
    roles={};packed=[];read_ranges=[];write_ranges=[];bounds_proofs=[]
    for value,p in zip(arguments,parameters):
        if type(value) is not int or not 0<=value<1<<32:raise ValueError('Invalid 32-bit runtime argument')
        if p['kind']=='i32':
            if not p.get('min_value',0)<=value<=p.get('max_value',(1<<32)-1):raise ValueError('Matrix loop rounds are outside compiled capacity')
            packed.append({'kind':'i32','value':value});continue
        if value%4:raise ValueError('Misaligned runtime pointer')
        found=[i for i,a in enumerate(allocations) if a['base_word']*4<=value<a['base_word']*4+a['size_bytes']]
        if len(found)!=1:raise ValueError('Pointer does not refer to a live allocation')
        index=found[0];a=allocations[index];access=p['access']
        if access not in ('read','write','readwrite') or (access=='readwrite' and atomic!=GLOBAL_ADD):raise ValueError('Invalid runtime pointer role')
        if index in roles and roles[index]!=access:raise ValueError('Read/write pointer aliasing is outside the CUDA subset')
        roles[index]=access;offset=value-a['base_word']*4
        required=p.get('required_bytes',0)+(request['grid_dim']-1)*p.get('program_stride_bytes',0)
        if a['size_bytes']-offset<required:raise ValueError('Matrix pointer logical bounds are smaller than the required tile/program grid')
        packed.append({'kind':'pointer','region':'allocation'+str(index),'offset_bytes':offset,'element_count':(a['size_bytes']-offset)//4,'access':access})
        if atomic==GLOBAL_ADD:
            if __package__:from .cuda_atomic_bounds import verify_parameter
            else:from cuda_atomic_bounds import verify_parameter
            reads,writes=verify_parameter(p,value,a['size_bytes']-offset,arguments,request['grid_dim'],block_dim,offset)
            read_ranges.extend(reads);write_ranges.extend(writes)
            bounds_proofs.append(dict(parameter=p['name'],role=access,pointer=value,available_bytes=a['size_bytes']-offset,reads=reads,writes=writes))
        elif offset<a['size_bytes']:
            (read_ranges if access=='read' else write_ranges).append([value//4,a['base_word']+a['size_bytes']//4])
    memory_path=native_path(request['memory_hex']);lines=memory_path.read_text().splitlines()
    if len(lines)!=words or any(not re.fullmatch('[0-9a-fA-F]{8}',line) for line in lines):raise ValueError('Invalid runtime RAM image')
    memory=[int(line,16) for line in lines];regions=[];check=[1]*words
    for i,a in enumerate(allocations):
        role=roles.get(i,'read');image=build/('allocation'+str(i)+'.hex');begin=a['base_word'];end=begin+a['storage_words']
        image.write_text('\n'.join(lines[begin:end])+'\n')
        region={'name':'allocation'+str(i),'kind':'input' if role=='read' else 'output','base_word':begin,'word_count':a['storage_words'],
                'init_hex' if role=='read' else 'expected_hex':str(image)};regions.append(region)
        if role=='readwrite':region['init_hex']=str(image)
        if role in ('write','readwrite'):check[begin:begin+a['size_bytes']//4]=[0]*(a['size_bytes']//4)
    if not any(r['kind']=='output' for r in regions):raise ValueError('Runtime kernel requires a writable output allocation')
    regions.append({'name':'scratch','kind':'scratch','base_word':base,'word_count':size});check[base:base+size]=[0]*size
    manifest={'abi':'warp32-kernel-v3' if block_dim==64 else 'warp32-kernel-v2','lanes':32,'word_bits':32,'entry_pc':0,'instruction_words':module['instruction_words'],'data_words':words,'warps':warps,'issue_quantum':quantum,
              'timeout_cycles':100000,'program_hex':str(program),'launch':{'grid_dim':request['grid_dim'],'block_dim':block_dim,'arguments':packed},
              'regions':regions,'expected_lane_memory':{'read_ranges':read_ranges+[[base,base+size]],'write_ranges':write_ranges+[[base,base+size]]}}
    if block_dim==64:manifest['shared_words']=module['shared_words']
    if memory_config['memory_mode']==ELASTIC:manifest.update(memory_config)
    if fp_config['fp_mode']!=NONE:manifest.update(fp_config)
    if simt_config['simt_mode']!=NONE:manifest.update(simt_config)
    if shuffle_config['shuffle_mode']!=NONE:manifest.update(shuffle_config)
    if atomic==GLOBAL_ADD:
        manifest.update(atomic_config)
        (build/'runtime-bounds.json').write_text(json.dumps(dict(status='PASS',contract=module['bounds_contract'],parameters=bounds_proofs,read_ranges=read_ranges,write_ranges=write_ranges),indent=2)+'\n')
    manifest_path=build/'runtime-manifest.json';manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    configuration=prepare(manifest_path,build)
    # Runtime knows protected bytes, not kernel results. Host .cu code checks the outputs.
    for name,values in (('initial',memory),('expected',memory),('check_mask',check),('output_mask',[0]*words)):
        (build/(name+'.hex')).write_text(''.join(f'{v:08x}\n' for v in values))
    configuration.update(runtime_mode=1,validation='runtime-protected-memory',module=str(program),allocations=allocations)
    return configuration

def windows_path(path):
    result=subprocess.run(['wslpath','-a','-w',str(path)],capture_output=True,text=True,check=True);return result.stdout.strip()

def main():
    if len(sys.argv)!=2:raise ValueError('Expected runtime request path')
    request=Path(sys.argv[1]).resolve();directory=request.parent;rtl=directory/'rtl'
    module=json.loads(Path(json.loads(request.read_text())['module']).read_text())
    if os.name=='nt':raise ValueError('Use run_compiled_kernel --runtime-request on Windows')
    winpython=module['windows_python'];match=re.fullmatch(r'([A-Za-z]):[\\/](.*)',winpython)
    if not match:raise ValueError('Runtime bridge requires an absolute Windows Python path')
    executable='/mnt/'+match[1].lower()+'/'+match[2].replace('\\','/')
    project=Path(__file__).resolve().parents[1]
    command=[executable,windows_path(project/'tools/run_compiled_kernel.py'),'--runtime-request',windows_path(request),
             '--build-dir',windows_path(rtl),'--iverilog-bin',module['iverilog_bin']]
    result=subprocess.run(command,capture_output=True,text=True)
    (directory/'bridge.log').write_text(result.stdout+result.stderr)
    if result.returncode:
        print('Warp32 RTL launch failed; '+str(directory/'bridge.log'),file=sys.stderr);return 1
    report=json.loads((rtl/'report.json').read_text())
    print(f'RTL PASS blocks={len(report["blocks"])} cycles={report["cycles"]} lane_reads={report["lane_memory"]["user_reads"]} lane_writes={report["lane_memory"]["user_writes"]}',flush=True)
    return 0

if __name__=='__main__':
    try:sys.exit(main())
    except (ValueError,OSError,subprocess.SubprocessError) as error:
        print('Warp32 CUDA bridge: '+str(error),file=sys.stderr);sys.exit(1)
