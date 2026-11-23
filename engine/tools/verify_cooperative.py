"""Recheck downloaded RAM, waves, hashes and optional full regression evidence."""
import argparse,hashlib,json,re,sys
from pathlib import Path
if __package__:
    from .cooperative_trace import verify_cooperative
    from .triton_matrix_cases import inputs
else:
    from cooperative_trace import verify_cooperative
    from triton_matrix_cases import inputs
ROOT=Path(__file__).resolve().parents[1]


def native(value):
    if sys.platform=='win32' and re.match(r'^/mnt/[a-z]/',str(value)):value=str(value)[5].upper()+':/'+str(value)[7:]
    return Path(value)


def read(path):return json.loads(native(path).read_text(encoding='utf-8-sig'))
def words(path):return [int(line,16) for line in native(path).read_text().splitlines()]
def digest(path):return hashlib.sha256(native(path).read_bytes()).hexdigest()
def require(condition,message):
    if not condition:raise ValueError(message)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cooperative-report',type=Path,required=True)
    p.add_argument('--regression',type=Path);p.add_argument('--output-dir',type=Path,default=ROOT/'build/analysis/cooperative')
    a=p.parse_args(argv);a.output_dir.mkdir(parents=True,exist_ok=True);output=a.output_dir/'verification.json'
    result={'status':'FAIL','cooperative_report':str(a.cooperative_report),'launches':[],'baselines':[]};output.write_text(json.dumps(result))
    try:
        report=read(a.cooperative_report);require(report['status']=='PASS' and len(report['groups'])==10,'Incomplete cooperative acceptance')
        def launch(path,image):
            path=native(path);r=read(path);folder=path.parent
            require(r['status']=='PASS' and r['launch']['block_dim']==64,'Cooperative launch failed')
            require(digest(folder/'program.hex')==image,'Different machine image executed')
            actual=words(folder/'actual.hex');expected=words(folder/'expected.hex');mask=words(folder/'check_mask.hex')
            require(len(actual)==r['data_words']==len(mask)==len(expected),'Truncated RAM')
            require(all(not check or x==y for x,y,check in zip(actual,expected,mask)),'Protected/golden RAM mismatch')
            ownership=verify_cooperative(r,(folder/'simulation.log').read_text(encoding='utf-8'),folder/'kernel.vcd')
            result['launches'].append({'report':str(path),'cycles':r['cycles'],'barriers':ownership['wave']['releases'],
                'shared_returns':ownership['wave']['shared_returns'],'image_sha256':image,'protected_words':sum(mask)})
            return r,actual
        for group in report['groups']:
            g=read(group['report']);require(group['status']==g['status']=='PASS','Failed compiler group');name=group['name'];image=g['program_sha256']
            if name.startswith('llvm'):
                for case in g['cases']:
                    r,actual=launch(case['report'],image)
                    require(actual[256:704]==[(i^32)+1 for i in range(448)],'Independent LLVM exchange golden mismatch')
            elif name.startswith('cooperative_pair') or name.startswith('cooperative_reduce'):
                for path in g['runtime_launches']:
                    r,actual=launch(path,image);base,out,n=r['launch']['arguments'][:3];size=max(n,1)
                    values=[((0x7fffffff+i*0x70000007) if name.startswith('cooperative_reduce') else (0xffffffff+i*7))&0xffffffff for i in range(size)]
                    require(actual[base//4:base//4+size]==values,'CUDA input changed')
                    golden=[0xcafebabe]*size
                    for i in range(n):
                        if name.startswith('cooperative_reduce'):
                            if i%64==0:golden[i]=sum(values[i:min(i+64,n)])&0xffffffff
                        elif i%64<32:golden[i]=(values[i]+(values[i+32] if i+32<n else 0))&0xffffffff
                    require(actual[out//4:out//4+size]==golden,'Independent CUDA output golden mismatch')
            else:
                runtime=read(native(group['report']).parent/'runtime-report.json');zero='zero' in name
                for case in runtime['cases']:
                    av,bv,cv=inputs(case['name']);av+= [max(-128,min(127,x^31)) for x in av];cv += [(v+0x7fffffff)&0xffffffff for v in cv]
                    r,actual=launch(case['report'],image);args=r['launch']['arguments'];d=args[2 if zero else 3]//4
                    golden=[((0 if zero else cv[row*8+col])+sum(av[row*32+k]*bv[col*32+k] for k in range(32)))&0xffffffff for row in range(32) for col in range(8)]
                    require(actual[d:d+256]==golden,'Independent 32-row matrix golden mismatch')
                    bbase=args[1]//4
                    require(sum(e['write']==0 and bbase<=e['address']<bbase+64 for e in r['lane_memory']['events'])==64,'Duplicated global B traffic')
                    require(r['matrix_events']['starts']==2 and r['matrix_events']['mac_cycles']==256,'Matrix did not execute two real tiles')
        require(len(result['launches'])==28,'Wrong cooperative launch count')
        if a.regression:
            full=read(a.regression);require(full['status']=='PASS' and all(s['status']=='PASS' for s in full['stages']),'Incomplete full regression')
            root=native(full['artifact_directory']);old=read(ROOT/'build/analysis/multiwarp/verification.json')
            for baseline in old['baselines']:
                folder=root/baseline['name'];compiled=read(folder/'report.json')
                program=folder/'program.hex' if (folder/'program.hex').exists() else folder/'backend/program.hex'
                require(digest(program)==baseline['sha256']==compiled['program_sha256'],'Compatibility image changed: '+baseline['name'])
                launches=compiled.get('runtime_launches')
                cycle=read(launches[0])['cycles'] if launches else compiled['cases'][0]['cycles']
                require(cycle==baseline['cycles'],'Compatibility cycle changed: '+baseline['name'])
                result['baselines'].append({**baseline,'unchanged':True})
            suites=[read(root/name) for name in ('assembler-report.json','toolchain-tests-report.json')]
            require(all(s['status']=='PASS' and not s['skipped'] and not s['failures'] and not s['errors'] for s in suites),'Missing unit acceptance')
            result.update(run_id=full['run_id'],stages=len(full['stages']),python_tests=sum(s['tests'] for s in suites))
        result['status']='PASS';print(f'PASS: independent cooperative RAM/waves/hashes, {len(result["launches"])} launches')
    except (ValueError,OSError,KeyError,TypeError) as error:result['error']=str(error);print('FAIL:',error,file=sys.stderr)
    output.write_text(json.dumps(result,indent=2)+'\n');return 0 if result['status']=='PASS' else 1


if __name__=='__main__':raise SystemExit(main())
