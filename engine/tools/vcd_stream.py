"""Bounded-memory integer VCD reader; snapshots follow each falling timestamp."""
from pathlib import Path


def falling_edges(path,signals,*,clock='clk'):
    if clock not in signals:raise ValueError('Clock alias is missing from selected signals')
    ids={};scopes=[];values={};timestamp=0
    with Path(path).open(encoding='ascii') as source:
        for line in source:
            parts=line.split()
            if not parts:continue
            if parts[0]=='$scope':scopes.append(parts[2])
            elif parts[0]=='$upscope':scopes.pop()
            elif parts[0]=='$var':ids['.'.join(scopes+[parts[4]])]=parts[3]
            elif parts[0]=='$enddefinitions':break
        missing=set(signals.values())-set(ids)
        if missing:raise ValueError('Missing VCD signals: '+str(sorted(missing)))
        selected={name:ids[full] for name,full in signals.items()};wanted=set(selected.values());clock_id=selected[clock]
        falling=False
        for line in source:
            line=line.strip()
            if not line:continue
            if line.startswith('#'):
                if falling:yield {'time_ticks':timestamp,**{name:values.get(key) for name,key in selected.items()}}
                timestamp=int(line[1:]);falling=False;continue
            if line[0] in '01xzXZ':value,key=line[0],line[1:]
            elif line[0] in 'bB':
                value,_,key=line[1:].partition(' ');value=value or 'x';key=key.strip()
            else:continue
            if key not in wanted:continue
            if key==clock_id and value=='0' and values.get(key)==1:falling=True
            values[key]=None if any(x in value.lower() for x in 'xz') else int(value,2)
        if falling:yield {'time_ticks':timestamp,**{name:values.get(key) for name,key in selected.items()}}
