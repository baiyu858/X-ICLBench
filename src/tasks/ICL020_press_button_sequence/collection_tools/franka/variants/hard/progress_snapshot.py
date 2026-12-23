import json,time,os
from pathlib import Path
T=Path(__file__).resolve().parents[1];p=json.loads((T/'reports/batch_progress.json').read_text());o={k:p.get(k) for k in ['stage','source','newly_delivered','missing','error']};a=Path(p.get('attempt',''))
if (a/'result.json').is_file():
 r=json.loads((a/'result.json').read_text());o.update(phase=r.get('current_phase'),events=len(r.get('button_events',[])),frames=r.get('frames'))
o['updated_seconds_ago']=round(time.time()-p['updated_at']);st=os.statvfs(T);o['data_free_GiB']=round(st.f_bavail*st.f_frsize/2**30,2)
print(json.dumps(o))
