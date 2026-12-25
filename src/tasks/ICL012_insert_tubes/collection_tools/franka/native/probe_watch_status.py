"""Read-only progress summary for the current serial motor qualification."""
import json
from pathlib import Path
root=Path(__file__).resolve().parent.parent
request=json.loads((root/'runtime/repair_probe_request.json').read_text())
path=root/'reports/repair_probes'/request['case'].replace('/','_')/(request['name']+'.json')
if path.exists():
 report=json.loads(path.read_text())
 print(json.dumps({'done':True,**{key:report.get(key) for key in ('source','name','passed','error','frames','duration_s','metrics','checks')},'pickup_choices':report['report'].get('pickup_choices'),'last_rejection':report['report'].get('last_straight_rejection')}))
else:print(json.dumps({'done':False,'source':request['case'],'heartbeat':json.loads((root/'runtime/heartbeat.json').read_text())}))
