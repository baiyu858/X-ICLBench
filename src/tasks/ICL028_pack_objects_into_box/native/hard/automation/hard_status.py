from pathlib import Path
import json
R=Path(__file__).resolve().parents[3]
def read(p):
 try:return json.loads(p.read_text())
 except (OSError,ValueError):return {}
s=read(R/'automation/hard_state.json');summary=read(R/'reports/hard_collection_summary.json');pid=s.get('pid')
try:alive=str(R/'automation/hard_collector.py').encode() in Path(f'/proc/{pid}/cmdline').read_bytes()
except OSError:alive=False
rows=[]
for row in s.get('running',[]):
 out=Path(row['output']);progress=read(out/'motion_progress.json') or read(out/'progress.json');rows.append({k:row.get(k) for k in ['slot','seed','gpu','launch_pid','output']}|{'progress':progress,'error':read(out/'result.json').get('error')})
print(json.dumps({'phase':s.get('phase'),'collector_alive':alive,'pid':pid,'counts':s.get('counts',{'clean':75,'hard':0}),'pilot_gate':summary.get('stable_gate'),'workers':rows,'seed_plan_slots':len(read(R/'reports/hard_seed_plan.json').get('plans',{})),'error':read(R/'automation/hard_error.json')},ensure_ascii=False,indent=2))
