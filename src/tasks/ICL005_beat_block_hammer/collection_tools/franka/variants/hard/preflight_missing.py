import json,os,subprocess,time
from pathlib import Path
from audit_existing import T,save
plan=json.loads((T/'configs/plan.json').read_text());rows=[]
for item in plan['entries']:
 n=item['episode_id'];out=T/'runtime/preflights'/f'hard{n:03d}'
 if not out.exists():
  log=T/'logs'/f'preflight_hard{n:03d}.log'
  with log.open('w') as f:p=subprocess.run(['/root/autodl-fs/ouziyi/isaac51/bin/python',str(T/'code/run_icl005.py'),'--plan',str(T/'configs/plan.json'),'--case',f'hard:{n:03d}','--preflight','--out',str(out)],stdout=f,stderr=subprocess.STDOUT,timeout=180)
 result=out/'result.json';d=json.loads(result.read_text()) if result.exists() else {}
 rows.append(dict(episode_id=n,passed=d.get('status')=='preflight_passed',strategy=d.get('task_strategy'),error=(T/'logs'/f'preflight_hard{n:03d}.log').read_text()[-1500:] if d.get('status')!='preflight_passed' else None))
 save(T/'reports/missing_preflight.json',dict(passed=all(r['passed'] for r in rows),checked=len(rows),rows=rows));print(n,rows[-1]['passed'],flush=True)
