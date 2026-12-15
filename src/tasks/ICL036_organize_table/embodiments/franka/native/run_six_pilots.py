from pathlib import Path
import subprocess,json,sys,time
r=Path('/data0/kangning/icl036_pilot196_20261115/runtime/workspace/franka_validation_kn/ICL036_organize_table');split=sys.argv[1];gpu=sys.argv[2]
plan=r/'out/layout50_proposal_20261101';rows=json.loads((plan/'plan.json').read_text())['episodes'];rows=[e for e in rows if e['split']==split][:3]
base=r/split;base.mkdir(exist_ok=True);status=[]
for row in rows:
 idx=row['episode_id'];out=base/f'episode_{idx:03d}_attempt_001';attempt=1
 while out.exists():attempt+=1;out=base/f'episode_{idx:03d}_attempt_{attempt:03d}'
 log=base/(out.name+'.log')
 cmd=['/data0/ouziyi/miniconda3/envs/RoboDojo/bin/python','-u',str(r/'collect_sorting_demo.py'),'--run','--gpu',gpu,'--scene',row['config'],'--franka-config',str(plan/'franka_frozen.yml'),'--seed',str(row['seed']),'--episode-id',str(idx),'--out',str(out)]
 print('START',split,idx,out,flush=True)
 with log.open('w') as f:result=subprocess.run(cmd,cwd=r,stdout=f,stderr=subprocess.STDOUT)
 report=json.loads((out/'result.json').read_text()) if (out/'result.json').exists() else {}
 passed=result.returncode==0 and report.get('physical_sorting_verified') and report.get('camera_validation',{}).get('passed') and report.get('data_validation',{}).get('passed') and report.get('clutter_validation',{}).get('passed')
 status.append({'episode_id':idx,'passed':bool(passed),'exit_code':result.returncode,'out':str(out),'error':report.get('error')});(base/'pilot_status.json').write_text(json.dumps(status,indent=2))
 print('DONE',idx,'passed',bool(passed),flush=True)
 if not passed:sys.exit(1)
