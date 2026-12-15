from pathlib import Path
import json,subprocess,sys
r=Path(__file__).resolve().parent;split=sys.argv[1];gpu=sys.argv[2];plan=r/'out/size15_review_20261102'
rows=[e for e in json.loads((plan/'plan.json').read_text())['episodes'] if e['split']==split]
if len(sys.argv)>3:rows=[e for e in rows if e['episode_id']==int(sys.argv[3])];base=r/split/'review_size15';base.mkdir(exist_ok=True);status=[]
for row in rows:
 idx=row['episode_id'];existing=sorted(base.glob(f'episode_{idx:03d}_attempt_*/result.json'));passed=None
 for p in existing:
  report=json.loads(p.read_text())
  if report.get('physical_sorting_verified') and report.get('episode_bundle',{}).get('passed'):passed=p.parent
 if not passed:
  attempt=len(existing)+1;out=base/f'episode_{idx:03d}_attempt_{attempt:03d}';log=base/(out.name+'.log')
  cmd=['/data0/ouziyi/miniconda3/envs/RoboDojo/bin/python','-u',str(r/'collect_sorting_demo.py'),'--run','--gpu',gpu,'--scene',row['scene'],'--franka-config',str(plan/'franka_frozen.yml'),'--seed',str(row['seed']),'--episode-id',str(idx),'--out',str(out)]
  print('START',split,idx,flush=True)
  with log.open('w') as f:rc=subprocess.run(cmd,cwd=r,stdout=f,stderr=subprocess.STDOUT).returncode
  report=json.loads((out/'result.json').read_text());ok=rc==0 and report.get('physical_sorting_verified') and report.get('episode_bundle',{}).get('passed') and report.get('clutter_validation',{}).get('passed')
  if not ok:
   print('FAILED',idx,report.get('error'),flush=True);sys.exit(1)
  passed=out
 link=base/f'episode_{idx:03d}'
 if not link.exists():link.symlink_to(passed.name,target_is_directory=True)
 status.append({'episode_id':idx,'passed':True,'out':str(link)});(base/'status.json').write_text(json.dumps(status,indent=2));print('PASS',idx,flush=True)
