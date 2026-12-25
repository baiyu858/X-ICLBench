import sys,json,pathlib,time
sys.path.insert(0,'/root/autodl-tmp/ljx-f');from nas_sim_readonly import ReadOnlySFTP
B=pathlib.Path(__file__).resolve().parents[1];out={}
with ReadOnlySFTP(root='/',connect_timeout=30) as s:
 for p in ['/nas/ouziyi/simulation_environment_20261111','/nas/ouziyi/RoboDojo','/nas/ouziyi/RoboDojo/robodojo/task_packages','/nas/ouziyi/RoboDojo/robodojo/task_packages/T14_fasten_screws','/nas/ouziyi/simulation_environment_20261111/robodojo/task_packages/T14_fasten_screws']:
  try:out[p]=s.list(p,200)
  except Exception as e:out[p]={'error':str(e)}
  (B/'reports/implementation_probe.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
