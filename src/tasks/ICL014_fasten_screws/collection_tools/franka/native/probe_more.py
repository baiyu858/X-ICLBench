import sys,json,pathlib
sys.path.insert(0,'/root/autodl-tmp/ljx-f');from nas_sim_readonly import ReadOnlySFTP
B=pathlib.Path(__file__).resolve().parents[1];out={}
with ReadOnlySFTP(root='/',connect_timeout=30) as s:
 for p in ['/nas/ouziyi/datasets/sim/ICL014_fasten_screws','/nas/ouziyi/datasets/sim/ICL014_fasten_screws/hard/episode_000','/nas/ouziyi/RoboDojo/yujunhan_archive','/nas/ouziyi/scripts','/data0','/home/ouziyi','/nas/ouziyi/RoboDojo/task/RoboDojo/tasks/fasten_screws.py']:
  try:out[p]=s.list(p,150)
  except Exception as e:out[p]={'error':str(e)}
  (B/'reports/more_probe.json').write_text(json.dumps(out,indent=2));print(p,([x['name'] for x in out[p]['entries']] if 'entries' in out[p] else out[p]),flush=True)
