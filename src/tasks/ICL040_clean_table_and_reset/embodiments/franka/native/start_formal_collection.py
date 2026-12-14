"""One newly authorized recording; success-only formal admission, no demo relabeling."""
import datetime,json,os,pathlib,subprocess,traceback
ROOT=pathlib.Path('/root/autodl-fs/kangning/icl040_clean_table_and_reset_20261109')
PLAN=ROOT/'project/ICL040_clean_table_and_reset/human_reference/episode_plan.json'
if not PLAN.exists() or json.loads(PLAN.read_text()).get('status')!='ready_for_collection':
    raise SystemExit('PAUSED: human-reference episode plan requires rendered appearance/physics validation before collection')
SELECTED=json.loads(PLAN.read_text())['entries'][0]
BATCH=ROOT/'formal_human_reference_20261111'
OUT=BATCH/'recordings'/'episode_000'
def write(path,value):
 p=path.with_suffix(path.suffix+'.tmp');p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');p.replace(path)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
status=dict(status='preflight',formal_collection_authorized=True,authorization='User: 那开始采集',authorization_date='2026-11-11 Asia/Shanghai',accepted_episodes=0,target_episodes=None,quantity_status='awaiting_user_preference',episode_directory=str(OUT),server_ssh_port=25504,gpu=0,scene=SELECTED['scene'],started_at=now(),historical_demos_relabelled=False)
BATCH.mkdir(parents=True,exist_ok=True);(BATCH/'recordings').mkdir(exist_ok=True)
write(BATCH/'status.json',status)
try:
 import shutil
 if shutil.disk_usage(BATCH).free<12*1024**3:raise RuntimeError('Less than 12 GiB free for first recording/export')
 rss=0;users={}
 for p in pathlib.Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:
   stat={line.split(':',1)[0]:line.split(':',1)[1].strip() for line in (p/'status').read_text().splitlines() if ':' in line}
   uid=int(stat['Uid'].split()[0]);size=int(stat.get('VmRSS','0 kB').split()[0])*1024;users[uid]=users.get(uid,0)+size
  except (OSError,ValueError,KeyError):continue
 import pwd
 try:kuid=pwd.getpwnam('kangning').pw_uid;kangning_rss=users.get(kuid,0)
 except KeyError:kuid=None;kangning_rss=0
 mem={line.split(':')[0]:int(line.split()[1])*1024 for line in pathlib.Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')}
 cg=pathlib.Path('/sys/fs/cgroup');used=int((cg/'memory.current').read_text());limit=(cg/'memory.max').read_text().strip();remaining=None if limit=='max' else int(limit)-used
 gpu=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip()
 measured=dict(kangning_uid=kuid,kangning_rss_bytes=kangning_rss,launch_uid=os.getuid(),launch_uid_rss_bytes=users.get(os.getuid(),0),host_available_bytes=mem['MemAvailable'],cgroup_remaining_bytes=remaining,gpu_free_mib=int(gpu),account_rss_cap_gib=None,scope='new server port 25504; 85 GiB cap applies only to 5880196kn')
 write(BATCH/'resource_preflight.json',measured)
 if mem['MemAvailable']<48*1024**3 or remaining is not None and remaining<24*1024**3 or int(gpu)<24576:raise RuntimeError('Insufficient actual host/container/GPU memory: '+str(measured))
 env=os.environ.copy();env.pop('FRANKA_FROZEN_CONFIG',None);env['ICL040_CACHE_ROOT']=str(ROOT/'formal_cache_25504');env['PYTHONDONTWRITEBYTECODE']='1'
 command=['/root/miniconda3/bin/python',str(ROOT/'project/resource-run-newservers'),'--gpu','0','--reserve-ram-gib','20','--max-user-rss-gib','0','--min-gpu-free-mib','24576','--',str(ROOT/'python_runtime.sh'),'-u','collect_icl040_demo.py','--run','--formal-collection','--scene',SELECTED['scene'],'--seed',str(SELECTED['seed']),'--episode-id','0','--icl053-config','configs/runtime_scene_base.yml','--out',str(OUT),'--gpu','0','--graphics-gpu','0','--min-free-gib','12','--max-seconds','220']
 status.update(status='collecting',command=command,resources=measured);write(BATCH/'status.json',status)
 with (BATCH/'episode_000.log').open('w') as log:rc=subprocess.call(command,env=env,stdout=log,stderr=subprocess.STDOUT)
 result=json.loads((OUT/'result.json').read_text()) if (OUT/'result.json').exists() else {}
 accepted=rc==0 and result.get('accepted_into_formal_dataset') is True and result.get('episode_bundle',{}).get('passed') is True
 status.update(status='first_episode_accepted' if accepted else 'first_episode_failed',accepted_episodes=int(accepted),exit_code=rc,result_path=str(OUT/'result.json'),finished_at=now(),continuation='Await target quantity and validate a frozen varied batch plan; no duplicate fixed-layout bulk recording')
 if accepted:write(BATCH/'accepted_episodes.json',[dict(episode_id=0,source=str(OUT),bundle=result['episode_bundle']['directory'],simulation_seconds=result.get('simulation_seconds'),batch_quota_counted=False)])
except Exception:
 status.update(status='blocked_or_failed',error=traceback.format_exc(),finished_at=now())
write(BATCH/'status.json',status)
