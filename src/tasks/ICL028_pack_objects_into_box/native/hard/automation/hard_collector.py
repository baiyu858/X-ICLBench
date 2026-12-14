"""ICL030 slot-based Hard75 flow, ICL028 physical acceptance/diversity and 60% pilot gate."""
from pathlib import Path
import concurrent.futures as cf,collections,datetime,fcntl,hashlib,json,os,signal,subprocess,sys,time,traceback,shutil
R=Path(__file__).resolve().parents[3];A=R/'automation';sys.path.insert(0,str(R/'tools'))
from launch import acceptance,source_hashes,task_hashes,host_available_gib
from dataset_contract import near_duplicate
from audit_dataset import artifact_receipt,sha256,REQUIRED
from stability_gate import assess
STOP=False

def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def read(p):
 try:return json.loads(p.read_text())
 except (OSError,ValueError):return {}
def save(p,v):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');t.replace(p)
def halt(*_):
 global STOP
 STOP=True

def compatible_source(recorded,current):
 return recorded==current or any(recorded==x.get('task_hashes') for x in read(R/'configs/approved_controller_sources.json').get('approved',[]))

def valid(out,slot,current):
 result=read(out/'result.json');exit_info=read(out/'exit_code.json');h=read(out/'hard_scene.json');height=read(out/'table_height_check.json');m=read(out/'layout_manifest.json');batch=read(R/'configs/hard_batch_plan.json')
 distribution=read(out/'clutter_distribution_check.json')
 if not read(out/'head_fov_check.json').get('passed') or distribution.get('between_clutter_count',0)<3 or distribution.get('between_distinct_targets',0)<3:return False
 if not distribution.get('passed') or h.get('placement',{}).get('policy_version')!='icl028_between_clutter_final':return False
 if result.get('hard_clutter_proxy_count')!=len(h.get('distractors',[])) or result.get('hard_clutter_measured_frames_checked',0)<1:return False
 expected=dict(batch['assignments'][slot],batch_seed=batch['batch_seed'],policy_version=batch['policy_version'],schedule_sha256=batch['schedule_sha256'])
 return bool(acceptance(result,exit_info) and compatible_source(task_hashes(read(out/'executed_source_sha256.json')),current)
  and m.get('profile')=='hard' and m.get('layout_version')=='icl028_hard_between' and m.get('hard_episode_index')==slot
  and h.get('status')=='applied' and len(h.get('distractors',[])) in (9,10,11) and h.get('lighting_generalization')==expected
  and h.get('config',{}).get('clutter_split')==('train' if slot<50 else 'eval')
  and h.get('config',{}).get('clutter_pool_sha256')==read(R/'configs/hard_clutter_pool.json').get('pool_sha256')
  and abs(height.get('top_z_m',0)-.765)<.002 and height.get('added_tablecloth_geometry') is False
  and result.get('motion_profile')==read(R/'configs/motion_profile.json'))

def receipt(out):
 record=artifact_receipt(out);h=read(out/'hard_scene.json')
 extra=['head_fov_check.json','clutter_distribution_check.json','clutter_collision_proxies.json','planner_gripper_guidance.json','hard_scene.json','hard_scene_overrides.usda','distractor_catalog.json','table_height_check.json']
 if h['table'].get('texture_file'):extra.append(h['table']['texture_file'])
 if (out/'planner_constraints.json').exists():extra.extend(['planner_constraints.json','planner_bounds.urdf'])
 for name in extra:
  p=out/name
  if not p.is_file() or not p.stat().st_size:raise RuntimeError('Missing Hard artifact '+str(p))
  record['files'][name]={'bytes':p.stat().st_size,'sha256':sha256(p)}
 save(out/'artifact_receipt.json',record)

def main():
 guard=(A/'hard_collector.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
 signal.signal(signal.SIGHUP,signal.SIG_IGN);signal.signal(signal.SIGTERM,halt);signal.signal(signal.SIGINT,halt)
 (A/'hard_collector.pid').write_text(str(os.getpid())+'\n')
 policy=read(R/'configs/collection_policy.json');gpus=policy['gpus'];assert len(set(gpus))<=4
 frozen=source_hashes();current=task_hashes(frozen);freeze_file=A/'hard_source_freeze.json'
 if freeze_file.exists() and read(freeze_file).get('hashes')!=frozen:raise RuntimeError('Hard source freeze changed; review prior workers before new run')
 save(freeze_file,{'at':now(),'hashes':frozen})
 summary_path=R/'reports/hard_collection_summary.json';s=read(summary_path) or {'accepted':{},'attempts':[],'running':[],'prefiltered_layouts':[],'created_at':now()}
 def accept(row):
  out=Path(row['output']);slot=row['slot'];passed=valid(out,slot,current)
  row.pop('planned_manifest',None)
  if passed:
   m=read(out/'layout_manifest.json')
   for prior in s['accepted'].values():
    if near_duplicate(m,read(Path(prior['output'])/'layout_manifest.json'),policy['layout_diversity']):
     row['error']='near_duplicate_layout';return False
   receipt(out);s['accepted'][str(slot)]=dict(row,accepted=True,accepted_at=now())
  return passed
 for row in s.get('running',[]):
  try:
   if str(R/'tools/launch.py').encode() in Path(f'/proc/{row.get("launch_pid")}/cmdline').read_bytes():raise RuntimeError('Owned worker remains live; do not duplicate')
  except FileNotFoundError:pass
  if read(Path(row['output'])/'exit_code.json').get('exit_code')==75:continue
  row['accepted']=accept(row);s['attempts'].append(row)
 s['running']=[]
 for slot,row in s['accepted'].items():
  if not valid(Path(row['output']),int(slot),current):raise RuntimeError('Existing accepted output invalid '+slot)
 running={};children={};next_admission={};pilot_slots=list(dict.fromkeys([1,51,3,4,5,7,6,*range(75)]));pilot=not s.get('stable_gate',{}).get('passed');streak=0
 def gate():
  rows=[{'seed':x['seed'],'accepted':x.get('accepted',False),'output':x['output'],'error':x.get('error')} for x in s['attempts']]
  result=assess(rows,[],policy['stable_gate']);result.update(at=now(),thresholds=policy['stable_gate']);s['stable_gate']=result;save(R/'reports/hard_stability_gate.json',result);return result
 def publish(phase):
  for slot,row in s['accepted'].items():
   dest=R/'datasets/hard'/f'episode_{int(slot):03d}_seed{row["seed"]}'
   if not dest.exists():dest.symlink_to(Path(row['output']).resolve(),target_is_directory=True)
   row['dataset_path']=str(dest)
  s.update(updated_at=now(),phase=phase,running=list(running.values()),counts={'clean':75,'hard':len(s['accepted'])},gpus=gpus)
  save(summary_path,s);save(A/'hard_state.json',{'at':now(),'phase':phase,'pid':os.getpid(),'counts':s['counts'],'running':s['running'],'gpus':gpus,'can_disconnect':True,'stop_file':str(A/'HARD_STOP')})
 def worker(row):
  command=[sys.executable,'-B',str(R/'tools/launch.py'),'--mode','expert','--profile','hard','--gpu',str(row['gpu']),'--seed',str(row['seed']),'--episode-index',str(row['slot']),'--timeout',str(policy['timeout_s']),'--output',row['output']]
  log=A/f'hard_slot{row["slot"]:03d}_seed{row["seed"]}.log';row['log']=str(log)
  with log.open('a') as stream:
   p=subprocess.Popen(command,cwd=R,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True);row['launch_pid']=p.pid;children[p.pid]=p
   return p.wait()
 def candidate(slot,attempt):
  plans=read(R/'reports/hard_seed_plan.json').get('plans',{});options=plans.get(str(slot),[])
  if not options:return None
  used={x['seed'] for x in s['attempts']}|{x['seed'] for x in running.values()}|{x['seed'] for x in s['prefiltered_layouts']}
  reserved=[read(Path(x['output'])/'layout_manifest.json') for x in s['accepted'].values()]+[x['planned_manifest'] for x in running.values()]
  for item in options:
   if item['seed'] in used:continue
   if any(near_duplicate(item['manifest'],m,policy['layout_diversity']) for m in reserved):
    s['prefiltered_layouts'].append({'seed':item['seed'],'slot':slot,'reason':'box_relative_xy_rms_below4cm'});continue
   return item
  nonce=attempt+1000*sum(x['slot']==slot for x in s['prefiltered_layouts'])
  extra=R/'reports'/f'extended_slot{slot:03d}_candidate{nonce:06d}.json'
  if not extra.exists():
   subprocess.run(['bash',str(R/'tools/offline.sh'),str(R/'tools/hard_candidate.py'),'--slot',str(slot),'--attempt',str(nonce),'--output',str(extra)],cwd=R,check=True,timeout=600)
  item=read(extra)
  if item['seed'] in used or any(near_duplicate(item['manifest'],m,policy['layout_diversity']) for m in reserved):
   s['prefiltered_layouts'].append({'seed':item['seed'],'slot':slot,'reason':'fallback_candidate_too_near'});return None
  return item
 try:
  with cf.ThreadPoolExecutor(max_workers=4) as pool:
   while True:
    stopping=STOP or (A/'HARD_STOP').exists()
    if source_hashes()!=frozen:raise RuntimeError('Source changed; existing frozen workers drain, no new dispatch')
    if pilot and len(s['attempts'])>=policy['stable_gate']['minimum_completed']:
     evidence=gate();publish('pilot_gate_checked')
     if evidence['passed']:
      pilot=False;s['batch_started_at']=now();print('GATE_PASSED_START_HARD75',json.dumps(evidence),flush=True)
     elif len(s['attempts'])>=policy['stable_gate']['window'] and not running:
      publish('pilot_gate_failed_needs_review');return 2
    if not stopping:
     if len(s['attempts'])>=policy['max_attempts']:raise RuntimeError('Attempt budget reached')
     if shutil.disk_usage(R).free<(policy['disk_reserve_gib']+3)*2**30:raise RuntimeError('Disk reserve reached; data preserved')
     query=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True,timeout=20)
     free={int(x.split(',')[0]):int(x.split(',')[1]) for x in query.splitlines()}
     for gpu in gpus:
      if time.monotonic()<next_admission.get(gpu,0):continue
      if any(x['gpu']==gpu for x in running.values()):continue
      if free.get(gpu,0)<policy['worker_budget_mib']+policy['gpu_reserve_mib'] or host_available_gib()<policy['host_reserve_gib']+policy['worker_host_budget_gib']:continue
      if pilot and len(s['attempts'])+len(running)>=policy['stable_gate']['window']:break
      slots=pilot_slots if pilot else range(75)
      pending=[slot for slot in slots if str(slot) not in s['accepted'] and all(x['slot']!=slot for x in running.values())]
      if not pending:continue
      tries=lambda slot:sum(x['slot']==slot for x in s['attempts'])
      slot=min(pending,key=lambda x:(tries(x),pilot_slots.index(x) if pilot else x));attempt=tries(slot)
      if attempt>=20:raise RuntimeError('Slot failed20 attempts: '+str(slot))
      item=candidate(slot,attempt)
      if not item:continue
      seed=item['seed'];out=R/'reports/attempts'/f'hard_slot{slot:03d}_seed{seed}_{time.time_ns()}'
      row=dict(slot=slot,attempt=attempt,gpu=gpu,seed=seed,output=str(out),planned_manifest=item['manifest'],started_at=now())
      future=pool.submit(worker,row);running[future]=row;print('LAUNCH',json.dumps({k:v for k,v in row.items() if k!='planned_manifest'}),flush=True)
    publish('stopping' if stopping else 'pilot_collecting' if pilot else 'collecting_hard75')
    if not running:
     if stopping:break
     if len(s['accepted'])==75:break
     time.sleep(10);continue
    done,_=cf.wait(running,timeout=10,return_when=cf.FIRST_COMPLETED)
    for future in done:
     row=running.pop(future);row.update(returncode=future.result(),finished_at=now());out=Path(row['output'])
     if row['returncode']==75:
      next_admission[row['gpu']]=time.monotonic()+30
      s.setdefault('resource_wait_events',[]).append({k:v for k,v in row.items() if k!='planned_manifest'});continue
     row['accepted']=accept(row)
     if read(out/'exit_code.json').get('termination_reason')=='gpu_out_of_memory':next_admission[row['gpu']]=time.monotonic()+300
     if row['accepted']:streak=0
     else:row.setdefault('error',read(out/'result.json').get('error','launch_or_validation_failure'));streak+=1
     s['attempts'].append(row);print('RESULT',json.dumps({k:v for k,v in row.items() if k!='planned_manifest'}),flush=True);publish('pilot_collecting' if pilot else 'collecting_hard75')
    if streak>=8:raise RuntimeError('Eight consecutive failures; diagnose before continuing')
  if len(s['accepted'])==75:
   colors=collections.Counter();styles=collections.Counter();layouts=[];rows=[]
   for slot in range(75):
    row=s['accepted'][str(slot)];out=Path(row['output']);assert valid(out,slot,current)
    m=read(out/'layout_manifest.json');assert not any(near_duplicate(m,p,policy['layout_diversity']) for p in layouts);layouts.append(m);styles[m['layout_style']]+=1
    for name,rec in read(out/'artifact_receipt.json')['files'].items():
     p=out/name;assert p.stat().st_size==rec['bytes'] and sha256(p)==rec['sha256'],str(p)
    colors[read(out/'hard_scene.json')['lighting_generalization']['color_name']]+=1;rows.append({k:v for k,v in row.items() if k!='planned_manifest'})
   assert colors=={'native':37,'red':13,'green':13,'blue':12};assert styles=={0:25,1:25,2:25}
   (R/'HARD_DATASET_INDEX.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
   save(R/'reports/hard_final_audit.json',{'at':now(),'passed':True,'count':75,'lighting_counts':dict(colors),'styles':dict(styles),'split_counts':{'train':50,'eval':25},'all_artifact_hashes_matched':True,'layout_diversity_passed':True,'independent_replay_performed':False,'nas_upload_performed':False})
  publish('complete' if len(s['accepted'])==75 else 'stopped')
  return 0
 except BaseException as ex:
  save(A/'hard_error.json',{'at':now(),'error':str(ex),'traceback':traceback.format_exc()});publish('needs_attention');raise
if __name__=='__main__':raise SystemExit(main())
