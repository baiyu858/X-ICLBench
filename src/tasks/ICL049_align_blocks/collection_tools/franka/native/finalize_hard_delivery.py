"""Audit all 75 hard deliveries and publish task-level indexes without touching clean."""
from pathlib import Path
import hashlib,json,os,shlex,subprocess,sys,time
T=Path(__file__).resolve().parents[1];sys.path.insert(0,str(T/'code'))
from publish_sample import sink_config
from run_franka import atomic

def ssh(code,payload,timeout=3600):
 c=sink_config();args=['ssh','-F','/dev/null','-T','-p',str(c['port']),'-i',c['identity_file'],'-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes','-o','HostKeyAlias='+c['host_key_alias'],'-o','ConnectTimeout=10','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3','-o','ControlMaster=auto','-o','ControlPersist=1800','-o','ControlPath=/root/autodl-tmp/ljx-f/.ssh_mux/49-%C',c['host'],'python3 -c '+shlex.quote(code)]
 p=subprocess.run(args,input=json.dumps(payload),capture_output=True,text=True,timeout=timeout);assert p.returncode==0,p.stderr;return json.loads(p.stdout)

REMOTE=r'''
import pathlib,json,hashlib,sys,time,os
x=json.load(sys.stdin);root=pathlib.Path('/nas/ouziyi/datasets/sim_franka/ICL049_align_blocks');start=time.monotonic()
actual=sorted(p.name for p in (root/'hard').iterdir() if p.is_dir());expected=[f'episode{i:03d}' for i in range(75)];assert actual==expected,(actual,expected)
records=[]
for name in expected:
 p=root/'hard'/name;manifest=x['manifests'][name];files={str(f.relative_to(p)):f for f in p.rglob('*') if f.is_file()};assert set(files)==set(manifest),name
 # Each episode already had two complete remote SHA256 checks. The final
 # audit rehashes its identity, acceptance and configuration proof plus sizes.
 keys=['result.json','validation.json','storage_validation.json','source_correspondence.json','franka_config_input.yml','hardware_dependency_readback.json']
 for rel,item in manifest.items():assert files[rel].stat().st_size==item['size'],(name,rel)
 for rel in keys:assert hashlib.sha256(files[rel].read_bytes()).hexdigest()==manifest[rel]['sha256'],(name,rel)
 r=json.loads((p/'result.json').read_text());v=json.loads((p/'validation.json').read_text());s=json.loads((p/'storage_validation.json').read_text());source=json.loads((p/'source_correspondence.json').read_text())
 assert r['accepted'] and r['status']=='completed' and v['passed'] and s['passed'] and v['strict_lt24'] and 1<r['frames']<720
 assert source['source_name']==name and source['split']=='hard' and r['source_episode'].endswith('/hard/'+name)
 assert set(v['videos'])=={'video.mp4','video_left_wrist.mp4','video_right_wrist.mp4','video_left_front.mp4','video_right_front.mp4'}
 assert all(int(z['nb_read_frames'])==r['frames'] and float(z['duration'])<24 and z['r_frame_rate']=='30/1' for z in v['videos'].values())
 records.append({'episode':name,'frames':r['frames'],'duration_s':r['frames']/30,'file_count':len(files),'bytes':sum(z['size'] for z in manifest.values()),'identity_and_acceptance_sha256_rechecked':True,'previous_full_remote_sha256_verifications':2})
print(json.dumps({'passed':True,'hard_count':75,'source_mapping':'hard/episode000–074 -> hard/episode000–074','clean':'untouched by this run','files':sum(r['file_count'] for r in records),'bytes':sum(r['bytes'] for r in records),'minimum_duration_s':min(r['duration_s'] for r in records),'maximum_duration_s':max(r['duration_s'] for r in records),'elapsed_s':time.monotonic()-start,'episodes':records}))
'''

def main():
 receipts={}
 for i in range(75):
  name=f'episode{i:03d}';r=json.loads((T/'reports/nas_uploads'/('hard_'+name+'.json')).read_text());assert r['status']=='verified' and r['final_directory_sha256_reverified'] and r['local_cleanup']['completed'];receipts[name]=r
 proof=ssh(REMOTE,{'manifests':{k:v['manifest'] for k,v in receipts.items()}});proof['all_episode_full_sha256_receipts']={k:{'manifest_id':r['manifest_id'],'verified_unix':r['verified_unix']} for k,r in receipts.items()};atomic(T/'reports/final_delivery_audit.json',proof)
 mapping={'task':'ICL049_align_blocks','clean':'not audited or modified under latest user instruction','hard':[{'source':r['source_episode'],'destination':r['nas_path'],'episode':name} for name,r in receipts.items()]};atomic(T/'reports/source_output_mapping.json',mapping)
 print(json.dumps({k:v for k,v in proof.items() if k not in ['episodes','all_episode_full_sha256_receipts']},indent=2))
if __name__=='__main__':main()
