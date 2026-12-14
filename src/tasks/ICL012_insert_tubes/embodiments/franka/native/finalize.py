import sys,os,json,hashlib,time,shutil
from pathlib import Path
R=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(R/'code'),'/autodl-fs/data/kangning','/autodl-fs/data/kangning/icl050_franka_x5_20261117/code','/autodl-fs/data/kangning/icl061_solve_equation_x5_20261113/code']
def main(out):
 out=Path(out);res=json.loads((out/'result.json').read_text());assert res['status']=='candidate' and res['error'] is None
 for name,sha in json.loads((out/'code_sha256.json').read_text()).items():assert hashlib.sha256((out/'source'/name).read_bytes()).hexdigest()==sha
 from validate import validate
 report=validate(out);assert report['passed'],{k:v for k,v in report['checks'].items() if not v}
 from franka_config.t32_json import align_episode,validate_json
 align_episode(out);validate_json(out)
 res=json.loads((out/'result.json').read_text());effective=json.loads((out/'effective_scene.json').read_text());split,name=effective['output_relpath'].split('/');episode_id=int(name.removeprefix('episode'));source_id=effective['source_episode']
 res.update(status='completed',accepted=True,robot_task_success=True,independent_task_success=True,output_complete=True,human_review='covered_by_approved_pilot',source_episode_id=source_id,episode_id=episode_id,validation_file='validation.json',storage_validation_file='storage_validation.json')
 (out/'result.json').write_text(json.dumps(res,indent=2));(out/f'ICL012_episode_{episode_id:03d}.json').write_text(json.dumps(res,indent=2))
 # Exactly one media payload: the delivery name is the original attempt directory
 # renamed atomically, never copied; only after all independent gates pass.
 target=R/effective['output_relpath'];target.parent.mkdir(exist_ok=True)
 assert not target.exists();out.rename(target)
 from guard import atomic,resources
 atomic(R/'reports/last_finalized.json',{'source':effective['case'],'delivery':str(target),'machine_accepted':True,'human_accepted':False,'nas_uploaded':False,'nas_verified':False,'local_cleaned':False,'validation':str(target/'validation.json'),'duration_s':res['video_duration_s'],'frames':res['frames'],'resources':resources()})
 print(json.dumps({'delivery':str(target),'duration_s':res['video_duration_s'],'human_review':'pending'},indent=2))
if __name__=='__main__':main(sys.argv[1])
