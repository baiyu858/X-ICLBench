"""Validate and atomically publish a finished pilot using hard links, retaining attempts."""
import argparse,hashlib,json,os,shutil,sys,time
from pathlib import Path
# Supervisors can run under system Python; publication needs the existing
# task scientific environment. Re-exec once without installing packages.
if __name__=='__main__':
 import importlib.util
 if any(importlib.util.find_spec(name) is None for name in ('pyarrow','scipy')):
  os.execv('/bin/bash',['bash','-c','source /autodl-fs/data/kangning/icl061_solve_equation_x5_20261113/activate.sh; exec "$ROBODOJO_PYTHON" "$@"','icl053-finalizer',str(Path(__file__)),*sys.argv[1:]])
HERE=Path('/root/autodl-fs/ljx-f/official/ICL053_put_object_cabinet/code')
sys.path[:0]=[str(HERE),'/autodl-fs/data/kangning','/autodl-fs/data/kangning/icl050_franka_x5_20261117/code']

def main(out):
 out=Path(out).resolve();task=HERE.parent;started=time.monotonic()
 result=json.loads((out/'result.json').read_text());assert result['robot_task_success'] and result['evaluation']['passed'],result.get('error')
 assert result['status']=='completed'
 for name,digest in json.loads((out/'code_sha256.json').read_text()).items():
  assert hashlib.sha256((out/'source'/name).read_bytes()).hexdigest()==digest,name
 timings={};tick=time.monotonic()
 from icl061_finalize import finalize
 finalize(out,result['frames'])
 timings['video_alignment_s']=time.monotonic()-tick;tick=time.monotonic()
 from franka_config.t32_json import align_episode,validate_json
 align_episode(out)
 timings['json_alignment_s']=time.monotonic()-tick;tick=time.monotonic()
 from validate_storage_v2 import validate_storage
 storage=validate_storage(out);validate_json(out)
 timings['storage_validation_s']=time.monotonic()-tick;tick=time.monotonic()
 # Load explicitly because Kit and environment import hooks can cache missing task-local modules.
 import importlib.util
 validator_name='validate_hard.py' if result['source_episode'].startswith('hard/') else 'validate_pilot.py'
 spec=importlib.util.spec_from_file_location('icl053_independent_validation',HERE/validator_name);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 validation=module.validate(out);assert validation['passed'],validation
 timings['task_and_video_validation_s']=time.monotonic()-tick;tick=time.monotonic()
 from validate_render_motion import validate_render_motion
 motion=validate_render_motion(out,result['frames']);assert motion['passed'],motion
 timings['render_motion_validation_s']=time.monotonic()-tick
 result=json.loads((out/'result.json').read_text());result.update(accepted=True,independent_task_success=True,output_complete=True,human_review='pending',storage_validation=storage,validation_file='validation.json',render_motion_validation=motion,postprocessing_status='passed independent publication gates',finalization_wall_s=time.monotonic()-started)
 result['postprocessing_timing_s']=timings
 (out/'result.json').write_text(json.dumps(result,indent=2)+'\n');(out/f"ICL053_episode_{int(result['episode_id']):03d}.json").write_text(json.dumps(result,indent=2)+'\n')
 (out/'writers_closed.json').write_text(json.dumps({'all_managed_writers_closed':True,'frames':result['frames']})+'\n')
 shutil.copy2(Path(__file__),out/'source/finalize_delivery_final.py')
 shutil.copy2(HERE/validator_name,out/'source'/(Path(validator_name).stem+'_final.py'))
 if validator_name=='validate_hard.py':shutil.copy2(HERE/'asset_provenance.py',out/'source/asset_provenance_final.py')
 split=result['source_episode'].split('/')[0];output_name=f"episode{int(result['episode_id']):03d}"
 target=task/split/output_name;stage=task/split/('.'+output_name+'.staging')
 if target.exists():
  if target.is_dir() and not any(target.iterdir()):target.rmdir()
  else:raise FileExistsError(target)
 assert not stage.exists();shutil.copytree(out,stage,copy_function=os.link);stage.rename(target)
 receipt={'source_episode':result['source_episode'],'output_episode':str(target.relative_to(task)),'attempt':str(out),'delivery':str(target),'passed':True,'frames':result['frames'],'duration_s':result['frames']/30,'sample_wall_s':result['recording_wall_s'],'finalization_wall_s':time.monotonic()-started,'publication':'same-filesystem hard links; original attempt retained','validator_sha256':hashlib.sha256((HERE/validator_name).read_bytes()).hexdigest(),'publisher_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
 (task/'reports'/f'{split}_{output_name}_delivery.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('attempt');args=parser.parse_args();main(args.attempt)
