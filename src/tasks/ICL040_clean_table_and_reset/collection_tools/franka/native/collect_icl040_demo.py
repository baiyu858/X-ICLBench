"""Single physical collection pilot. Requires an NVIDIA GPU visible to Isaac.

Preparation/CPU tests are not evidence that physical sorting has passed.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

from render_robodojo import prepare, render, write, TASK, NATIVE
from core.common.franka.collection_tools.storage_guard import require_space, save_report


def validate_videos(out, report):
    import imageio.v2 as imageio
    n=report.get('frames',0)
    if n<2:raise ValueError('Need at least two observations')
    counts={}
    for camera,info in report['camera_videos'].items():
        reader=imageio.get_reader(str(out/info['file']))
        try:
            counts[camera]=sum(1 for _ in reader)
            if counts[camera]!=n or abs(reader.get_meta_data()['fps']-report['fps'])>1e-6:
                raise ValueError('Camera timeline mismatch: '+camera)
        finally:reader.close()
    if len(counts)!=5:raise ValueError('Five camera streams required')
    return dict(passed=True,decoded_frames=counts)


def main(argv=None, frozen_scene=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--gpu',type=int,default=0);p.add_argument('--graphics-gpu',type=int)
    p.add_argument('--max-seconds',type=float,default=360)
    p.add_argument('--min-free-gib',type=float,default=20.,help='Minimum free space before starting GPU collection')
    p.add_argument('--emergency-dir',type=Path,default=Path('/tmp')/('franka_collection_reports_'+str(os.getuid())))
    p.add_argument('--episode-id',type=int,default=0);p.add_argument('--seed',type=int,default=40)
    p.add_argument('--scene',type=Path,default=TASK/'configs/scene_001.json')
    p.add_argument('--wipe-tool-only',action='store_true',help='Diagnostic: execute only wiping tool grasp, wipe and return; never a full task success')
    p.add_argument('--demo-only',action='store_true',help='Record and validate the full physical demo without dataset bundle export')
    p.add_argument('--formal-collection',action='store_true',help='User-authorized new recording; admit only after physical, camera, data and bundle checks')
    p.add_argument('--franka-config',type=Path,default=None)
    p.add_argument('--head-camera',type=Path,default=None,help='Explicit legacy override; common config is the default')
    p.add_argument('--icl053-config',type=Path,default=NATIVE/'out/ICL053_coffee_gentle_fruit_plan/scene_config_snapshot.yml')
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run',action='store_true');mode.add_argument('--prepare-only',action='store_true')
    args=p.parse_args(argv);args.seconds=3
    if args.formal_collection and (args.demo_only or args.wipe_tool_only or not args.run):
        p.error('Formal collection requires --run, full task and bundle export')
    if args.gpu<0 or args.episode_id<0 or args.seed<0 or args.max_seconds<=0 or args.min_free_gib<2:p.error('Invalid limits')
    args.out=args.out.resolve()
    try:
        require_space(args.out,args.min_free_gib if args.run else .01)
        args.out.mkdir(parents=True,exist_ok=False)
    except OSError as exc:
        report=dict(status='output_unavailable',exit_code=2,error=repr(exc),
            independent_task_success=False,accepted_into_formal_dataset=False)
        save_report(args.out/'result.json',report,args.emergency_dir)
        print('COLLECTION NOT STARTED: '+str(exc),file=sys.stderr,flush=True)
        return 2
    report=dict(exit_code=1,independent_task_success=False,training_episode=False,
                accepted_into_formal_dataset=False)
    launched=False;rc=1
    try:
        import yaml
        manifest,config=prepare(args, scene=frozen_scene)
        report.update(manifest,kind='physical_collection_demo',status='prepared_not_executed',
                      training_episode=False,accepted_into_formal_dataset=False)
        if args.seed!=report['scene']['seed']:
            raise ValueError('Pilot seed must match frozen scene seed; random layouts are a later reviewed plan')
        used=copy.deepcopy(config)
        used['objects']=report['scene']['objects'];used['robots']=report['scene']['robots']
        used['table']=report['scene']['table'];used['cameras']['head']={'active':0,'presets':[report['head']]}
        used['cameras']['wrist_mount_franka']=report['wrist_mount']
        (args.out/'scene_config_used.yml').write_text(yaml.safe_dump(used,sort_keys=False))
        write(args.out/'result.json',report)
        if args.prepare_only:
            report['exit_code']=0
            print('Prepared physical pilot inputs. No motion or data acquisition executed.',flush=True)
            return 0
        gpu=subprocess.run(['nvidia-smi','-i',str(args.gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True)
        if gpu.returncode:
            report.update(status='blocked_no_GPU_access',error=gpu.stderr or gpu.stdout,exit_code=2)
            print('COLLECTION NOT STARTED: '+report['error'],flush=True);return 2
        if int(gpu.stdout.strip())<12288:raise RuntimeError('At least 12288 MiB free VRAM required')
        from run_icl040_episode import run_episode
        launched=True
        render(args,report,config,episode_runner=run_episode)
        report['camera_validation']=validate_videos(args.out,report)
        if args.wipe_tool_only:
            if not report.get('wipe_tool_diagnostic_passed'):raise RuntimeError('Wipe tool diagnostic did not pass')
            rc=0;report.update(exit_code=0,status='wipe_tool_diagnostic_passed_not_full_episode')
            return 0
        if not report.get('independent_task_success'):raise RuntimeError('Physical checks did not pass')
        rc=0;report.update(exit_code=0,status='physical_collection_passed_pending_export' if args.formal_collection else ('physical_demo_passed' if args.demo_only else 'physical_pilot_passed_pending_user_review'))
    except Exception:
        report.update(status='failed',error=traceback.format_exc(),exit_code=1)
        print(report['error'],flush=True)
    finally:
        # A failed grasp remains failed even when its diagnostic recordings are
        # valid and exportable. Export never changes physical task success.
        if launched and not args.demo_only and report.get('independent_task_success') is True and report.get('frames',0)>=2:
            try:report['camera_validation']=validate_videos(args.out,report)
            except Exception as exc:report['camera_validation']=dict(passed=False,error=str(exc));rc=1
            if report.get('camera_validation',{}).get('passed') and report.get('data_validation',{}).get('passed'):
                try:
                    require_space(args.out,2.)
                    if frozen_scene is not None:
                        from export_icl040_episode import write_release_streams

                        report['episode_bundle'] = write_release_streams(args.out, report)
                        report.update(status='completed', robot_task_success=True,
                            writers_closed=True, training_episode=True, accepted_into_formal_dataset=True)
                    else:
                        from export_icl040_episode import export_episode
                        report['episode_bundle']=export_episode(args.out,args.episode_id,args.seed,report)
                        bundle=Path(report['episode_bundle']['directory'])
                        write(bundle/'recorded_layout.json',dict(format='measured_sorting_initial_poses_v1',
                            objects=report.get('recorded_initial_poses',{}),scene=report['scene']))
                        import h5py
                        with h5py.File(bundle/f'ICL040_demo_{args.episode_id:03d}.hdf5','a') as f:
                            f.attrs['demo']=not args.formal_collection;f.attrs['formal_dataset_accepted']=args.formal_collection
                            f.attrs['formal_collection_authorized']=args.formal_collection
                        report.update(robot_task_success=True, writers_closed=True)
                        if args.formal_collection:
                            report.update(status='formal_episode_passed',kind='physical_ICL040_formal_collection',
                                formal_collection_authorized=True,training_episode=True,accepted_into_formal_dataset=True)
                            report['limitations']=[x for x in report.get('limitations',[]) if 'demo only' not in x]
                            report['batch_quota_counted']=False
                            report['batch_quota_note']='First authorized sample; split/lighting/table quota admission requires frozen batch plan validation.'
                            metadata_path=bundle/f'ICL040_demo_{args.episode_id:03d}.json'
                            metadata=json.loads(metadata_path.read_text())
                            metadata.update(formal_collection_authorized=True,training_episode=True,accepted_into_formal_dataset=True)
                            write(metadata_path,metadata)
                except Exception:
                    report['episode_bundle']=dict(passed=False,error=traceback.format_exc());rc=1
                    report.update(training_episode=False,accepted_into_formal_dataset=False)
        if launched:
            report['formal_collection_authorized']=args.formal_collection
            report['exit_code']=rc
            if rc:report['status']='failed'
        if not save_report(args.out/'result.json',report,args.emergency_dir):
            rc=1;report['exit_code']=1
        if frozen_scene is None and report.get('episode_bundle',{}).get('passed'):
            if not save_report(Path(report['episode_bundle']['directory'])/'result.json',report,args.emergency_dir):rc=1
    if launched:
        sys.stdout.flush();sys.stderr.flush();os._exit(rc)
    return rc


if __name__=='__main__':raise SystemExit(main())
