"""Check synchronized output independently of the simulation process."""
import argparse,json,subprocess
from pathlib import Path
import pyarrow.parquet as pq
from icl001_modalities import VIDEO_FILES

def validate(out):
    result=json.loads((out/'result.json').read_text())
    n=result['frames'];checks={}
    for name,factor in [('joint',1),('ee_pose',1),('ee_delta',1),('action',1),('depth',5),('camera_pose',5)]:
        count=pq.ParquetFile(out/f'{name}.parquet').metadata.num_rows
        checks[name]={'rows':count,'expected_rows':n*factor,'passed':count==n*factor}
    for camera,filename in VIDEO_FILES.items():
        info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height,r_frame_rate','-of','json',str(out/filename)],text=True))['streams'][0]
        count=int(info['nb_read_frames'])
        checks[camera]={'frames':count,'passed':count==n,'size':[info['width'],info['height']]}
    checks['snapshot']={'passed':all((out/f).is_file() for f in ('franka_config_input.yml','franka_config_used.yml','layout.json'))}
    layout=json.loads((out/'layout.json').read_text())
    if layout.get('icl001_layout',{}).get('head_stand_required'):
        stand=result.get('head_camera_stand') or {}
        checks['head_camera_stand']={'passed':bool(stand.get('style') in ('icl010_native_post_clamp_no_added_top_mount','level_table_native_flat_base') and stand.get('extra_top_mount') is False and stand.get('extra_head_housing') is False and stand.get('native_prim')=='/World/CameraStand' and stand.get('disabled_source_colliders',0)>0 and all((out/('initial_'+name+'.png')).is_file() for name in ('cam_left_front','cam_right_front')))}
    appearance=layout.get('icl001_layout',{}).get('appearance',{})
    if appearance.get('light_color','native')!='native':
        records=result.get('scene_lighting',result.get('hard_lighting',{})).get('stage_readback',[])
        rgb=appearance['light_color_rgb']
        checks['lighting_readback']={'passed':bool(records) and all(len(x['color_rgb'])==3 and all(abs(a-b)<1e-6 for a,b in zip(x['color_rgb'],rgb)) and x['intensity']>0 for x in records)}
    checks['physics']={'passed':bool(result.get('robot_task_success'))}
    from icl001_exact_reference import verify_input
    checks['exact_source_objects']=verify_input(layout)
    checks['exact_initial_stage']={'passed':bool(result.get('exact_stage_validation',{}).get('passed'))}
    checks['finalization']={'passed':not result.get('cleanup_errors') and result.get('status')=='completed'}
    from icl001_t32_json import read_metadata,validate_json
    metadata=read_metadata(out)
    if (out/'franka_metadata.json').exists():checks['t32_json']=validate_json(out)
    if metadata.get('dataset_schema_version')=='franka_shared_synchronized_v2':
        from validate_storage_v2 import validate_storage
        checks['storage_schema']=validate_storage(out)
    report={'passed':all(v['passed'] for v in checks.values()),'frames':n,'checks':checks}
    (out/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('output',type=Path);args=parser.parse_args()
    result=validate(args.output);print(json.dumps(result,indent=2));raise SystemExit(0 if result['passed'] else 2)
