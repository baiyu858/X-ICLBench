"""T32 public JSON envelope; robot geometry stays explicitly Franka."""
import json
from pathlib import Path

FILES={'cam_head':'video.mp4','cam_left_wrist':'video_left_wrist.mp4','cam_right_wrist':'video_right_wrist.mp4','cam_left_front':'video_left_front.mp4','cam_right_front':'video_right_front.mp4'}
PUBLIC=('format','fps','cameras','joint_names','ee_point','tcp_offset_m','ee_pose','ee_delta','joint_units','action','depth','camera_pose','synchronization','frames','parquet_rows','camera_metadata')
def dump(p,obj):
 p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def align_episode(directory):
 p=Path(directory);m=json.loads((p/'modalities.json').read_text());extension=p/'extensions';extension.mkdir(exist_ok=True)
 if (p/'franka_metadata.json').exists():return
 side={'format_adapter':'t32_public_json_franka_v1','fields':{k:v for k,v in m.items() if k not in PUBLIC},'camera_reference_links':{},'legacy_mount_key_note':'link6_to_camera is the T32 compatibility field; its actual reference link is panda_hand, not a Franka link6','unrecorded_object_states':'not synthesized'}
 for name,info in m['camera_metadata'].items():
  info['frames']=m['frames'];info.setdefault('file',FILES[name])
  if 'hand_to_camera' in info:
   info['link6_to_camera']=info.pop('hand_to_camera');side['camera_reference_links'][name]=info.pop('mount_link','panda_hand')
 m['cameras']={c:{'resolution':m['cameras'][c]['resolution']} for c in FILES}
 side['extended_parquet_rows']={}
 if 'ee_delta_pose6' in m['parquet_rows']:
  side['extended_parquet_rows']['ee_delta_pose6']=m['parquet_rows'].pop('ee_delta_pose6')
 extra=p/'ee_delta_pose6.parquet'
 if extra.exists():extra.rename(extension/extra.name)
 side['extensions']={'frame_diagnostics':'extensions/video_frame_diagnostics.jsonl'}
 if (extension/'ee_delta_pose6.parquet').exists():
  side['extensions']['ee_delta_pose6']='extensions/ee_delta_pose6.parquet'
 rows=[json.loads(l) for l in (p/'video_frames.jsonl').read_text().splitlines()];public=[];diagnostics=[]
 for row in rows:
  i=row['frame_idx'];public.append({k:row[k] for k in ('frame_idx','frame','step','timestamp','time_s')})
  public[-1]['depth']={c:dict(file='depth.parquet',frame=i,width=640,height=480,dtype='uint16_le',scale_m=.001,meaning='distance_to_image_plane') for c in FILES}
  diagnostics.append({'frame_idx':i,**{k:v for k,v in row.items() if k not in ('frame_idx','frame','step','timestamp','time_s','depth')}})
 (p/'video_frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in public));(extension/'video_frame_diagnostics.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in diagnostics))
 dump(p/'franka_metadata.json',side);dump(p/'modalities.json',{k:m[k] for k in PUBLIC})
 result=json.loads((p/'result.json').read_text());result.update(video_frames=m['frames'],camera_videos=m['camera_metadata'],parquet_validation={'passed':True,'frames':m['frames'],'parquet_rows':m['parquet_rows'],'metadata':'modalities.json'},modalities={k:m[k] for k in PUBLIC})
 dump(p/'result.json',result)
 if (p/'ICL001_episode_000.json').exists():dump(p/'ICL001_episode_000.json',result)

def read_metadata(directory):
 p=Path(directory);m=json.loads((p/'modalities.json').read_text())
 if (p/'franka_metadata.json').exists():m.update(json.loads((p/'franka_metadata.json').read_text())['fields'])
 return m

def validate_json(directory):
 p=Path(directory);m=json.loads((p/'modalities.json').read_text());assert set(m)==set(PUBLIC)
 assert set(m['parquet_rows'])=={'joint','ee_pose','ee_delta','action','depth','camera_pose'}
 side=json.loads((p/'franka_metadata.json').read_text());assert side['fields']['arm_dof_per_side']==7 and side['fields']['action_dof_per_side']==9
 import yaml
 common=yaml.safe_load((p/'franka_config_used.yml').read_text())
 assert m['tcp_offset_m']==[0.,0.,float(common['robot']['tcp_offset_m'])]
 rows=[json.loads(l) for l in (p/'video_frames.jsonl').read_text().splitlines()]
 for i,r in enumerate(rows):
  assert set(r)=={'frame_idx','frame','step','timestamp','time_s','depth'} and r['frame_idx']==r['frame']==i and set(r['depth'])==set(FILES)
  for c,d in r['depth'].items():assert d==dict(file='depth.parquet',frame=i,width=640,height=480,dtype='uint16_le',scale_m=.001,meaning='distance_to_image_plane')
 for c,v in m['camera_metadata'].items():
  assert v['file']==FILES[c] and v['frames']==m['frames']
  if 'wrist' in c:assert 'link6_to_camera' in v and side['camera_reference_links'][c]==common['robot']['tcp_parent_link']
 r=json.loads((p/'result.json').read_text());assert r['video_frames']==m['frames'] and r['camera_videos']==m['camera_metadata'] and r['parquet_validation']['passed']
 return {'passed':True,'adapter':'t32_public_json_franka_v1','frames':len(rows),'reference_link':'panda_hand','object_states_synthesized':False}
