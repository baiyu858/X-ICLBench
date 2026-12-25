"""Bind replay plans to effective geometry and audit authorized small nudges."""
import json,hashlib,copy,math

def layout_sha256(effective):
 return hashlib.sha256(json.dumps(effective['effective_layout'],sort_keys=True,separators=(',',':')).encode()).hexdigest()

def adjustments_valid(effective):
 edits=effective.get('authorized_pose_adjustments',[])
 if not edits:return True
 expected=copy.deepcopy(effective['original_scene_layout']);expected.get('Geometry',{}).pop('camera_stand',None)
 for kind in ('Rigid','Geometry'):
  for category,instances in expected.get(kind,{}).items():
   actual=effective['effective_layout'].get(kind,{}).get(category,[])
   if len(actual)!=len(instances):return False
   for original,current in zip(instances,actual):original['usd_path']=current['usd_path']
 seen=set()
 for edit in edits:
  label=edit['label']
  if label in seen or label not in {f'{kind}{i}' for kind in ('nut','bolt') for i in range(3)} or edit.get('field')!='default_pos':return False
  seen.add(label)
  kind,category=('Rigid','factory_nut') if label.startswith('nut') else ('Geometry','factory_bolt')
  matches=[x for x in expected[kind][category] if x['label']==label]
  if len(matches)!=1 or matches[0]['default_pos']!=edit['before']:return False
  if len(edit['after'])!=3 or not all(math.isfinite(x) for x in edit['after']):return False
  if math.dist(edit['before'],edit['after'])>.020000001 or edit['before'][2]!=edit['after'][2]:return False
  matches[0]['default_pos']=edit['after']
 return expected==effective['effective_layout']

def plan_matches(plan,effective):
 if plan.get('source_layout_sha256')!=effective['original_layout_sha256']:return False
 if not adjustments_valid(effective):return False
 fingerprint=plan.get('effective_layout_sha256')
 if fingerprint is None:return not effective.get('authorized_pose_adjustments')
 return fingerprint==layout_sha256(effective)
