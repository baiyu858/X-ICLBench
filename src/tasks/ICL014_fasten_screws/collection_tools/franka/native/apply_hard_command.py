"""Replay source visual layer with namespace-only remapping to resident actors."""
import re
hard_audit=None
if effective['delivery_relative'].startswith('hard/'):
 h=effective['hard_scene'];assert h['distractor_physics']=='visual_only_no_collisions'
 source_layer=Path(effective['localized_hard_overrides']);text=source_layer.read_text();assert 'physics:' not in text
 mapping={}
 for label,obj in {**rigid,**geometry}.items():
  if label and label.startswith(('nut','bolt')):
   cat='factory_nut' if label.startswith('nut') else 'factory_bolt';idx=int(obj.instance_config['category_idx']);actual_name=obj.usd_prim_path.split('/')[-1]
   for old in set(re.findall(cat+'_'+str(idx)+r'_[0-9]+',text)):mapping[old]=actual_name
 source_table=h['applied_table']['table_path'];mapping[source_table.split('/')[-1]]=sm._tables[0].prim_path.split('/')[-1]
 # Namespace replacements apply to both prim declarations and relationship paths.
 text=re.sub(r'\b(?:factory_nut|factory_bolt)_[0-9]+_[0-9]+\b',lambda m:mapping.get(m[0],m[0]),text)
 for old,new in mapping.items():
  if not old.startswith(('factory_nut','factory_bolt')):text=text.replace(old,new)
 hard_layer=Sdf.Layer.CreateAnonymous('ICL014_source_hard.usda');assert hard_layer.ImportFromString(text)
 stage.GetSessionLayer().subLayerPaths.insert(0,hard_layer.identifier)
 mismatches=[];authored=0
 def check(path):
  global authored
  spec=hard_layer.GetObjectAtPath(path)
  if isinstance(spec,Sdf.AttributeSpec) and spec.HasInfo('default'):
   authored+=1;attr=stage.GetAttributeAtPath(path)
   if not attr or str(attr.Get())!=str(spec.default):mismatches.append({'path':str(path),'expected':str(spec.default),'actual':str(attr.Get()) if attr else None})
  elif isinstance(spec,Sdf.PrimSpec) and spec.HasInfo('active'):
   prim=stage.GetPrimAtPath(path)
   if prim.IsActive()!=spec.active:mismatches.append({'path':str(path),'active':spec.active})
 hard_layer.Traverse(Sdf.Path.absoluteRootPath,check)
 assert not mismatches,mismatches[:10]
 distractors=[]
 for item in h['distractors']:
  prim=stage.GetPrimAtPath(item['prim_path']);assert prim and prim.IsActive();tf=UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default());p=list(tf.ExtractTranslation());assert np.allclose(p,item['position_xyz_m'],atol=1e-6);distractors.append({'path':item['prim_path'],'position':p})
 hard_audit={'passed':True,'source_layer_sha256':hashlib.sha256(source_layer.read_bytes()).hexdigest(),'applied_text_sha256':hashlib.sha256(text.encode()).hexdigest(),'namespace_mapping':mapping,'authored_attributes_verified':authored,'distractors':distractors,'physics_edits':0,'source_scene_sha256':hashlib.sha256(Path(effective['original_hard_scene']).read_bytes()).hexdigest()}
 (RUNTIME/'hard_layer_audit.json').write_text(json.dumps(hard_audit,indent=2))
