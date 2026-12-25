"""Read back source scene and observe physical tool/block contacts."""
import json,numpy as np
from pxr import Usd,UsdGeom,UsdShade,Sdf,Gf,UsdLux,PhysicsSchemaTools

def setup(env,row,out,report):
 import carb
 carb.settings.get_settings().set_bool('/physics/disableContactProcessing',False)
 assert carb.settings.get_settings().get('/physics/disableContactProcessing') is False
 stage=env.scene_manager.stage
 objects={str(o.instance_config['label']):o for o in env.scene_manager.get_objects(env_ids=[0],object_type='rigid').values()}
 colors={o['label']:o.get('visual',{}).get('color') for group in row['layout']['Rigid'].values() for o in group}
 actual={}
 for label,obj in objects.items():
  col=colors[label]
  if col:
   m=UsdShade.Material.Define(stage,'/World/ICL049Materials/'+label);s=UsdShade.Shader.Define(stage,str(m.GetPath())+'/Shader');s.CreateIdAttr('UsdPreviewSurface');s.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*col));s.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.8);m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(),'surface');UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(obj.prim_path)).Bind(m,bindingStrength=UsdShade.Tokens.strongerThanDescendants);actual[label]=list(s.GetInput('diffuseColor').Get())
 table=env.scene_manager._tables[0];bb=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render']).ComputeWorldBound(stage.GetPrimAtPath(table.prim_path)).ComputeAlignedRange();lo=np.array(bb.GetMin());hi=np.array(bb.GetMax())
 expected=row['layout']['Table'];size=hi-lo;center=(hi+lo)/2
 assert np.allclose(size,expected['scale'],atol=.0001),(size,expected)
 assert np.allclose(center,expected['default_pos'],atol=.0001),(center,expected)
 lights=[];cache=UsdGeom.XformCache()
 for p in stage.Traverse():
  if p.HasAPI(UsdLux.LightAPI):
   l=UsdLux.LightAPI(p);lights.append({'path':str(p.GetPath()),'type':p.GetTypeName(),'intensity':l.GetIntensityAttr().Get(),'exposure':l.GetExposureAttr().Get(),'color':list(l.GetColorAttr().Get()),'transform':[list(r) for r in cache.GetLocalToWorldTransform(p)]})
 evidence={'table_actual_size':size.tolist(),'table_actual_center':center.tolist(),'table_source':expected,'object_colors':actual,'lights':lights,'passed':True}
 (out/'scene_readback.json').write_text(json.dumps(evidence,indent=2));report['scene_readback']=evidence
 counts={'tool_robot':0,'tool_cubes':{k:0 for k in objects if k!='target'},'direct_robot_cube':[]}
 paths={k:o.prim_path for k,o in objects.items()}
 def label(n):
  p=str(PhysicsSchemaTools.intToSdfPath(n))
  return next((k for k,v in paths.items() if p==v or p.startswith(v+'/')),p)
 def on_contact(headers,data):
  for h in headers:
   names=[label(h.actor0),label(h.actor1)]
   if 'target' in names and any('/robot' in n for n in names):counts['tool_robot']+=1
   for cube in counts['tool_cubes']:
    if set(names)=={'target',cube}:counts['tool_cubes'][cube]+=1
    if cube in names and any('/robot' in n for n in names) and len(counts['direct_robot_cube'])<20:counts['direct_robot_cube'].append(names)
 from omni.physx import get_physx_simulation_interface
 subscription=get_physx_simulation_interface().subscribe_contact_report_events(on_contact)
 report['contacts']=counts
 return subscription
