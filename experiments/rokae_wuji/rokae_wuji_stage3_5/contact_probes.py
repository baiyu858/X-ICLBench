"""Target-isolated contact tests: only initialization velocities, no state writes."""
import json
import numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def create(stage,contracts,prefixes,output):
 from pxr import UsdGeom,UsdPhysics,PhysxSchema,Gf,Sdf
 from rokae_wuji_stage1.contract import source_fk
 from rokae_wuji_stage2.kinematics import PalmKinematics
 import xml.etree.ElementTree as ET
 rows=json.loads((ROOT/'contact_geometry.json').read_text());mapping=json.loads((ROOT.parent/'rokae_wuji_stage2/runs/full_01/joint_mapping.json').read_text());probes=[]
 robot_bodies=[p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
 for side in ('left','right'):
  m=mapping[side];fk=source_fk(side,dict(zip(m['physics_joint_names'],m['home_physics_order_rad'])))
  primitive=ET.parse(Path(contracts[side]['source_mjcf']).parent/f'wuji_hand1/mjcf/{side}_primitive.xml').getroot();pb={b.get('name'):b for b in primitive.iter('body')}
  for row in rows:
   name=row['link']
   if row['side']!=side or not (('finger' in name and (name.endswith('link1') or name.endswith('link4'))) or 'palm' in name):continue
   if name.endswith('link1'):
    lo=np.min([g['bbox_min_m'] for g in row['source_geometries']],0);hi=np.max([g['bbox_max_m'] for g in row['source_geometries']],0);face=(lo+hi)/2;face[0]=lo[0];direction=np.array([-1.,0,0]);gt=np.eye(4)
   else:
    # Test actual official finger pad sphere, or actual palm primitive box.
    geoms=[g for g in pb[name].findall('geom') if g.get('contype','1')!='0'];g=next((g for g in geoms if g.get('type')=='sphere'),geoms[0]);sz=np.fromstring(g.get('size'),sep=' ');gt=PalmKinematics._local_transform(g);direction=np.array([-1.,0,0]);face=np.zeros(3);face[0]=-sz[0]
   start=gt[:3,:3]@(face+direction*.008)+gt[:3,3];t=fk[name];world=t[:3,:3]@start+t[:3,3];velocity=t[:3,:3]@gt[:3,:3]@(-direction*.02)
   path=f'/World/ContactProbe_{len(probes):03d}';sphere=UsdGeom.Cube.Define(stage,path);sphere.CreateSizeAttr(.004);sphere.CreateDisplayColorAttr([Gf.Vec3f(.9,.15,.1)])
   UsdGeom.XformCommonAPI(sphere).SetTranslate(Gf.Vec3d(*world));body=UsdPhysics.RigidBodyAPI.Apply(sphere.GetPrim());body.CreateVelocityAttr(Gf.Vec3f(*velocity));body.CreateAngularVelocityAttr(Gf.Vec3f(0,0,0))
   PhysxSchema.PhysxRigidBodyAPI.Apply(sphere.GetPrim()).CreateDisableGravityAttr(True);UsdPhysics.MassAPI.Apply(sphere.GetPrim()).CreateMassAttr(.00001)
   UsdPhysics.CollisionAPI.Apply(sphere.GetPrim());PhysxSchema.PhysxContactReportAPI.Apply(sphere.GetPrim()).CreateThresholdAttr(0.)
   targets=[p for p in robot_bodies if str(p.GetPath()).startswith(prefixes[side]+'/') and p.GetName()==name];assert len(targets)==1
   probes.append({'path':path,'side':side,'target_link':name,'target_body':str(targets[0].GetPath()),'initial_position_w':world.tolist(),'initial_velocity_w':velocity.tolist(),'cube_size_m':.004,'mass_kg':.00001,'initial_surface_gap_m':.006})
 # Each probe tests ONE link, including proximal links embedded inside the palm
 # envelope. This is explicit sensor-test isolation, never the regression setup.
 for p in probes:
  filtered=[str(b.GetPath()) for b in robot_bodies if str(b.GetPath())!=p['target_body']]+[x['path'] for x in probes if x['path']!=p['path']]
  UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(p['path'])).CreateFilteredPairsRel().SetTargets([Sdf.Path(x) for x in filtered])
 (output/'contact_probe_initialization.json').write_text(json.dumps(probes,indent=2));return probes

def run(experiment,sim,scene,output,result,probes,events):
 import omni.physics.tensors as tensors
 e=experiment;trace=[];view=tensors.create_simulation_view('numpy');view.set_subspace_roots('/');bodies=view.create_rigid_body_view('/World/ContactProbe_*')
 for n in range(400):
  e.tick(e.command)
  if n%5==0:trace.append({'time_s':e.step*e.dt,'transforms':bodies.get_transforms().tolist(),'velocities':bodies.get_velocities().tolist()})
 result['contact_test_expected_contacts']=result['contacts'].get('expected_contact_headers',0)
 hit={p['target_link']:[] for p in probes}
 for ev in events:
  for p in probes:
   if p['path'] in (ev['actor0'],ev['actor1']):
    other=ev['actor1'] if ev['actor0']==p['path'] else ev['actor0']
    if other==p['target_body']:hit[p['target_link']].append(ev)
 summary={link:{'passed':bool(ev) and max(x['impulse_Ns'] for x in ev)>0 and min(x['separation_m'] for x in ev)>-.001,'contact_reports':len(ev),'minimum_separation_m':min((x['separation_m'] for x in ev),default=None),'max_impulse_Ns':max((x['impulse_Ns'] for x in ev),default=None),'first_contact':ev[0] if ev else None} for link,ev in hit.items()}
 (output/'contact_probe_states.json').write_text(json.dumps({'body_paths':list(bodies.prim_paths),'samples':trace}));(output/'contact_test_results.json').write_text(json.dumps(summary,indent=2));(output/'contact_events.json').write_text(json.dumps(events,indent=2))
 e.screenshot('contact_test',side='right');result['contact_links']=summary;result['contact_all_targets_passed']=len(summary)==22 and all(x['passed'] for x in summary.values())
