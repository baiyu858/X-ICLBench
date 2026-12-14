from pathlib import Path
import ast,json,hashlib
B=Path('/autodl-fs/data/kangning/icl040_firstframe47_random28_safe_v2_20261116')
P=Path('/autodl-fs/data/kangning/icl040_clean_table_and_reset_20261109/project/ICL040_clean_table_and_reset/run_icl040_episode.py')
source=P.read_text();backup=B/'control/run_episode_before_all_high_carry.py'
if not backup.exists():backup.write_text(source)
if 'carry_obstacle_clearance_m' not in source:
 old="""            if safe_z-float(tool[2])>float(motion.get('skip_clearance_below_m',-1.)):"""
 new="""            carry_floor=None
            if 'carry_obstacle_clearance_m' in spec:
                obstacle_top=max([table_z]+[float(corners(other)[:,2].max()) for other in objects if other!=name])
                carry_floor=max(table_z+float(spec.get('minimum_carry_bottom_height_m',0.)),obstacle_top+float(spec['carry_obstacle_clearance_m']))
                safe_z=max(safe_z,float(tool[2])+carry_floor-float(current_bounds[:,2].min()))
                log('carry_clearance_target',object=name,object_bottom_target_m=carry_floor,obstacle_top_m=obstacle_top)
            if safe_z-float(tool[2])>float(motion.get('skip_clearance_below_m',-1.)):"""
 assert source.count(old)==1;source=source.replace(old,new)
 old="            yield from object_move_steps(side,[destination[0],destination[1],safe_z],name+'_transfer')"
 new="""            for _ in object_move_steps(side,[destination[0],destination[1],safe_z],name+'_transfer'):
                if carry_floor is not None:
                    actual_bottom=float(corners(name)[:,2].min())
                    if actual_bottom<carry_floor-.015:
                        raise RuntimeError(name+': carried object dipped below reserved obstacle clearance')
                yield"""
 assert source.count(old)==1;source=source.replace(old,new)
 ast.parse(source);P.write_text(source)
manifestpath=B/'plan/candidate_manifest.json';manifest=json.loads(manifestpath.read_text())
paths=[Path(e['scene']) for e in manifest['entries']]+[B/'plan/pilot_scene.json']
backup=B/'control/goals_and_heights_before_all_high_carry.json'
if not backup.exists():backup.write_text(json.dumps({str(p):json.loads(p.read_text()) for p in paths},indent=2))
for p in paths:
 scene=json.loads(p.read_text());names=[]
 for o in scene['objects']:
  if o['name']=='sponge':continue
  plate=o['name'] in ('plate_bottom','plate_top')
  o.update(lift_height_m=.25 if plate else .20,transfer_above_destination_m=.25 if plate else .20,
           minimum_carry_bottom_height_m=.22 if plate else .18,carry_obstacle_clearance_m=.06)
  names.append(o['name'])
 scene['motion']['vertical_lift_objects']=names
 scene['motion']['vertical_release_objects']=names
 scene['motion']['vertical_release_max_joint_velocity_rad_s']=.4
 scene['motion']['high_carry_revision']='all_sorting_objects_above_obstacles_v1'
 p.write_text(json.dumps(scene,indent=2))
for e in manifest['entries']:e['scene_sha256']=hashlib.sha256(Path(e['scene']).read_bytes()).hexdigest()
manifest['high_carry_revision']='all_sorting_objects_above_obstacles_v1'
manifestpath.write_text(json.dumps(manifest,indent=2))
for n in ('logs','jobs','leases','attempts','review'):(B/n).mkdir(exist_ok=True)
print('75 candidates and pilot updated: 20cm lift, dishes 25cm; 6cm obstacle clearance checked during carry; pending physics validation.')
