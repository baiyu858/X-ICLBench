from pathlib import Path
import json,ast,hashlib
B=Path('/autodl-fs/data/kangning/icl040_firstframe47_random28_safe_v2_20261116')
P=Path('/autodl-fs/data/kangning/icl040_clean_table_and_reset_20261109/project/ICL040_clean_table_and_reset/run_icl040_episode.py')
s=P.read_text();backup=B/'control/run_episode_before_collision_speed_v2.py'
if not backup.exists():backup.write_text(s)
def rep(a,b):
 global s
 assert s.count(a)==1,a[:100];s=s.replace(a,b)
if 'active_sorting_objects=set()' not in s:
 rep("        def pick_place_steps(spec):", """        active_sorting_objects=set()
        object_guard_reference={name:object_pose(name)[0].copy() for name in objects}
        def pick_place_steps(spec):""")
 rep("            name=spec['name'];kind=spec['category'];side=spec['arm']", "            name=spec['name'];kind=spec['category'];side=spec['arm']\n            active_sorting_objects.add(name)")
 rep("for other in objects if other!=name])", "for other in objects if other!=name and other not in active_sorting_objects])")
 rep("            if not check['passed']:raise RuntimeError(name+': placement failed '+str(error))", """            if not check['passed']:raise RuntimeError(name+': placement failed '+str(error))
            object_guard_reference[name]=object_pose(name)[0].copy()
            active_sorting_objects.discard(name)""")
 rep("            def execute_wave(specs):\n                nonlocal phase", """            def execute_wave(specs):
                nonlocal phase
                # Park an idle arm only if its current TCP lies in the next
                # task's carry corridor. Separate same-side tasks retain pose.
                if len(specs)==1 and len(arms)>1:
                    idle='right' if specs[0]['arm']=='left' else 'left'
                    lo,hi=corridor(specs[0]);tcp_xy=arr(hand(idle)[0][0])[:2]
                    if bool(np.all(tcp_xy>=lo-.10) and np.all(tcp_xy<=hi+.10)):go_home(idle)""")
 rep("                        if len(specs)>1:\n                            gap=", "                        if len(arms)>1:\n                            gap=")
 rep("                        phase='dependency_sorting: '", """                        if motion.get('guard_non_target_displacement',False):
                            for other,reference in object_guard_reference.items():
                                if other in active_sorting_objects:continue
                                displacement=float(np.linalg.norm(object_pose(other)[0]-reference))
                                if displacement>float(motion.get('non_target_displacement_limit_m',.03)):
                                    report.setdefault('item_checks',[]).append(dict(object=other,passed=False,reason='non_target_object_displaced',displacement_m=displacement))
                                    raise RuntimeError('Unintended object displacement: '+other+' '+str(displacement))
                        phase='dependency_sorting: '""")
 rep("                for side in sorted({spec['arm'] for spec in specs}):go_home(side)", """                if not motion.get('keep_arms_between_dependency_waves',False):
                    for side in sorted({spec['arm'] for spec in specs}):go_home(side)""")
 # Return arms once after sorting, before cloth operation.
 rep("        elif motion.get('parallel_sorting',False) and sorting_specs:", """            for side in arms:
                if side!='right' or not motion.get('skip_right_home_before_cloth',False):go_home(side)
        elif motion.get('parallel_sorting',False) and sorting_specs:""")
 ast.parse(s);P.write_text(s)
manifestpath=B/'plan/candidate_manifest.json';m=json.loads(manifestpath.read_text())
for p in [Path(e['scene']) for e in m['entries']]+[B/'plan/pilot_scene.json']:
 scene=json.loads(p.read_text());scene['motion'].update(curobo_time_scale=1.0,keep_arms_between_dependency_waves=True,guard_non_target_displacement=True,non_target_displacement_limit_m=.03)
 p.write_text(json.dumps(scene,indent=2))
for e in m['entries']:e['scene_sha256']=hashlib.sha256(Path(e['scene']).read_bytes()).hexdigest()
m['scheduling_revision']='dependency_guard_displacement_and_home_optimization_v2';manifestpath.write_text(json.dumps(m,indent=2))
for n in ('logs','leases','jobs','attempts','review'):(B/n).mkdir(exist_ok=True)
print('Prepared: no incidental object displacement accepted; restore 1.0 travel timing; skip redundant home; exclude carried objects from table obstacle heights.')
