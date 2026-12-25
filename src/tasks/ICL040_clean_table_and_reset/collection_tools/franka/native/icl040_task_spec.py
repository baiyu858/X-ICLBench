"""ICL040 reference-video task model. No simulated success is manufactured."""
import math

INSTRUCTION = "Stack the plates on the right, group the round objects at upper left, blocks at middle left and produce at lower left; wipe the cleared center and return the cloth to lower right, then return both arms home."

def make_scene():
    # Coordinates are world XY in meters, chosen for the shared Franka table.
    specs = [
        ('plate_bottom','plates',[.16,.20],[.32,.18],.085,.012),
        ('plate_top','plates',[.27,-.04],[.32,.18],.085,.024),
        ('round_blue','round',[-.24,-.10],[-.35,.22],.035,.025),
        ('round_green','round',[-.16,.10],[-.26,.22],.035,.025),
        ('block_red_1','blocks',[-.02,.25],[-.30,.02],.022,.025),
        ('block_red_2','blocks',[.08,-.12],[-.22,-.06],.022,.025),
        ('block_green','blocks',[-.32,.03],[-.31,-.06],.028,.020),
        ('block_blue','blocks',[-.30,.27],[-.39,-.06],.028,.030),
        ('produce_green','produce',[.05,.30],[-.30,-.23],.040,.065),
        ('produce_yellow','produce',[-.25,.18],[-.30,-.33],.040,.050),
        ('cloth','cloth',[.36,-.25],[.36,-.25],.075,.006),
    ]
    return dict(task='ICL040_clean_table_and_reset',instruction=INSTRUCTION,
        reference='ICL040_clean_session_028_head.mp4',
        objects={n:dict(category=c,start_xy=s,goal_xy=g,radius_m=r,goal_bottom_offset_m=z) for n,c,s,g,r,z in specs},
        wipe=dict(bounds_xy=[-.13,-.20,.16,.25],tool_width_m=.10,lane_spacing_m=.065,minimum_coverage=.95,contact_tolerance_m=.003),
        acceptance=dict(goal_xy_tolerance_m=.025,maximum_speed_m_s=.015,stable_seconds=1.,home_joint_tolerance_rad=.04),
        collection=dict(clean=25,hard=25,split_local_ids=True,hard_table_styles=6,hard_light_colors=3,require_native_physics=True))

def linear_contact_reference(start,goal,current,lookahead):
    """A short look-ahead on the segment; planar strokes keep constant Z."""
    delta=[b-a for a,b in zip(start,goal)]
    length=math.sqrt(sum(d*d for d in delta))
    if length<1e-9:return list(goal)
    direction=[d/length for d in delta]
    progress=sum((p-a)*d for p,a,d in zip(current,start,direction))
    progress=min(length,max(0.,progress)+lookahead)
    return [a+progress*d for a,d in zip(start,direction)]

def wipe_path(scene,table_z):
    x0,y0,x1,y1=scene['wipe']['bounds_xy']
    width_x,width_y=scene['wipe'].get('tool_extent_xy_m',[scene['wipe']['tool_width_m']]*2)
    step=scene['wipe']['lane_spacing_m']
    n=max(1,math.ceil((x1-x0-width_x)/step)+1)
    xs=[(x0+x1)/2] if n==1 else [x0+width_x/2+i*(x1-x0-width_x)/(n-1) for i in range(n)]
    points=[]
    for i,x in enumerate(xs):
        ys=[y0+width_y/2,y1-width_y/2]
        if i%2:ys.reverse()
        points.extend([[x,y,table_z] for y in ys])
    passes=int(scene['wipe'].get('passes',1))
    if passes<1:raise ValueError('Wiping passes must be positive')
    result=[point[:] for i in range(passes) for point in (points if i%2==0 else points[::-1])]
    if scene['wipe'].get('collapse_duplicate_waypoints',False):
        result=[point for index,point in enumerate(result) if index==0 or point!=result[index-1]]
    return result

def action_plan(scene,table_z):
    actions=[]
    for name,spec in scene['objects'].items():
        if name=='cloth':continue
        actions.append(dict(kind='physical_pick_place',object=name,arm='right' if spec['category']=='plates' else 'left',goal_xyz=spec['goal_xy']+[table_z+spec['goal_bottom_offset_m']],require_lift_probe=True))
    actions.extend([dict(kind='verify_sorting_and_clear_center'),dict(kind='grasp_cloth',arm='right'),dict(kind='contact_wipe',arm='right',path=wipe_path(scene,table_z)),dict(kind='return_cloth',arm='right',goal_xy=scene['objects']['cloth']['goal_xy']),dict(kind='return_both_arms_home'),dict(kind='stable_final_evaluation')])
    return actions

def evaluate(scene,observations,coverage,home_errors,stack_verified):
    """All poses, speed/stability and contact coverage must come from the simulator.

    coverage: fraction of wipe grid visited by cloth while in physical contact.
    stack_verified: actual plate support and ordering, not a requested target.
    """
    checks={}
    for name,spec in scene['objects'].items():
        obs=observations.get(name,{})
        xy=obs.get('xy',[])
        checks[name]=(len(xy)==2 and all(math.isfinite(v) for v in xy)
            and math.dist(xy,spec['goal_xy'])<=scene['acceptance']['goal_xy_tolerance_m']
            and 0<=obs.get('speed_m_s',float('inf'))<=scene['acceptance']['maximum_speed_m_s']
            and obs.get('stable_seconds',0)>=scene['acceptance']['stable_seconds']
            and obs.get('supported',False) and obs.get('upright',False))
    checks['plate_stack']=stack_verified is True
    checks['wipe_contact_coverage']=math.isfinite(coverage) and scene['wipe']['minimum_coverage']<=coverage<=1
    checks['arms_home']=set(home_errors)=={'left','right'} and all(math.isfinite(v) and 0<=v<=scene['acceptance']['home_joint_tolerance_rad'] for v in home_errors.values())
    return dict(success=all(checks.values()),checks=checks)
