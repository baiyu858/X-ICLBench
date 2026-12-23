"""Conservative candidate exclusion requested after reach-boundary placement."""
POLICY=dict(revision='exclude_arm_front_goal_boundary_v1',
    arm_base_x_m={'left':-.35,'right':.35},front_half_width_m=.14,
    front_excluded_y_below_m=-.08,physical_validation_required=True,
    scope='sorting placement target candidates; cloth return remains tied to its initial position')
def allowed(xy,side):
 x,y=xy;return not (abs(x-POLICY['arm_base_x_m'][side])<=POLICY['front_half_width_m'] and y<POLICY['front_excluded_y_below_m']-1e-9)
def apply(scene):
 goals={'produce_green':[.36,0.0],'produce_yellow':[.54,0.0],
        'block_red_1':[-.4,.04],'block_red_2':[-.28,.04],
        'block_green':[-.4,-.08],'block_blue':[-.28,-.08]}
 for obj in scene['objects']:
  if obj['name'] in goals:obj['goal_xy']=goals[obj['name']].copy()
  if obj['name']!='sponge':
   assert allowed(obj['goal_xy'],obj['arm']),(obj['name'],obj['goal_xy'])
 scene['goal_workspace_policy']=POLICY.copy()
 return scene
