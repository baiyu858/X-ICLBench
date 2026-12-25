hp,hR=c.hand('right');c.linear('right',hp-hR[:,2]*.055,hR,'right_linear_retreat',tcp=False,duration=.3)
c.path('right',c.rm.planner[c.robots['right'].robot_name].plan_joint(c.rm.get_joint(c.robots['right'])[0],c.home['right']),'right_home',duration=.3,speed=2.0);c.tick('right_final_stability',61)
(TASK/'reports/right_servo_physical_result.json').write_text(json.dumps({'tube':c.state('tube1'),'contact':c.report.get('contact_insertions')},indent=2));print('RIGHT_SERVO_SUCCESS',json.dumps(c.state('tube1')),flush=True)
