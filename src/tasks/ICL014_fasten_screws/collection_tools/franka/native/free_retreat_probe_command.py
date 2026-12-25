assert not c.capture
began=time.perf_counter();before=[c.metric(i) for i in range(3)];hp,hr=c.hand('right')
c.move('right',hp+[0,0,.06],hr,'free_retreat_probe',tcp=False)
c.run_path('right',c.rm.planner[c.robots['right'].robot_name].plan_joint(c.rm.get_joint(c.robots['right'])[0],c.home['right']),'free_home_probe')
(RUNTIME/'free_retreat_probe.json').write_text(json.dumps({'passed':True,'wall_s':time.perf_counter()-began,'before':before,'after':[c.metric(i) for i in range(3)]},indent=2))
