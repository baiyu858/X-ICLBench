import importlib,importlib.util,json,time,numpy as np
importlib.invalidate_caches()
def load_local(name):
 spec=importlib.util.spec_from_file_location('icl012_'+name,TASK/'code'/f'{name}.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
controller=load_local('control');strategy=load_local('strategy');c=controller.Control(globals());c.reset('clean/episode_024');before=c.pose('tube1')[0].copy();started=time.monotonic();error=None
try:
 info=strategy.prepare_pickup(c,'right','tube1');print('AUTOMATIC_PICKUP_CHOICE',c.report['pickup_choices'],flush=True)
 c.path('right',info['path'],'diagnostic_approach',duration=.4,speed=2.)
 c.linear('right',info['contact'],info['R'],'diagnostic_descend',duration=.55,plan_override=info['down'])
 c.grips['right']=0.;c.tick('diagnostic_grasp',9)
 c.linear('right',info['contact']+np.array([0,0,.17]),info['R'],'diagnostic_lift',duration=.65,plan_override=info['up'])
 lift=float(c.pose('tube1')[0][2]-before[2]);assert lift>.06,lift
except Exception as exc:
 error=repr(exc);lift=float(c.pose('tube1')[0][2]-before[2])
 if getattr(c,'poisoned',None):raise
report={'source':'clean/episode_024','status':'lifted' if error is None else 'rejected','error':error,'lift_m':lift,'report':c.report,'wall_s':time.monotonic()-started,'frames':c.frames}
(TASK/'reports/layout024_automatic_pickup_probe.json').write_text(json.dumps(report,indent=2));print('AUTOMATIC_PICKUP_DONE',json.dumps(report),flush=True)
