import importlib,json,traceback
import strategy
importlib.reload(strategy)
assert not c.capture
c.report={};c.held=None
try:
 strategy.run(c,labels=['cat1_1'],arms={'cat1_1':'left'})
 d={'passed':True,'report':c.report,'states':c.state()}
except Exception:
 d={'passed':False,'error':traceback.format_exc(),'report':c.report,'states':c.state()}
finally:c.held=None
(c.TASK/'reports/pen_physical_probe.json').write_text(json.dumps(d,indent=2));print(json.dumps({'passed':d['passed'],'error':d.get('error'),'grasp_checks':c.report.get('grasp_checks')}),flush=True)
