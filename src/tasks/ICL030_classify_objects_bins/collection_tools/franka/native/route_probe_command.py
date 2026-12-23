import importlib,controls,strategy
importlib.reload(controls);importlib.reload(strategy);c.__class__=controls.Control
c.preflight_only=True;c.capture=False;c.report={}
if hasattr(c,'out'):del c.out
from pxr import UsdPhysics
roots=[str(p.GetPath()) for p in c.stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
(TASK/'reports/articulation_roots_probe.json').write_text(json.dumps({'roots':roots},indent=2));print('ROOTS',roots,flush=True)
strategy.run(c)
c.preflight_only=False
print('ROUTE_PROBE_DONE',flush=True)
