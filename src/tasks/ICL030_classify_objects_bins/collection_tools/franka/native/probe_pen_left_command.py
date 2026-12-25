import importlib,json
import strategy
importlib.reload(strategy)
assert not c.capture
c.preflight_only=True;c.report={}
try:strategy.run(c,labels=['cat1_1'],arms={'cat1_1':'left'})
finally:c.preflight_only=False
(c.TASK/'reports/pen_left_full_route_probe.json').write_bytes((c.TASK/'reports/route_preflight_probe.json').read_bytes())
