"""Resume the unchanged 1417-frame scene after the pre-motion code assertion."""
assert not c.capture and c.frames == 1417
qualified = TASK / 'runtime/qualification/clean/episode072'
assert c.out == qualified and c.effective['delivery_relative'] == 'clean/episode072'
prior = json.loads((qualified / 'implementation_error_before_resume.json').read_text())
assert prior['error'] == 'AssertionError()' and not prior['accepted']
raw = (qualified / 'trajectory.jsonl').read_bytes()
fix = json.loads((TASK / 'reports/third_deeper_purchase_implementation_fix_v104.json').read_text())
assert hashlib.sha256(raw).hexdigest() == fix['prefix_trace_sha256']
for i in range(2):
    metric = c.metric(i)
    assert metric['depth_m'] >= .008 and metric['xy_m'] < .003 and metric['axis_deg'] < 15
route = hotload.load('resume_clean072_v104', TASK / 'code/third_live_feedback_v102.py')
c.report.pop('error', None)
c.report.pop('traceback', None)
c.report['implementation_recovery'] = fix
(qualified / 'resumed_code_sha256.json').write_text(json.dumps({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (TASK / 'code').glob('*.py')}, indent=2))
c.diagnostic_mode = True
c.diagnostic_trace = (qualified / 'trajectory.jsonl').open('a')
start = time.perf_counter()
try:
    route.run_final_pair(c, pickup_offset_m=-.002, entry_depth_m=.006)
    c.report.update(accepted=True, final_pairs=[c.metric(i) for i in range(3)], frames=c.frames,
                    duration_s=c.frames / 30, wall_s=prior['wall_s'] + time.perf_counter() - start,
                    recovery_wall_s=time.perf_counter() - start,
                    home_measured={s: np.asarray(rm.get_joint(ro)[0]).tolist() for s, ro in robots.items()},
                    home_targets={s: q.tolist() for s, q in home.items()})
except BaseException as exc:
    c.report.update(accepted=False, error=repr(exc), traceback=traceback.format_exc(), frames=c.frames,
                    recovery_wall_s=time.perf_counter() - start)
    raise
finally:
    c.diagnostic_mode = False
    c.diagnostic_trace.close()
    c.save()
