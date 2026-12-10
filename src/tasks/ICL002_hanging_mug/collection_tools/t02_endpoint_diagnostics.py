"""Observe cuRobo's existing endpoint test without changing planner results."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import json
from pathlib import Path

def append_diagnostic(output, record):
    try:
        with (Path(output) / 'planning_collision_diagnostics.jsonl').open('a') as stream:
            stream.write(json.dumps(record, default=str) + '\n')
    except Exception:
        pass

def observe_graph_endpoints(graph, output):
    """Record the FIRST feasibility mask in each native _find_path_impl call.

    cuRobo tests interleaved [start0, goal0, start1, goal1, ...] there.
    Reuse that exact result: do not call collision kernels a second time or
    replace/relax any constraint. Attribute only endpoint feasibility, not an
    unproven collision pair (the mask also includes other constraints).
    """
    if getattr(graph, '_t02_endpoint_observer', False):
        return
    find = graph._find_path_impl
    check = graph.check_samples_feasibility
    graph._t02_endpoint_observer = True
    graph._t02_endpoint_context = {}
    graph._t02_waiting_endpoint_mask = False

    def checked(samples, *args, **kwargs):
        mask = check(samples, *args, **kwargs)
        if graph._t02_waiting_endpoint_mask:
            graph._t02_waiting_endpoint_mask = False
            try:
                values = mask.detach().reshape(-1).cpu().tolist()
                if not all(values):
                    append_diagnostic(output, dict(kind='graph_endpoint_infeasible', **graph._t02_endpoint_context, start_feasible=values[0::2], goal_feasible=values[1::2], endpoint_joints_rad=samples.detach().cpu().tolist(), interpretation='native joint/self/world constraints; collision pair not identified'))
            except Exception:
                pass
        return mask

    def found(*args, **kwargs):
        graph._t02_waiting_endpoint_mask = True
        try:
            return find(*args, **kwargs)
        finally:
            graph._t02_waiting_endpoint_mask = False
    graph.check_samples_feasibility = checked
    graph._find_path_impl = found
