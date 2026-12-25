"""Plan and execute physics trials using one clean scene without recording."""
import argparse
import json
import os
from pathlib import Path
import sys

import collect_episode as native
from human_sweep_expert import HumanSweepEpisode
from task_packages.T32_sort_blocks_size.tools.t32_persistent import T32Session


def run_trial(gpu, request, session):
    physics = Path(request['physics_output']).resolve()
    physics.relative_to(native.ROOT)
    return native.main(['--gpu',str(gpu),'--layout-id',str(request['layout_id']),
                        '--output',str(physics),*request['physics_options']],session=session)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',type=int,required=True)
    parser.add_argument('--layout-id',type=int)
    parser.add_argument('--physics-output',type=Path)
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('physics_options',nargs=argparse.REMAINDER)
    args = parser.parse_args()
    # AppLauncher appends Kit options to sys.argv. A wrapper's option
    # separator would hide those options, including portable root and GPU.
    sys.argv[:] = [sys.argv[0]]
    flags = args.physics_options
    if flags and flags[0]=='--':
        flags = flags[1:]
    if args.manifest:
        if any(value is not None for value in (args.layout_id,args.physics_output)) or flags:
            parser.error('select either a work manifest or a single trial')
        manifest = args.manifest.resolve()
        manifest.relative_to(native.ROOT)
        requests = json.loads(manifest.read_text())
        if not isinstance(requests,list) or not requests:
            parser.error('the manifest must contain at least one trial')
    else:
        if args.layout_id is None or args.physics_output is None:
            parser.error('a single trial requires the layout ID and a physics output')
        requests = [dict(layout_id=args.layout_id,physics_output=args.physics_output,
                         physics_options=flags)]
    native.Episode = HumanSweepEpisode
    session = T32Session()
    code = 0
    for request in requests:
        status = run_trial(args.gpu,request,session)
        print(f'Layout {request["layout_id"]:03d} exited {status}',flush=True)
        code = code or status
        if session.broken:
            break
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__=='__main__':
    main()
