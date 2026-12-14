"""Replay verified episodes in one warm RoboDojo scene on a single physical GPU."""
import argparse
import json
import os
from pathlib import Path
import sys

import collect_episode as native
from human_sweep_expert import HumanSweepEpisode
from task_packages.T32_sort_blocks_size.tools.t32_persistent import T32Session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',type=int,required=True)
    parser.add_argument('--replay',type=Path,nargs='+',required=True)
    parser.add_argument('--output-root',type=Path,required=True)
    parser.add_argument('--physics-only',action='store_true')
    args = parser.parse_args()
    args.output_root.resolve().relative_to(native.ROOT)
    native.Episode = HumanSweepEpisode
    session = T32Session()
    status = 0
    for path in args.replay:
        path = path.resolve()
        path.relative_to(native.ROOT)
        result = json.loads((path/'result.json').read_text())
        index = result['layout_id']
        output = args.output_root/f'episode_{index:03d}'
        invocation = ['--gpu',str(args.gpu),'--layout-id',str(index),'--output',str(output),
                      '--replay',str(path)]
        if not args.physics_only:
            invocation.append('--record')
        code = native.main(invocation,session=session)
        print(f'Bundle capture {index:03d} exited {code}',flush=True)
        if code:
            status = code
            break

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)


if __name__=='__main__':
    main()
