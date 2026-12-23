"""Run one frozen ICL011 sample with the independently validated LJX controller."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import traceback

from core.common.franka.collection_tools.frozen_case import load_case, runtime_paths
from franka_config import load_task_bundle


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(workspace, row, bundle):
    from shared_runtime.asset_paths import asset_root

    common = bundle['common']
    effective = row['effective_scene']
    origin = Path(effective['source_path'])
    source_layout=Path(row['assets'].get('source_layout',origin/'source_layout.json'))
    source_result=Path(row['assets'].get('source_result',origin/'result.json'))
    if digest(source_layout) != effective['source_layout_sha256']:
        raise ValueError('Original sample layout changed')
    if digest(source_result) != row['source_result_sha256']:
        raise ValueError('Original sample result changed')
    if effective['source_layout'] != json.loads(source_layout.read_text()):
        raise ValueError('The effective case does not refer to the original layout')
    for label, binding in effective['asset_bindings'].items():
        binding['runtime_path'] = row['assets'][label]
    table = effective['effective_layout']['Table']
    table.update(scale=common['table']['size_m'],default_pos=common['table']['center_m'])
    case = effective['source_episode']
    prepared = workspace/'inputs/franka'/case
    prepared.mkdir(parents=True)
    (prepared/'effective_scene.json').write_text(json.dumps(effective,indent=2)+'\n')
    source = workspace/'source/x5'/case
    source.mkdir(parents=True)
    shutil.copy2(source_result,source/'result.json')
    shutil.copy2(source_layout,source/'source_layout.json')
    assets = asset_root(Path(os.environ['ROBODOJO_ROOT']))
    shared = workspace/'assets/shared'
    shared.mkdir(parents=True)
    (shared/'Assets').symlink_to(assets,target_is_directory=True)
    return assets,case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',type=int,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--franka-config',type=Path,required=True)
    parser.add_argument('--case',type=int,required=True)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--preflight',action='store_true')
    args = parser.parse_args()
    variant = Path(__file__).resolve().parent
    task = variant.parents[3]
    plan,row = load_case(args.plan.resolve(),args.case,task)
    bundle = load_task_bundle(config_path=args.franka_config)
    if bundle['common']['_sha256'] != plan['franka_config_sha256']:
        raise ValueError('The registered sample requires the public Franka hardware')
    repo = runtime_paths()
    workspace = args.out.parent/'staged_task'
    workspace.mkdir(parents=True)
    for name in ('code','configs'):
        (workspace/name).symlink_to(variant/name,target_is_directory=True)
    runtime = workspace/'runtime'
    runtime.mkdir()
    assets,case = prepare(workspace,row,bundle)
    os.environ['FRANKA_CONFIG'] = str(args.franka_config.resolve())
    os.environ['ROBODOJO_ASSET_ROOT'] = str(assets)
    motion = task.parent/'ICL035_fill_pen_holder/collection_tools/franka/native'
    launch = task.parent/'ICL059_push_T/collection_tools/franka/native'
    sys.path[:0] = [str(variant/'code'),str(variant),str(motion),str(launch)]
    from icl059_launch import configure_native_asset_paths, launch_app

    if args.preflight:
        print(f'Validated the frozen {case} layout and charger and socket assets')
        return 0
    app = launch_app(repo,args.gpu,runtime/'kit.log')
    try:
        configure_native_asset_paths(assets)
        context = dict(TASK=workspace,RUNTIME=runtime,selected_case=case,app=app,route_variant=0)
        initialize = variant/'code/initialize_pilot.py'
        exec(compile(initialize.read_text(),str(initialize),'exec'),context)
        from batch_runtime import run
        import validate_pilot

        run(context,case,args.out)
        validate_pilot.T = workspace
        validate_pilot.validate(args.out)
        result_path = args.out/'result.json'
        result = json.loads(result_path.read_text())
        if not result['robot_task_success']:
            raise RuntimeError('Physical charger insertion failed')
        result.update(independent_task_success=True,writers_closed=True,accepted=True)
        result_path.write_text(json.dumps(result,indent=2)+'\n')
        (args.out/'writers_closed.json').write_text(json.dumps({'frames':result['frames'],'errors':[]})+'\n')
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    app.close(wait_for_replicator=False,skip_cleanup=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
