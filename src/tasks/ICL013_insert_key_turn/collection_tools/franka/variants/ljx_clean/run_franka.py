"""Collect the frozen ICL013 Clean case with the L20 LJX key controller."""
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


def stage_case(variant, workspace, row, common, config):
    from shared_runtime.asset_paths import asset_root

    root = asset_root(Path(os.environ['ROBODOJO_ROOT']))
    key = root/'Object/RoboDojo/Rigid/key/00000'
    for name, digest in row['key_sha256'].items():
        if hashlib.sha256((key/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Shared key asset differs from the verified case: {key/name}')

    effective = row['effective_scene']
    effective['hardware_authority']['path'] = str(config)
    effective['asset_root'] = str(root)
    effective['effective_layout']['Table'].update(
        scale=common['table']['size_m'], default_pos=common['table']['center_m'])
    case = effective['source_episode']
    prepared = workspace/'inputs/franka'/case
    prepared.mkdir(parents=True)
    (prepared/'effective_scene.json').write_text(json.dumps(effective, indent=2)+'\n')
    source = workspace/'source/x5'/case
    source.mkdir(parents=True)
    for label, name in (
        ('source_result', 'result.json'), ('stand', 'key_stand.usda'),
        ('padlock', 'padlock_scene.usda'),
    ):
        shutil.copyfile(row['assets'][label], source/name)
    if row.get('hard_source_files'):
        for filename,label in row['hard_source_files'].items():
            shutil.copyfile(row['assets'][label],source/filename)
        reports=workspace/'reports'
        reports.mkdir()
        shutil.copyfile(row['assets']['hard_audit'],reports/'hard_asset_audit.json')
        from collection_pipeline.resource_paths import expand_config
        audit=expand_config(json.loads(Path(row['assets']['hard_audit']).read_text()))
        manifest=json.loads(Path(row['assets']['hard_manifest']).read_text())
        task_root=variant.parents[3]
        records={str((task_root/entry['path']).resolve()):entry for entry in manifest['files']}
        hashes={str(Path(value).resolve()):row['asset_sha256'][label] for label,value in row['assets'].items()}
        roots={}
        for binding in audit['resolved']:
            binding_root=Path(binding['destination']).resolve()
            dependencies={}
            def visit(path):
                key=str(path.resolve())
                if key in dependencies:
                    return
                dependencies[key]=hashes[key]
                for relative in records.get(key,{}).get('references',{}).values():
                    visit(path.parent/relative)
            visit(binding_root)
            entries=[dict(path=path,sha256=sha) for path,sha in sorted(dependencies.items())]
            digest=hashlib.sha256(json.dumps(entries,sort_keys=True).encode()).hexdigest()
            roots[binding['source']]=dict(resolved_path=str(binding_root),sha256=binding['sha256'],
                scenes=[case],relocated_dependencies=entries,dependency_manifest_sha256=digest)
        closure=dict(complete=True,verified_scenes=1,verified_scene_ids=[case],roots=roots)
        (reports/'hard_asset_dependency_closures_20261130.json').write_text(json.dumps(closure,indent=2)+chr(10))
    shared = workspace/'assets/shared'
    shared.mkdir(parents=True)
    (shared/'Assets').symlink_to(root, target_is_directory=True)

    code = workspace/'code'
    code.mkdir()
    for path in sorted((variant/'code').glob('*.py')):
        (code/path.name).symlink_to(path)
    native = variant.parents[1]/'native'
    for module in json.loads((variant/'configs/native_modules.json').read_text()):
        name = f'{module}.py'
        (code/name).symlink_to(native/name)

    configs = workspace/'configs'
    configs.mkdir()
    for name in ('motion_recipe.json', 'collection_policy.json'):
        (configs/name).symlink_to(Path(row['assets']['motion_recipe']) if name=='motion_recipe.json' and 'motion_recipe' in row['assets'] else variant/'configs'/name)
    (configs/'acceptance_policy.json').symlink_to(native/'configs/acceptance_policy.json')
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--franka-config', type=Path, required=True)
    parser.add_argument('--case', type=int, required=True)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    variant = Path(__file__).resolve().parent
    plan, row = load_case(args.plan.resolve(), args.case, variant.parents[3])
    config = args.franka_config.resolve()
    common = load_task_bundle(config_path=config)['common']
    if common['_sha256'] != plan['franka_config_sha256']:
        raise ValueError('The registered sample requires the verified shared Franka hardware')

    repo = runtime_paths()
    workspace = args.out.parent/'staged_task'
    case = stage_case(variant, workspace, row, common, config)
    os.environ['FRANKA_CONFIG'] = str(config)
    sys.path[:0] = [str(workspace/'code'), str(variant)]
    from icl059_launch import launch_app

    if args.preflight:
        from qualification_scope import signature

        recipe = json.loads((workspace/'configs/motion_recipe.json').read_text())
        signature(workspace, recipe, common['_sha256'], case, row['effective_scene'])
        print(f'Validated the frozen {case} layout, key, stand and articulated padlock')
        return 0

    runtime = workspace/'runtime'
    runtime.mkdir()
    app = launch_app(repo, args.gpu, runtime/'kit.log')
    result_path = args.out/'result.json'
    try:
        context = dict(TASK=workspace, RUNTIME=runtime, source_case=case, app=app)
        entry = workspace/'code/initialize_scene.py'
        exec(compile(entry.read_text(), str(entry), 'exec'), context)
        from contact_diagnostics import arm
        from runtime_source_identity import load
        import validate_sample

        arm(context)
        identity = {}
        for name in (
            'side_presentation', 'interarm_geometry', 'paired_pickup_parking',
            'contact_acceptance', 'key_control',
        ):
            module, identity[name] = load(workspace, name)
        control = module.KeyControl(context)
        context['control'] = control
        control.runtime_source_identity = identity
        control.contact_probe.initialize_tensor_views()
        if not control.contact_probe.tensor_views:
            raise RuntimeError('Could not create measured finger contact views')

        error = None
        try:
            control.begin_recording(args.out)
            control.run_task()
        except Exception as exc:
            error = repr(exc)
            raise
        finally:
            if control.capture:
                control.finish_recording(error)

        validate_sample.T = workspace
        proof = validate_sample.run(args.out)
        if not proof['passed']:
            raise RuntimeError('Independent key collection validation failed')
        result = json.loads(result_path.read_text())
        if result.get('writer_close_failures'):
            raise RuntimeError('Key collector writer closure failed')
        closed = {'frames': result['frames'], 'errors': []}
        (args.out/'writers_closed.json').write_text(json.dumps(closed)+'\n')
        result.update(status='completed', independent_task_success=True, writers_closed=True, accepted=True)
        result_path.write_text(json.dumps(result, indent=2)+'\n')
    except Exception as exc:
        if result_path.is_file():
            result = json.loads(result_path.read_text())
            result.update(status='failed', accepted=False, error=repr(exc))
            result_path.write_text(json.dumps(result, indent=2)+'\n')
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    app.close(wait_for_replicator=False, skip_cleanup=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
