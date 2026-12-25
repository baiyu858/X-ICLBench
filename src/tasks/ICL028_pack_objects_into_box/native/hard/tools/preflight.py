"""Read and hash official and related implementations before each work stage."""
from xiclbench.paths import expand_path
from pathlib import Path
import argparse, datetime, hashlib, json
ROOT = Path(__file__).resolve().parents[3]
BASE = Path(expand_path('${XICLBENCH_SHARED_ROOT}'))
ICL030 = Path(expand_path('${XICLBENCH_WORKSPACE}/ICL030_classify_objects_bins'))
REFERENCES = [Path(expand_path('${ROBODOJO_ROOT}/task/RoboDojo/tasks/pack_objects_into_box.py')), Path(expand_path('${ROBODOJO_ROOT}/task/RoboDojo/config/pack_objects_into_box.yml')), BASE / 'task_packages/T32_sort_blocks_size/tools/t32_motion.py', BASE / 'task_packages/T32_sort_blocks_size/tools/t32_success.py', BASE / 'task_packages/T01_pick_place_block/tools/run_p00_oracle.py', BASE / 'shared_runtime/official_scene.py', BASE / 'shared_runtime/camera_profile.py', BASE / 'shared_runtime/native_curobo.py']
REFERENCES += [ICL030 / p for p in ('src/expert.py', 'src/success.py', 'src/recording.py', 'tools/launch.py', 'tools/check_isolation.py', 'automation/supervisor.py')]
REFERENCES += [BASE / 'shared_runtime' / n for n in ('hard_scene.py', 'hard_lighting.py', 'clutter_selection.py', 'hard_scene_usd.py', 'table_appearance.py')]
REFERENCES += [ICL030 / p for p in ('src/hard_profile.py', 'automation/hard_collector.py')]

def check(output, stage='launch', problem=None):
    output = Path(output).resolve()
    output.relative_to(ROOT)
    records = []
    for p in REFERENCES:
        data = p.read_bytes()
        records.append({'path': str(p), 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)})
    report = {'checked_at': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(), 'stage': stage, 'problem': problem, 'references': records, 'write_root': str(ROOT), 'reuse': {'official': 'TaskEnv, RewardManager containment primitives; original four-object reward is NOT ICL028 success', 'T32': 'whole-route preflight and measured payload/obstacle checks', 'ICL030': 'read-only filesystem isolation, complete finger envelopes, low release, synchronization, recovery'}, 'hard_enabled': True, 'max_physical_gpus': 4}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    return report
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', required=True)
    parser.add_argument('--problem')
    args = parser.parse_args()
    report = check(ROOT / 'reports' / ('preflight_' + args.stage + '.json'), args.stage, args.problem)
    print(json.dumps({'stage': args.stage, 'checked_references': len(report['references'])}))
