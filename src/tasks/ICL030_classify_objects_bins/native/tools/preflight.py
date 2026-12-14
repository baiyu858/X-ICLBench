"""Read official and package references before each implementation/launch stage."""
from xiclbench.paths import expand_path
from pathlib import Path
import hashlib, json, datetime
ROOT = Path(__file__).resolve().parents[2]
BASE = Path(expand_path('${XICLBENCH_SHARED_ROOT}'))
REFERENCES = [Path(expand_path('${ROBODOJO_SOURCE_ROOT}/task/RoboDojo/tasks')) / n for n in ('classify_objects.py', 'classify_objects_by_language.py')] + [BASE / 'shared_runtime' / n for n in ('official_scene.py', 'native_curobo.py', 'camera_profile.py', 'synchronized_parquet.py', 'background_randomization.py')] + [BASE / 'task_packages/T32_sort_blocks_size/tools' / n for n in ('t32_motion.py', 't32_isaac_episode.py', 't32_success.py')]
REFERENCES += [BASE / 'shared_runtime' / n for n in ('gpu_identity.py', 'hard_scene.py', 'hard_lighting.py', 'clutter_selection.py', 'hard_scene_usd.py')]
REFERENCES += [BASE / 'task_packages/T01_pick_place_block/tools/run_p00_oracle.py']

def check(output):
    output = Path(output)
    output.resolve().relative_to(ROOT)
    results = []
    for p in REFERENCES:
        data = p.read_bytes()
        results.append({'path': str(p), 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)})
    packages = sorted((p.name for p in (BASE / 'task_packages').iterdir() if p.is_dir()))
    report = {'checked_at': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(), 'task_packages': packages, 'references': results, 'reuse': {'official': 'inherit ClassifyObjectsByLanguageCommon including run_reward/get_score; use official baskets/figurine/pen/watch and official scene', 'T32': 'complete-route preflight, measured obstacle proxies, motion feedback; no reward override reused'}, 'write_root': str(ROOT), 'originals_read_only': True}
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    return report
if __name__ == '__main__':
    check(ROOT / 'docs/latest_preflight.json')
