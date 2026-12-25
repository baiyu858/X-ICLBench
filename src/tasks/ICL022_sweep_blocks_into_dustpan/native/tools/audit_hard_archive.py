"""Verify the completed ICL022 Hard archive against the 75 frozen source rows."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math

from collect_hard import ARCHIVE, MANIFEST, REPORT, archived, file_hash
from validate_clean import CAMERAS

REQUIRED = {'action.parquet','camera_pose.parquet','control_250hz.jsonl','depth.parquet',
            'ee_delta.parquet','ee_pose.parquet','joint.parquet','layout.json','source_layout.json',
            'hard_scene.json','hard_scene_overrides.usda','distractor_catalog.json','result.json',
            'modalities.json','object_state_30hz.jsonl','video_frames.jsonl','acceptance.json',*CAMERAS}


def inspect(source, full_hash):
    acceptance=archived(source)
    if acceptance is None:
        return None
    root=ARCHIVE/acceptance['archive']
    manifest=json.loads((root/'file_sha256.json').read_text())
    files={path.name for path in root.iterdir() if path.is_file()}
    if not REQUIRED<=manifest.keys() or files!={*manifest,'file_sha256.json'}:
        raise ValueError(f'{root}: archived file set differs from the hashed capture')
    if full_hash:
        for name,expected in manifest.items():
            if file_hash(root/name)!=expected:
                raise ValueError(f'{root/name}: archive checksum differs from capture')
    result=json.loads((root/'result.json').read_text())
    correction=result.get('layout_adjustment')
    if correction:
        distance=max(math.hypot(*shift) for shift in [correction['translation_m'],
                     *correction.get('object_translations_m',{}).values()])
        acceptance={**acceptance,'layout_correction_m':distance}
    return acceptance


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-bytes',action='store_true')
    parser.add_argument('--allow-partial',action='store_true')
    args=parser.parse_args()
    inputs=json.loads(MANIFEST.read_text())
    sources=inputs['episodes']
    if inputs['errors'] or len(sources)!=75 or len({row['source_id'] for row in sources})!=75:
        raise ValueError('Expected exactly 75 unique, extracted human sources')
    present={path.name for path in ARCHIVE.iterdir()}
    existing=[row for row in sources if f"episode_{row['index']:03}" in present]
    with ThreadPoolExecutor(3 if args.verify_bytes else 1) as pool:
        accepted=[row for row in pool.map(lambda source: inspect(source,args.verify_bytes),existing) if row]
    missing=sorted(set(range(75))-{row['index'] for row in accepted})
    archive_index=json.loads((ARCHIVE/'index.json').read_text())
    if (not args.allow_partial or not missing) and [r['source_id'] for r in archive_index['episodes']]!=[r['source_id'] for r in accepted]:
        raise ValueError('NAS index and accepted archive directories differ')
    report=dict(expected=75,accepted=len(accepted),missing=missing,file_content_verified=args.verify_bytes,
                five_camera_videos=5*len(accepted),partitions=dict(Counter(row['split'] for row in accepted)),
                lighting=dict(Counter(row['lighting']['color_name'] for row in accepted)),
                corrections_m={f"{row['index']:03}":row['layout_correction_m']
                               for row in accepted if 'layout_correction_m' in row})
    path=REPORT/'archive_audit.json'
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False),flush=True)
    return 0 if not missing or args.allow_partial else 1


if __name__=='__main__':
    raise SystemExit(main())
