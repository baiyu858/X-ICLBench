"""Review prior sweep directions and preserve removed captures in the project."""
import argparse
import json
from pathlib import Path

from validate_clean import load, planned_front_contact

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/'datasets/clean'
ARCHIVE = ROOT/'reports/action_review/side_sweep_archive'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',action='store_true')
    args = parser.parse_args()
    ARCHIVE.mkdir(parents=True,exist_ok=True)

    retained = []
    records = []
    for path in sorted(DATA.glob('episode_*/acceptance.json')):
        record = load(path)
        collected = load(path.parent/'result.json')
        physics = load(ROOT/record['physics_result'])
        offsets = [attempt['offset'] for stroke in physics.get('stroke_preflight',[])
                   for attempt in stroke['variants'] if attempt.get('passed')]
        front = planned_front_contact(physics)
        records.append(dict(index=record['index'],source_id=record['source_id'],
            sweep_yaw_offsets_deg=offsets,archive=not front,
            replayed_physics=bool(collected.get('replay'))))
        if front:
            retained.append(record)
        elif args.archive:
            destination = ARCHIVE/path.parent.name
            if destination.exists():
                raise RuntimeError(f'Existing archive at {destination}')
            path.parent.rename(destination)
            print(f'Archived {path.parent.name}, sweep offsets {offsets}')
    report = ARCHIVE/'front_direction_review.json'
    if report.exists():
        previous = load(report)['episodes']
        identifiers = {row['index'] for row in records}
        records.extend(row for row in previous if row['index'] not in identifiers)
    report.write_text(json.dumps(dict(episodes=sorted(records,key=lambda r:r['index']),
                                      retained=len(retained)),indent=2)+'\n')
    if args.archive:
        index = DATA/'front_direction_index.tmp'
        index.write_text(json.dumps(retained,indent=2)+'\n')
        index.replace(DATA/'index.json')
    print(f'Front-dominant recorded clean episodes: {len(retained)}')


if __name__=='__main__':
    main()
