"""Convert reviewed Hard video centers to native table-relative references."""
from concurrent.futures import ThreadPoolExecutor
import json

import cv2
import numpy as np

from extract_human_layouts import HUMAN, ROOT, extract


def main():
    cv2.setNumThreads(1)
    catalog = json.loads((ROOT / 'reports/human_catalog_icl007_hard.json').read_text())
    references = {row['session']: row for row in catalog if row['outcome'] == 'success'}
    centers = sorted(line.split() for line in (ROOT / 'layouts/hard_centers.tsv').read_text().splitlines()
                     if line and not line.startswith('#'))
    assert {f'session_{row[0]}' for row in centers} == set(references) and len(centers) == 75

    def read_layout(entry, reference_plane=None):
        slot, (number, color, *coordinates) = entry
        session = f'session_{number}'
        try:
            record = extract(session, color, np.asarray(coordinates, float).reshape(2, 2), None,
                             human=HUMAN.with_name('hard'), seed_offset=71000, recover_depth=True,
                             reference_plane=reference_plane)
        except (OSError, ValueError) as error:
            if reference_plane is not None:
                raise
            print(f'{session}: {error}', flush=True)
            return None
        reference = references[session]
        number = int(number)
        style = ('red_white_diamond', 'yellow_white_woven', 'beige', 'blue',
                 'sage_white_woven')[number // 15 if number < 75 else 4]
        record.update(episode_index=slot, table_style=style, human_catalog_id=reference['id'],
                      human_head_stream=reference['streams'][0]['id'],
                      review_source=False, review_initial_grasp=number in {2, 9, 12, 13, 35, 50, 69, 75})
        return record

    with ThreadPoolExecutor(max_workers=6) as pool:
        records = list(pool.map(read_layout, enumerate(centers)))
    good = [record for record in records if record is not None]
    for slot, record in enumerate(records):
        if record is None:
            reference = min(good, key=lambda row: abs(row['episode_index'] - slot))
            records[slot] = read_layout((slot, centers[slot]), reference['table_plane'])
    path = ROOT / 'layouts/human_hard_layouts.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps({'profile': 'hard', 'records': records}, indent=2) + '\n')
    temporary.replace(path)


if __name__ == '__main__':
    main()
