"""Build a contact sheet from a clean capture and its original human video."""
from xiclbench.paths import expand_path
import argparse
import json
from pathlib import Path
import cv2
from PIL import Image, ImageDraw
ROOT = Path(__file__).resolve().parents[2]
cv2.setNumThreads(1)

def tiles(videos, positions):
    if hasattr(cv2, 'CAP_PROP_N_THREADS'):
        readers = [cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1]) for video in videos]
    else:
        readers = [cv2.VideoCapture(str(video)) for video in videos]
    try:
        counts = [int(reader.get(cv2.CAP_PROP_FRAME_COUNT)) for reader in readers]
        total = sum(counts)
        if min(counts) < 1 or total < 2:
            raise RuntimeError(f'Cannot decode media at {videos}')
        for pos in positions:
            frame_index = min(max(round(pos * (total - 1)), 0), total - 1)
            remaining = frame_index
            for reader, count in zip(readers, counts):
                if remaining < count:
                    reader.set(cv2.CAP_PROP_POS_FRAMES, remaining)
                    success, frame = reader.read()
                    if not success:
                        raise RuntimeError(f'Cannot read frame {frame_index} from {videos}')
                    break
                remaining -= count
            frame = cv2.resize(frame, (288, 162), interpolation=cv2.INTER_AREA)
            yield (Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), frame_index)
    finally:
        for reader in readers:
            reader.release()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.capture.resolve().relative_to(ROOT)
    args.output.resolve().relative_to(ROOT)
    source = json.loads((args.capture / 'source_layout.json').read_text())
    result = json.loads((args.capture / 'result.json').read_text())
    if source['source_id'] != result['source_id'] or not result['technique']['passed']:
        raise RuntimeError('The contact sheet requires a source-matched physical capture')
    poses = result['technique']
    total = result['steps']
    contact = {}
    for event in result['events']:
        if event['phase'].startswith('contact:'):
            contact.setdefault(event['phase'], []).append(event['step'])
    ticks = sorted({step for steps in contact.values() for step in steps})
    if len(contact) == 3:
        phases = sorted(((rows[len(rows) // 2] + 15) / total for rows in contact.values()))
    elif len(ticks) >= 3:
        phases = [(ticks[index] + 15) / total for index in (0, len(ticks) // 2, len(ticks) - 1)]
    else:
        raise RuntimeError('Too few sweep phases for a meaningful comparison')
    human_positions = (0, 0.22, 0.38, 0.51, 0.63, 0.8, 0.97)
    sim_positions = (0, max(poses['acquired'].values()) / total, *phases, min(poses['released'].values()) / total, 0.98)
    sheet = Image.new('RGB', (288 * 7, 190 * 2), (22, 22, 22))
    draw = ImageDraw.Draw(sheet)
    catalog = json.loads((ROOT / 'inputs/preview_catalog_icl022.json').read_text())
    session = next((row for row in catalog['sessions'] if row['id'] == source['source_id']))
    head = next((stream for stream in session['streams'] if stream['camera'] == 'head'))
    human_videos = [Path(expand_path('${XICLBENCH_DATA_ROOT}')) / name for name in head['files']]
    rows = ((human_videos, human_positions, 'Human'), ([args.capture / 'video.mp4'], sim_positions, 'Simulation'))
    for row, (path, positions, label) in enumerate(rows):
        for col, (image, index) in enumerate(tiles(path, positions)):
            x, y = (col * 288, row * 190)
            sheet.paste(image, (x, y))
            draw.text((x + 6, y + 167), f"{label} {result['layout_id']:03d}  frame {index}", fill='white')
    sheet.save(args.output, quality=93)
if __name__ == '__main__':
    main()
