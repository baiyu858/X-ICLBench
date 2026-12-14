"""Inspect an ICL036 pilot and optionally decode all diagnostic videos."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--videos', action='store_true')
    args = parser.parse_args()
    report = {}
    result = args.run / 'result.json'
    if result.is_file():
        state = json.loads(result.read_text())
        report = {key: state.get(key) for key in ('scene_initialized', 'task_executed',
                  'task_success', 'pilot_success', 'item_checks', 'robots_home', 'error')}
    else:
        progress = args.run / 'expert_progress.json'
        report['state'] = 'not_finished'
        if progress.is_file():
            report['latest_stage'] = json.loads(progress.read_text())[-1]['stage']
    if args.videos:
        if not result.is_file():
            parser.error('Wait for result.json before decoding completed MP4 files')
        import cv2
        videos = {}
        for path in sorted(args.run.glob('*.mp4')):
            capture = cv2.VideoCapture(str(path))
            frames, changed, previous = 0, 0, None
            fps = capture.get(cv2.CAP_PROP_FPS)
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frames += 1
                if previous is not None and (frame != previous).any():
                    changed += 1
                previous = frame
            capture.release()
            videos[path.name] = {'decoded_frames': frames, 'fps': fps, 'changed_frames': changed}
        report['videos'] = videos
        report['videos_passed'] = (
            len(videos) in (3, 5)
            and len({v['decoded_frames'] for v in videos.values()}) == 1
            and all(v['decoded_frames'] > 1 and v['changed_frames'] > 0 and v['fps'] == 25
                    for v in videos.values())
        )
        (args.run / 'video_validation.json').write_text(json.dumps(videos, indent=2) + '\n')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
