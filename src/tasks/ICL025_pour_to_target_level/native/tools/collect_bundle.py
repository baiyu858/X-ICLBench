"""Run fresh native RoboDojo scenes in sequence inside one Kit application."""
import argparse
import json
from pathlib import Path
import traceback

from collect_episode import parse_request, run
from scene import ROOT, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gpu', type=int)
    parser.add_argument('manifest', type=Path)
    args = parser.parse_args()
    manifest = args.manifest.resolve()
    manifest.relative_to(ROOT)
    requests = json.loads(manifest.read_text())
    shared_app = {}
    outcomes = []
    try:
        for request in requests:
            profile = 'hard_collection' if '--hard' in request['options'] else 'clean_collection'
            if outcomes and (ROOT / profile / 'DRAIN').is_file():
                break
            arguments = [str(args.gpu), request['session'], request['output'], *request['options']]
            episode, record = parse_request(arguments)
            print(f'[ICL025] Bundle starting {episode.session} in a fresh native scene', flush=True)
            try:
                run(episode, record, shared_app=shared_app)
            except Exception as error:
                traceback.print_exc()
                outcomes.append({'session': episode.session, 'passed': False, 'error': str(error)})
            else:
                outcomes.append({'session': episode.session, 'passed': True})
            write_json(manifest.with_suffix('.status.json'), outcomes)
    finally:
        if 'app' in shared_app:
            shared_app['app'].close(wait_for_replicator=False)


if __name__ == '__main__':
    main()
