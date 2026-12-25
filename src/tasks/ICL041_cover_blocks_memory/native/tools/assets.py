from xiclbench.paths import expand_path
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
ROOT = Path(__file__).resolve().parents[2]
DATASET = 'https://huggingface.co'
REPO = 'RoboDojo-Benchmark/RoboDojo'
LFS = Path(expand_path('${ROBODOJO_SOURCE_ROOT}/.cache/robodojo_assets_repo/.git/lfs/objects'))

def main():
    revision = json.load(urlopen(f'{DATASET}/api/datasets/{REPO}', timeout=30))['sha']
    provenance = []
    for category, index in (('cup', 1), ('cube', 4), ('cube', 5), ('cube', 6)):
        folder = f'Assets/Object/RoboDojo/Rigid/{category}/{index:05d}'
        files = json.load(urlopen(f'{DATASET}/api/datasets/{REPO}/tree/{revision}/{folder}', timeout=30))
        for item in files:
            if item['type'] != 'file':
                continue
            digest = item['lfs']['oid']
            candidate = LFS / digest[:2] / digest[2:4] / digest
            url = f"{DATASET}/datasets/{REPO}/resolve/{revision}/{item['path']}"
            data = candidate.read_bytes() if candidate.is_file() else urlopen(url, timeout=50).read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise RuntimeError(f'Checksum mismatch for {url}')
            target = ROOT / 'runtime' / item['path']
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            provenance.append({'path': item['path'], 'sha256': digest, 'source': str(candidate) if candidate.is_file() else url})
    (ROOT / 'reports/assets.json').write_text(json.dumps({'revision': revision, 'files': provenance}, indent=2))
if __name__ == '__main__':
    main()
