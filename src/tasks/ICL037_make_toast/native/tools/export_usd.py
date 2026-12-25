"""Export the native USD packages as editable USD asset directories."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
from zipfile import ZipFile

from layout import ROOT

GLTF_PBR = Path('/data0/ouziyi/miniconda3/envs/RoboDojo/lib/python3.11/site-packages/isaacsim/kit/mdl/core/mdl/gltf/pbr.mdl')
MODELS = ('Articulation/toaster/00001', 'Geometry/bread_shelf/00000',
          'Rigid/bread/00000', 'Rigid/plate/00002')


def main():
    records = []
    for model in MODELS:
        source = ROOT / 'runtime/Assets/Object/RoboDojo' / model
        target = ROOT / 'assets/usd' / model
        target.mkdir(parents=True, exist_ok=True)
        archive_path = source / 'object.usdz'
        with ZipFile(archive_path) as archive:
            root_layer, *dependencies = archive.namelist()
            if not root_layer.endswith(('.usd', '.usdc', '.usda')) or '/' in root_layer:
                raise ValueError(f'Unexpected root layer in {archive_path}')
            (target / 'object.usd').write_bytes(archive.read(root_layer))
            for name in dependencies:
                path = PurePosixPath(name)
                if path.is_absolute() or '..' in path.parts or name.endswith('/'):
                    raise ValueError(f'Unexpected package member {name}')
                output = target / path
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(archive.read(name))
        shutil.copyfile(source / 'metadata.json', target / 'metadata.json')
        if model == 'Rigid/bread/00000':
            # The USD package references a built-in Kit shader. Keep its
            # original license header and store it with the standalone USD.
            shader = target / 'gltf/pbr.mdl'
            shader.parent.mkdir(exist_ok=True)
            shutil.copyfile(GLTF_PBR, shader)
        records.append({'object': model, 'layer': str((target / 'object.usd').relative_to(ROOT)),
                        'package_sha256': hashlib.sha256(archive_path.read_bytes()).hexdigest(),
                        'root_layer_sha256': hashlib.sha256((target / 'object.usd').read_bytes()).hexdigest()})
    (ROOT / 'assets/usd/manifest.json').write_text(json.dumps(records, indent=2) + '\n')


if __name__ == '__main__':
    main()
