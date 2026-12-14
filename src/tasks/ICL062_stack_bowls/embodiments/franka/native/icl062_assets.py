"""Hash task asset dependencies without launching simulation."""
import hashlib,json
from pathlib import Path

from core.common.franka.collection_tools.assets import task_asset_path

TASK_ROOT = Path(__file__).resolve().parents[3]
_ARCHIVED_ROOTS = (
    '/autodl-fs/data/kangning/icl062_stack_bowls_25504/clean_x5_75_20261111/code/',
    '/autodl-fs/data/kangning/icl062_stack_bowls_25504/ICL062_stack_bowls/',
)
_VERIFIED_BOWLS = {f'assets/usd/bowl_{color}.usda' for color in ('pink', 'blue', 'green')}


def resolve_task_asset(value):
    """Preserve explicit custom assets and relocate the measured Clean bowls."""
    for prefix in _ARCHIVED_ROOTS:
        relative = value.removeprefix(prefix)
        if relative in _VERIFIED_BOWLS:
            return task_asset_path(TASK_ROOT, relative)
    path = Path(value).expanduser()
    if path.is_absolute():
        if not path.is_file():
            raise FileNotFoundError(path)
        return path.resolve()
    return task_asset_path(TASK_ROOT, path)

def snapshot_dependencies(out,layout,common,repo):
    from shared_runtime.asset_paths import official_object_paths
    files={};assets=[]
    def record(path):
        path=Path(path).resolve()
        if not path.is_file():raise FileNotFoundError(path)
        if str(path) not in files:
            files[str(path)]={'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    for section in ('Rigid','Geometry'):
        for group in layout.get(section,{}).values():
            for obj in group:
                paths=official_object_paths(repo,obj['category'],obj['category_idx'],object_type=section)
                # Snapshot the complete source package, including local materials/textures.
                for path in paths['usd'].parent.rglob('*'):
                    if path.is_file():record(path)
                record(paths['metadata']);record(paths['usd'])
                entry = {'label': obj['label'], 'category': obj['category'], 'index': obj['category_idx'],
                         'usd': str(paths['usd']), 'metadata': str(paths['metadata'])}
                if 'asset_override' in obj:
                    override = resolve_task_asset(obj['asset_override'])
                    record(override)
                    entry['asset_override'] = str(override)
                    if override.parent == TASK_ROOT / 'assets/usd' and 'assets/usd/' + override.name in _VERIFIED_BOWLS:
                        record(TASK_ROOT / 'assets/sources/bowl/00007/object.usdz')
                assets.append(entry)
    for path in (Path(__file__).parent/'assets').rglob('*'):
        if path.is_file():record(path)
    for path in (common['_source'],common['robot']['usd_path'],common['camera_stand']['usd']):record(path)
    stand_path=Path(common['camera_stand']['usd'])
    for path in stand_path.parent.rglob('*'):
        if path.is_file():record(path)
    from icl062_camera_stand import SOURCE
    record(SOURCE);record(Path(__file__).parent/'icl062_camera_stand.py')
    for item in layout.get('icl062_layout',{}).get('shared_clutter',[]):
        asset=item['asset'];record(asset['resolved_path'])
        for dep in asset.get('dependencies',{}):record(Path(asset['catalog_directory'])/dep)
    overlay=common.get('_wrist_visual_overlay',{})
    for key in ('source','visual_asset'):
        if overlay.get(key):record(overlay[key])
    result={'assets':assets,'files':files,'scope':'complete task asset directories (USD/materials/textures), metadata, resolved robot overlay/source/visual and shared stand'}
    (Path(out)/'asset_dependencies.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
