"""Hash task asset dependencies without launching simulation."""
import hashlib,json
from pathlib import Path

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
                assets.append({'label':obj['label'],'category':obj['category'],'index':obj['category_idx'],'usd':str(paths['usd']),'metadata':str(paths['metadata'])})
    for path in (Path(__file__).parent/'assets').rglob('*'):
        if path.is_file():record(path)
    for path in (common['_source'],common['robot']['usd_path'],common['camera_stand']['usd']):record(path)
    stand_path=Path(common['camera_stand']['usd'])
    for path in stand_path.parent.rglob('*'):
        if path.is_file():record(path)
    from icl062_camera_stand import SOURCE
    record(SOURCE)
    record(Path(__file__).parent/'icl062_camera_stand.py')
    if common['camera_stand'].get('mounting_style') == 'level_table_native_flat_base':
        from franka_config import level_table_stand
        record(level_table_stand.__file__)
    for item in layout.get('icl062_layout',{}).get('shared_clutter',[]):
        asset=item['asset'];record(asset['resolved_path'])
        for dep in asset.get('dependencies',{}):record(Path(asset['catalog_directory'])/dep)
    overlay=common.get('_wrist_visual_overlay',{})
    for key in ('source','visual_asset'):
        if overlay.get(key):record(overlay[key])
    result={'assets':assets,'files':files,'scope':'complete task asset directories (USD/materials/textures), metadata, resolved robot overlay/source/visual and shared stand'}
    (Path(out)/'asset_dependencies.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
