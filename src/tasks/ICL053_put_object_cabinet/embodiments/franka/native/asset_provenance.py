"""Verify original asset bytes and the recorded localized USD bytes separately."""
import hashlib,json
from pathlib import Path
SHARED=Path('/root/autodl-fs/ljx-f/official/ICL053_put_object_cabinet/assets/shared')
def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def verify(spec,episode=None):
    runtime=Path(spec['usd']);expected=spec['asset_sha256'];actual=sha256(runtime)
    if actual==expected:return {'passed':True,'mode':'unmodified source bytes','source_sha256':expected,'runtime_sha256':actual,'runtime_path':str(runtime)}
    manifest_path=SHARED/'manifest.json';manifest=json.loads(manifest_path.read_text())
    for row in manifest['source_files']:
        if row.get('source_sha256')!=expected or (SHARED/row['runtime_path']).resolve()!=runtime.resolve():continue
        raw=SHARED/row['raw_blob']
        root_match=any(item.get('runtime_path')==row['runtime_path'] and expected in item.get('expected_sha256',[]) and (episode is None or episode.replace('/','__') in item.get('episodes',[])) for item in manifest['root_assets'])
        raw_actual=sha256(raw)
        passed=root_match and raw_actual==expected and actual==row['runtime_sha256']
        return {'passed':bool(passed),'mode':'source blob plus recorded localized USD','source_sha256':expected,'source_path':row['source_path'],'raw_blob':str(raw),'raw_sha256':raw_actual,'runtime_path':str(runtime),'runtime_sha256':actual,'expected_runtime_sha256':row['runtime_sha256'],'migration_manifest_sha256':sha256(manifest_path)}
    return {'passed':False,'mode':'no matching source-to-runtime provenance','source_sha256':expected,'runtime_sha256':actual,'runtime_path':str(runtime)}
