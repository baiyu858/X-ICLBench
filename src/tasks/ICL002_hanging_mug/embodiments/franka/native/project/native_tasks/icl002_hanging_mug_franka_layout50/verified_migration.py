import json, hashlib
from pathlib import Path

def migration_record(folder):
    folder=Path(folder)
    marker=folder.parent/('.'+folder.name+'.migrated.json')
    if not marker.is_file(): return None
    record=json.loads(marker.read_text())
    assert record['verified'] is True and record['accepted'] is True
    assert record['destination_host']=='5880196kn'
    assert record['source']==str(folder)
    manifest=Path(record['source_manifest'])
    assert hashlib.sha256(manifest.read_bytes()).hexdigest()==record['manifest_sha256']
    assert record['file_count']>10 and record['bytes']>10000
    return record
