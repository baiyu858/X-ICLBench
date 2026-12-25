"""Resolve the source experiment's effective visual override, not just layout MDL."""
import hashlib,json
from pathlib import Path

T=Path(__file__).resolve().parents[1]

def clean_table_appearance(case, expected_sha256=None, source_file=None):
    assert case.startswith('clean/'),case
    path=source_file or T/'source/x5'/case/'randomization.json'
    raw=path.read_bytes();digest=hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None:assert digest==expected_sha256,'Source appearance changed'
    record=json.loads(raw)
    assert record['clean_table_color_policy']=='sharedruntime_clean_fixed_v1'
    color=record['clean_table_color_rgb']
    assert len(color)==3 and all(isinstance(v,(int,float)) and 0<=v<=1 for v in color)
    assert record['tablecloth']['color']==color
    assert record['config']['fixed_clean_table_color_rgb']==color
    return dict(source_case=case,source_path='/nas/ouziyi/datasets/sim/ICL001_pick_place_block/'+case+'/randomization.json',
                local_path=str(path),sha256=digest,policy=record['clean_table_color_policy'],
                color_rgb=color,tablecloth=record['tablecloth'],material='UsdPreviewSurface',
                application='shared_runtime.official_environment.apply_table_color',
                geometry_override=False)
