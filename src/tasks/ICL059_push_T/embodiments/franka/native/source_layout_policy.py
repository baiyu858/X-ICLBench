"""Use source table and objects; the public configuration owns robot/cameras/clocks."""
import copy
import hashlib
import json
from pathlib import Path

def effective_layout(source,common):
    from icl059_exact_reference import verify_input
    result=copy.deepcopy(source)
    result['Geometry'].pop('camera_stand',None)
    meta=result['icl059_layout'];p=Path(meta['exact_reference_file']);raw=p.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==meta['reference_source']['sha256']
    expected=json.loads(raw)
    assert result['Table']==expected['Table'],'Effective table must match the X5 source'
    verify_input(result)
    assert common['physics']['dt_s']==.004 and common['cameras']['fps']==30
    return result

def validate_layout(layout,common,*,check_gap=True):
    from icl059_layout_policy import object_bounds
    from icl059_exact_reference import objects,verify_input
    result=verify_input(layout)
    table=layout['Table'];bounds={k:object_bounds(v) for k,v in objects(layout).items()}
    for label,(lo,hi) in bounds.items():
        assert all(lo[i]>=table['default_pos'][i]-table['scale'][i]/2-1e-7
                   and hi[i]<=table['default_pos'][i]+table['scale'][i]/2+1e-7 for i in (0,1)),label+' outside X5 table'
    result.update(table=table,table_authority='corresponding X5 source',source_positions_preserved=True,
                  object_bounds={k:[a.tolist(),b.tolist()] for k,(a,b) in bounds.items()})
    return result
