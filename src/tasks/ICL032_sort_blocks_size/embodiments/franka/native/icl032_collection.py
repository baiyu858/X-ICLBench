"""Frozen-plan integrity and complete episode acceptance; CPU-only."""
from pathlib import Path
import hashlib,json

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

def verify_frozen(plan,bundle=None):
    for path,digest in plan['file_sha256'].items():
        if sha(path)!=digest:raise ValueError('Frozen code/config/asset changed: '+path)
    if bundle:
        for key,value in [('franka_config_sha256',bundle['common']['_sha256']),('resources_sha256',bundle['resources_sha256']),('collection_profile_sha256',bundle['collection_profile_sha256'])]:
            if plan[key]!=value:raise ValueError('Shared bundle differs from frozen plan: '+key)

def accept_episode(out,row,plan,independent=False):
    out=Path(out)
    try:
        result=json.loads((out/'result.json').read_text())
        if not all(result.get(k) is True for k in ['accepted','output_complete','robot_task_success']):return False,'task or output failed'
        if result['layout_sha256']!=row['layout_sha256']:return False,'layout hash differs'
        recorded=dict(result['collection_plan']);expected=dict(row)
        recorded.pop('layout',None);expected.pop('layout',None)
        if recorded!=expected:return False,'case identity differs'
        if sha(out/'franka_config_input.yml')!=plan['franka_config_sha256']:return False,'hardware input hash differs'
        if sha(out/'franka_collection_profile_input.yml')!=plan['collection_profile_sha256']:return False,'profile hash differs'
        if json.loads((out/'shared_resources_used.json').read_text())['sha256']!=plan['resources_sha256']:return False,'resource hash differs'
        if json.loads((out/'lighting.json').read_text())['preset']!=row['light_color']:return False,'light preset differs'
        for name in ['validation.json','storage_validation.json']:
            if json.loads((out/name).read_text())['passed'] is not True:return False,name+' failed'
        if row['split']=='hard' and result['table_appearance']['style']!=row['table_style']:return False,'cloth differs'
        if independent:
            from validate_output import validate
            from validate_storage_v2 import validate_storage
            if not validate(out)['passed'] or not validate_storage(out)['passed']:return False,'independent validation failed'
        return True,''
    except Exception as exc:return False,repr(exc)
