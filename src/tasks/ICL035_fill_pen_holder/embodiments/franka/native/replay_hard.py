"""Replay the recorded source Hard appearance and exact clutter transforms."""
from pathlib import Path
import copy,hashlib,json,sys

def replay_hard(env,source,out):
    from pxr import UsdLux
    from shared_runtime.table_appearance import apply_table_appearance
    from shared_runtime.hard_lighting import apply_icl053_lighting
    from shared_runtime.hard_scene_usd import spawn_distractor
    root=Path(__file__).resolve().parent.parent
    stage=env.scene_manager.stage;plan=copy.deepcopy(source)
    table=env.scene_manager._tables[0]
    apply_table_appearance(stage,table.prim_path,plan['table'],out)
    native=[str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdLux.LightAPI)]
    lighting=apply_icl053_lighting(stage,plan['lighting_generalization'],native)
    original=plan['lighting'][0]
    for key in ['actual_intensity','actual_exposure_ev','actual_color_rgb','texture_sha256']:
        assert lighting[key]==original[key],('source light mismatch',key)
    for item in plan['distractors']:
        asset=item['asset'];asset['resolved_path']=str(root/'assets/clutter'/asset['path']);asset['catalog_directory']=str(root/'assets/clutter')
        for module in asset.get('runtime_shader_modules',{}).values():
            original_path=module['path']
            path=Path(original_path.replace('/root/autodl-tmp/ouziyi/isaac51/',sys.prefix+'/'))
            module['original_source_path']=original_path;module['path']=str(path)
            assert path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==module['sha256']
        spawn_distractor(stage,item)
    (out/'hard_scene.json').write_text(json.dumps(plan,indent=2)+'\n')
    return {'source_replayed':True,'distractors':len(plan['distractors']),'table_style':plan['table']['style'],'light':lighting}
