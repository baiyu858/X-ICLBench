"""Apply the shared lighting preset and verify both source light roles."""
import json
from pathlib import Path
import numpy as np

def apply_shared_lighting(stage,profile,preset,output):
    from pxr import Gf,UsdLux
    requested_preset=preset
    preset='white' if preset=='native' else preset
    lighting=profile['lighting'];rgb=lighting['colors'][preset]
    records=[];roles={}
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdLux.LightAPI):continue
        light=UsdLux.LightAPI(prim);intensity=float(light.GetIntensityAttr().Get() or 0.)
        if intensity<=0:continue
        path=str(prim.GetPath())
        role='background' if path==lighting['lights']['background']['prim_path'] else 'room_rect' if prim.GetTypeName()==lighting['lights']['room_rect']['type'] else None
        if role is None or role in roles:raise RuntimeError('Unexpected or duplicate effective source light: '+path)
        expected=float(lighting['lights'][role]['intensity'])
        if not np.isclose(intensity,expected,rtol=1e-6):raise RuntimeError(f'{role}: source intensity {intensity} differs from shared profile {expected}')
        light.CreateColorAttr(Gf.Vec3f(*rgb));actual=list(light.GetColorAttr().Get())
        if not np.allclose(actual,rgb,atol=1e-6):raise RuntimeError('Light RGB readback failed: '+path)
        record={'role':role,'path':path,'type':prim.GetTypeName(),'color_rgb':actual,'intensity':intensity,'exposure':float(light.GetExposureAttr().Get() or 0.),'exposure_override':False}
        records.append(record);roles[role]=record
    if set(roles)!=set(lighting['lights']):raise RuntimeError('Source room does not provide the two shared light roles')
    report={'requested_preset':requested_preset,'preset':preset,'lights':records,'intensity_modified':False,'exposure_modified':False}
    (Path(output)/'lighting.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
