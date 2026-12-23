"""Reject static rendered videos despite nontrivial recorded physical motion."""
from pathlib import Path
import json,subprocess
import numpy as np
from icl061_modalities import VIDEO_FILES
def validate_render_motion(root,frames):
    ids=sorted(set(int(x) for x in np.linspace(min(30,frames//4),frames-1,5)))
    if len(ids)<2:raise RuntimeError('Insufficient frames for rendered motion validation')
    select='+'.join('eq(n\\,%d)'%i for i in ids)
    scores={}
    for cam,name in VIDEO_FILES.items():
        data=subprocess.check_output(['ffmpeg','-v','error','-i',str(root/name),'-vf','select='+select+',scale=160:120','-vsync','0','-f','rawvideo','-pix_fmt','gray','-'])
        x=np.frombuffer(data,np.uint8).reshape(-1,120,160).astype(float)
        assert len(x)==len(ids)
        scores[cam]=float(np.max(np.mean(np.abs(x[1:]-x[0]),axis=(1,2))))
    report={'passed':max(scores.values())>1.0,'sample_frames':ids,'mean_pixel_change_by_camera':scores,'policy':'exclude warmup; reject all-five-camera near-static render despite an executed task'}
    (root/'render_motion_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    assert report['passed'],'Rendered camera streams stayed static during physical task: '+str(scores)
    return report
