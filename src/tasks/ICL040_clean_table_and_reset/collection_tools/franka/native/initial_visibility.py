"""Check initial object silhouettes against the robot masks in fixed cameras."""
import json
import numpy as np


def audit_initial_visibility(stage, sim, rep, captures, names, out):
    from pxr import UsdGeom
    import imageio.v2 as imageio
    selected=('cam_head','cam_left_front','cam_right_front')
    annots={}
    robots=[UsdGeom.Imageable(stage.GetPrimAtPath('/World/Robot_'+side)) for side in ('left','right')]
    original=[robot.GetVisibilityAttr().Get() for robot in robots]
    folder=out/'initial_visibility';folder.mkdir()

    def snapshot(annot):
        data=annot.get_data()
        return np.asarray(data['data']).copy(),data['info']['idToLabels']

    def label_paths(value):
        if isinstance(value,dict):
            return [path for item in value.values() for path in label_paths(item)]
        if isinstance(value,(list,tuple)):
            return [path for item in value for path in label_paths(item)]
        return [str(value)]

    def mask(snapshot, prefix):
        ids,labels=snapshot
        result=np.zeros(ids.shape,dtype=bool)
        for key,label in labels.items():
            # Match the prim itself or descendants, avoiding similarly named objects.
            if any(value==prefix or value.startswith(prefix+'/') for value in label_paths(label)):
                result|=ids==int(key)
        return result

    report={'passed':True,'cameras':{},'scope':'initial fixed-camera silhouettes; at least 80 percent visible against robot occlusion; inside frame'}
    try:
        for name in selected:
            a=rep.AnnotatorRegistry.get_annotator('instance_id_segmentation');a.attach(captures[name]['product']);annots[name]=a
        for _ in range(8):sim.render()
        normal={name:snapshot(a) for name,a in annots.items()}
        for name in selected:imageio.imwrite(folder/(name+'.png'),np.asarray(captures[name]['rgb'].get_data())[:,:,:3])
        for robot in robots:robot.MakeInvisible()
        for _ in range(8):sim.render()
        reference={name:snapshot(a) for name,a in annots.items()}
        for camera in selected:
            ids,labels=normal[camera]
            robot_mask=np.zeros(ids.shape,dtype=bool)
            for key,label in labels.items():
                if '/World/Robot_left/' in str(label) or '/World/Robot_right/' in str(label):robot_mask|=ids==int(key)
            values={}
            for name in names:
                silhouette=mask(reference[camera],'/World/Objects/'+name)
                yy,xx=np.where(silhouette)
                occluded=int(np.count_nonzero(silhouette&robot_mask))
                margin=int(min(xx.min(),yy.min(),ids.shape[1]-1-xx.max(),ids.shape[0]-1-yy.max())) if len(xx) else -1
                visible_fraction=1.-occluded/max(1,len(xx))
                passed=len(xx)>=20 and visible_fraction>=.8 and margin>=2
                values[name]=dict(reference_pixels=len(xx),robot_occluded_pixels=occluded,visible_fraction=visible_fraction,border_margin_px=margin,passed=bool(passed))
                report['passed']&=bool(passed)
            report['cameras'][camera]=values
            (folder/(camera+'_reference_labels.json')).write_text(json.dumps(reference[camera][1],indent=2,default=str))
    finally:
        for robot,visibility in zip(robots,original):robot.GetVisibilityAttr().Set(visibility)
        for _ in range(8):sim.render()
        for name,a in annots.items():a.detach(captures[name]['product'])
    (out/'initial_visibility.json').write_text(json.dumps(report,indent=2)+'\n')
    if not report['passed']:raise RuntimeError('Initial object visibility check failed: '+json.dumps(report))
    return report
