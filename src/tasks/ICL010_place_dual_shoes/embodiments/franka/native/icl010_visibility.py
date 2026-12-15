"""Verify every initial tabletop object is visible inside the head frame."""
import json
import numpy as np


def audit_instance_map(ids, labels, scene, margin_px=8, minimum_pixels=80,
                       minimum_shoe_pixels=1000,minimum_shoe_bbox_px=(30,60)):
    ids=np.asarray(ids).squeeze()
    height,width=ids.shape
    objects={'shoe_left':'/World/Shoe_left/','shoe_right':'/World/Shoe_right/'}
    objects.update({o['name']:'/World/Rigid/'+o['category']+'/' for o in scene.get('distractors',[])})
    rows={}
    for name,prefix in objects.items():
        shoe=name.startswith('shoe_')
        required_pixels=minimum_shoe_pixels if shoe else minimum_pixels
        keys=[int(key) for key,label in labels.items() if prefix in str(label)]
        ys,xs=np.where(np.isin(ids,keys))
        if len(xs):
            bbox=[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())]
            border=min(bbox[0],bbox[1],width-1-bbox[2],height-1-bbox[3])
        else:bbox=None;border=-1
        size=(bbox[2]-bbox[0]+1,bbox[3]-bbox[1]+1) if bbox else (0,0)
        rows[name]={'visible_pixels':int(len(xs)),'bbox_xyxy':bbox,'border_margin_px':int(border),
                    'bbox_size_px':list(size),'required_visible_pixels':required_pixels,
                    'passed':len(xs)>=required_pixels and border>=margin_px and
                    (not shoe or all(a>=b for a,b in zip(sorted(size),sorted(minimum_shoe_bbox_px))))}
    return {'passed':all(row['passed'] for row in rows.values()),'resolution':[width,height],
            'minimum_pixels':minimum_pixels,'minimum_shoe_pixels':minimum_shoe_pixels,
            'minimum_shoe_bbox_px':list(minimum_shoe_bbox_px),
            'minimum_border_margin_px':margin_px,'objects':rows}


def capture_head_visibility(rep,product,sim,scene,out):
    annotator=rep.AnnotatorRegistry.get_annotator('instance_id_segmentation')
    annotator.attach(product)
    sim.render()
    data=annotator.get_data()
    report=audit_instance_map(data['data'],data['info']['idToLabels'],scene)
    (out/'initial_head_visibility.json').write_text(json.dumps(report,indent=2)+'\n')
    annotator.detach()
    return report
