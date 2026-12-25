"""Apply the recorded tabletop correction to an ICL022 source layout."""
import numpy as np
from scipy.spatial.transform import Rotation


def translation_limit(target):
    return .075 if target=='broom_shovel' else .060


def apply_layout_adjustment(layout, translation, target, yaw_degrees=0.):
    dx,dy = translation[:2]
    for category in layout['Rigid'].values():
        for actor in category:
            if target and actor['label']!=target:
                continue
            x,y = actor['default_pos'][:2]
            actor['default_pos'][:2] = [x+dx,y+dy]
            actor['xlim'] = [x+dx]*2
            actor['ylim'] = [y+dy]*2
            if yaw_degrees:
                rotation = Rotation.from_quat(np.roll(actor['default_ori'],-1))
                updated = Rotation.from_euler('z',yaw_degrees,degrees=True)*rotation
                orientation = np.roll(updated.as_quat(),1).tolist()
                actor['default_ori'] = orientation
                actor['qpos'] = orientation
    return layout


def apply_object_translations(layout, translations):
    """Apply individually measured, bounded tabletop shifts in one layout."""
    names={actor['label'] for category in layout['Rigid'].values() for actor in category}
    if not isinstance(translations,dict) or not translations or not translations.keys()<=names:
        raise ValueError('Unknown or empty adjusted task-object set')
    for name,translation in translations.items():
        value=np.asarray(translation,dtype=float)
        if (value.shape!=(3,) or not np.isfinite(value).all() or value[2]!=0.
                or np.linalg.norm(value)>translation_limit(name)+.000001):
            raise ValueError(f'Task-object shift exceeds the source reachability bound for {name}')
    for name,translation in translations.items():
        apply_layout_adjustment(layout,translation,name)
    return layout
