"""Rank small, auditable layout adjustments for one-arm coverage."""
from itertools import product

import numpy as np

ANCHOR = np.array([0.,-.13])
BASES = np.array([[-.3,-.45],[.3,-.45]])


def ranked_routes(human, *, broader=False):
    cloth = np.asarray(human["cloth_center_m"])
    marks = [np.asarray(p) for p in human["mark_polygons_m"]]
    centers = np.stack([polygon.mean(axis=0) for polygon in marks])
    longest_pad_half = max(human["cloth_dimensions_m"])*.465
    stain_radii = np.array([np.linalg.norm(polygon-center,axis=1).max()
                           for polygon,center in zip(marks,centers)])
    usable_pad = np.maximum(.022,longest_pad_half-stain_radii-.012)
    vertices = np.concatenate(marks)
    proposals = []
    scales = (1.,.96,.92,.88,.85,.83,.80,.77) if broader else (1.,.96,.92,.88,.85,.83)
    for arm, scale, dx, dy in product((0,1),scales,
                                       (-.039,-.022,0.,.022,.039),(-.05,-.035,-.020,0.,.020)):
        translation = np.array([dx,dy])
        if np.linalg.norm(translation) > .06:
            continue
        base = BASES[arm]
        rough_cloth = cloth*scale + translation + ANCHOR
        toward = base-rough_cloth
        radius = np.linalg.norm(toward)
        cloth_heading = human["cloth_yaw_rad"]
        fold_axis = np.array([np.cos(cloth_heading),np.sin(cloth_heading)])
        grip_help = .043*abs(np.dot(toward/max(radius,1e-6),fold_axis))+.015
        marks_xy = centers*scale+translation+ANCHOR
        worst_mark = (np.linalg.norm(marks_xy-base,axis=1)-usable_pad).max()
        mark_delta = np.linalg.norm(vertices*(scale-1.)+translation,axis=1).max()
        shifts = (0.,-.020,-.040,.020,.040) if radius < .245 else (0.,.020,.040)
        if broader and radius >= .49:
            shifts += (.055,.070,.079)
        for amount in shifts:
            correction = toward*(amount/max(radius,1e-6))
            cloth_delta = np.linalg.norm(cloth*(scale-1.)+translation+correction)
            largest = max(mark_delta,cloth_delta)
            if largest > (.155 if broader else .107):
                continue
            pickup_radius = np.linalg.norm(rough_cloth+correction-base)
            pickup = pickup_radius-grip_help
            risk = max(0.,max(pickup,worst_mark)-.46)
            close_to_mount = max(0.,.225-pickup_radius)
            cost = 4.4*risk + 3.*close_to_mount + largest + .40*abs(amount) + .11*(1-scale)
            proposals.append((cost,largest,int(arm),scale,translation,correction))
    proposals.sort(key=lambda row:(row[0],row[1]))
    seen = set()
    result = []
    for _,largest,arm,scale,translation,correction in proposals:
        signature = (arm,scale,*np.round(translation,2),*np.round(correction,2))
        if signature in seen:
            continue
        seen.add(signature)
        result.append((arm,scale,translation,correction,largest))
    return result
