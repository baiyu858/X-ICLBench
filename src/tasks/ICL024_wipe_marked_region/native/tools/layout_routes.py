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


def flexible_retry_route(human, attempts):
    """Choose a reachable, distinct layout under the existing landmark limits."""
    cloth = np.asarray(human["cloth_center_m"])
    marks = [np.asarray(p) for p in human["mark_polygons_m"]]
    centers = np.stack([p.mean(0) for p in marks])
    vertices = np.concatenate(marks)
    heading = human["cloth_yaw_rad"]
    axes = np.array([[np.cos(heading),-np.sin(heading)],[np.sin(heading),np.cos(heading)]])
    half = .5*np.array(human["cloth_dimensions_m"])
    # A finer translation grid can move an obstructed mark inward without
    # reducing the size of the whole stain layout.
    angles = np.arange(32)*np.pi/16
    offsets = np.vstack([np.zeros((1,2))]+
                        [radius*np.c_[np.cos(angles),np.sin(angles)]
                         for radius in (.02,.04,.052,.0599)])
    scales = np.array([1.,.96,.92,.88,.85,.83,.80,.77])
    scale = np.repeat(scales,len(offsets))
    offset = np.tile(offsets,(len(scales),1))
    mark_xy = centers*scale[:,None,None]+offset[:,None,:]+ANCHOR
    mark_delta = np.linalg.norm(vertices*(scale[:,None,None]-1)+offset[:,None,:],axis=2).max(1)
    nominal = cloth*scale[:,None]+offset+ANCHOR
    best = None
    for arm,base in enumerate(BASES):
        parked = np.array([-base[0],-.258])
        distances = np.linalg.norm(mark_xy-base,axis=2)
        clearance = np.linalg.norm(mark_xy-parked,axis=2).min(1)
        reach = distances.max(1)
        radius = np.linalg.norm(nominal-base,axis=1)
        toward = (base-nominal)/np.maximum(radius[:,None],1e-6)
        for shift in (0.,-.028,.025,.05,.08,.105,.13,.155):
            correction = toward*shift
            pickup = nominal+correction
            largest = np.maximum(mark_delta,np.linalg.norm(pickup-cloth-ANCHOR,axis=1))
            radius_now = np.linalg.norm(pickup-base,axis=1)
            pickup_clear = np.linalg.norm(pickup-parked,axis=1)
            # Reject cloth-only shifts that would cover a stain at spawn.
            local = ((vertices-cloth)*scale[:,None,None]-correction[:,None,:]) @ axes
            overlap = np.any(np.all(np.abs(local)<half+.003,axis=2),axis=1)
            center_distance = np.linalg.norm(mark_xy-nominal[:,None,:],axis=2).min(1)
            cost = (largest+.35*abs(shift)+.12*(1.-scale)
                    +4.*np.maximum(0.,reach-.465)+3.*np.maximum(0.,.18-distances.min(1))
                    +4.*np.maximum(0.,.22-clearance)+3.*np.maximum(0.,.20-pickup_clear)
                    +5.*np.maximum(0.,.24-center_distance)
                    +3.*np.maximum(0.,radius_now-.46)+3.*np.maximum(0.,.245-radius_now))
            cost[(largest>.15495) | overlap] = np.inf
            for report in attempts:
                setup = report.get("requested_layout",{})
                if setup.get("arm") != arm:
                    continue
                prev_scale = setup.get("scale",1.)
                prev_xy = np.asarray(setup.get("offset",[0.,0.]))
                prev_pick = cloth*prev_scale+prev_xy+ANCHOR+setup.get("cloth_offset",[0.,0.])
                delta = np.linalg.norm((scale[:,None,None]-prev_scale)*centers+
                                       (offset-prev_xy)[:,None,:],axis=2).max(1)
                pick_delta = np.linalg.norm(pickup-prev_pick,axis=1)
                cost += 2.5*np.maximum(0.,.036-delta-.45*pick_delta)
                cost[(delta<.006)&(pick_delta<.008)] = np.inf
                if report.get("cloth_clutter_failure"):
                    previous_regions = report["cloth_clutter_failure"].get("cloth_bounds_xy_m",[])
                    if len(previous_regions)==4:
                        previous_center=(np.asarray(previous_regions[:2])+np.asarray(previous_regions[2:]))/2
                        predicted = centers.mean(axis=0)*scale[:,None]+offset+ANCHOR
                        cost[np.linalg.norm(predicted-previous_center,axis=1)<.18] += .06
            i = int(cost.argmin())
            if np.isfinite(cost[i]) and (best is None or cost[i] < best[0]):
                best = (cost[i],arm,scale[i],offset[i],correction[i],largest[i])
    return best[1:] if best is not None else None
