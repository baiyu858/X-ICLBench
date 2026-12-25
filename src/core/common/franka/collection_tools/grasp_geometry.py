"""Measured-bound grasp candidates; no simulator calls or object pose writes."""
import numpy as np


def choose_grasp(bounds, category, side):
    bounds=np.asarray(bounds,dtype=float)
    if bounds.shape!=(8,3) or not np.isfinite(bounds).all():
        raise ValueError('Expected eight finite measured bounding-box vertices')
    if side not in ('left','right'):raise ValueError('Unknown arm')
    low,high=bounds.min(0),bounds.max(0)
    point=(low+high)/2
    if category=='bowl':
        # The controller closes radially across the near X wall for bowls.
        inset=min(.006,(high[0]-low[0])/8)
        point[0]=low[0]+inset if side=='left' else high[0]-inset
        point[2]=high[2]-min(.006,(high[2]-low[2])/4)
    elif category=='cup':
        # Span opposite walls through the cup center. An off-center wall
        # pinch can squeeze the light cup sideways out of both fingers.
        # Panda fingertips extend below TCP; keep broad finger bodies above
        # the rim while the narrower tips overlap the upper cup walls.
        point[2]=high[2]-min(.004,(high[2]-low[2])/8)
        if high[0]-low[0]>.078:
            point[0]=low[0]+.006 if side=='left' else high[0]-.006
            point[2]=high[2]-.006
    elif category=='fruit' and high[1]-low[1]>.078:
        point[2]=high[2]-.004
    return point
