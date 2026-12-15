"""Layer-independent tabletop contact from the cloth's projected lower surface."""
import numpy as np


def measure_cloth_contact(points, table_z, settings):
    points=np.asarray(points,dtype=float)
    band=float(settings.get('contact_band_m',.004))
    raw=float(np.mean(np.abs(points[:,2]-table_z)<=band))
    if settings.get('contact_measurement')!='projected_lower_surface':
        return dict(surface_fraction=raw,particle_fraction=raw,basis='particles',contact_area_m2=None)
    cell=float(settings.get('contact_grid_cell_m',.005))
    keys=np.floor(points[:,:2]/cell).astype(np.int64)
    cells,inverse=np.unique(keys,axis=0,return_inverse=True)
    bottom=np.full(len(cells),np.inf)
    np.minimum.at(bottom,inverse,points[:,2])
    touching=np.abs(bottom-table_z)<=band
    return dict(surface_fraction=float(np.mean(touching)),particle_fraction=raw,
                basis='projected_lower_surface',contact_area_m2=float(np.sum(touching)*cell*cell))
