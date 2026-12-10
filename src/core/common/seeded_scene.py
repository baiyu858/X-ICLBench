"""Seeded tabletop placement that retains native object definitions."""
import random


def perturb_xy(layout, seed, labels, *, radius):
    """Sample bounded XY offsets for selected objects before simulator reset."""
    rng = random.Random(seed)
    for kind in ('Rigid', 'Geometry', 'Articulation'):
        for group in layout.get(kind, {}).values():
            for item in group:
                if item.get('label') not in labels:
                    continue
                for axis, limit in enumerate(('xlim', 'ylim')):
                    coordinate = item['default_pos'][axis] + rng.uniform(-radius, radius)
                    item['default_pos'][axis] = coordinate
                    item[limit] = [coordinate, coordinate]
    return layout
