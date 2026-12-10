"""Explicit recorded task ordering with unchanged grasp and physical checks."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from .runtime_v27 import Episode as BaseEpisode

class Episode(BaseEpisode):

    def pickup_order(self):
        order = getattr(self.args, 'repair_pickup_order', None)
        if order is None:
            return super().pickup_order()
        if sorted(order) != ['bottle0', 'bottle1']:
            raise ValueError('Invalid explicit bottle order')
        self.result['repair_pickup_order'] = list(order)
        return tuple(order)
