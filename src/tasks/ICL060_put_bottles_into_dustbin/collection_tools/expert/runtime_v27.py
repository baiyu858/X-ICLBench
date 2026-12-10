"""Prioritize physically reached grasps while preserving full transfer preflight."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from .runtime_v26 import Episode as BaseEpisode
from .runtime_v25 import Episode as GraspEpisode

class Episode(BaseEpisode):

    def _search_pick(self, label):
        self.args.lying_pregrasp_distances = (0.02, 0.04, 0.065)
        return GraspEpisode._search_pick(self, label)
