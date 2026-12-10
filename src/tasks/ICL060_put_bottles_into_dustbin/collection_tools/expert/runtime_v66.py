"""Screen compacted approach routes before selecting a physical grasp."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from . import runtime as core
from .runtime_v65 import Episode as BaseEpisode

class ScreenedApproachBackend(core.Backend):

    def plan_pose(self, index, current, position, orientation, phase, carried=None):
        if phase != 'approach':
            self.__dict__.pop('_pending_approach_path', None)
            return super().plan_pose(index, current, position, orientation, phase, carried)
        try:
            path = super().plan_pose(index, current, position, orientation, phase, carried)
            arm = self.env.arms[index]
            previous = self.__dict__.pop('_pending_approach_path', None)
            full_path = path if previous is None else core.np.concatenate((previous, path[1:]))
            compacted = core.compact_path(full_path, arm.kine)
            core.checked_route(compacted, arm.kine, self.route_bounds, 'approach')
        except BaseException:
            self.__dict__.pop('_pending_approach_path', None)
            raise
        if previous is None:
            self._pending_approach_path = path
        return path

    def plan_open_descent(self, *args, **kwargs):
        self.__dict__.pop('_pending_approach_path', None)
        return super().plan_open_descent(*args, **kwargs)
core.Backend = ScreenedApproachBackend

class Episode(BaseEpisode):
    pass
