"""Initialize tiled render products once for immutable resident camera paths."""
def install(env):
    manager = env.capture_manager
    if getattr(manager, '_icl001_resident_camera_state', None) is not None:
        return manager._icl001_resident_camera_state
    native_reset = manager.reset
    state = dict(strategy='reuse_five_tiled_products_for_stable_camera_paths_v1',
                 initializations=0, reused_resets=0)
    def reset():
        cameras = env.camera_manager.cameras
        paths = [[camera.prim_path for camera in row] for row in cameras]
        assert len(paths) == 1 and len(paths[0]) == 5
        if not manager.tiled_cameras:
            native_reset()
            state['initializations'] += 1
        else:
            assert manager.camera_prim_paths == paths, 'Resident camera paths changed'
            assert len(manager.tiled_cameras) == len(manager.tiled_render_products) == 5
            assert len(manager.annotator_type) == 5, 'Tiled annotator accumulation'
            manager.cameras = cameras
            manager.camera_names = env.camera_manager.camera_names
            state['reused_resets'] += 1
        assert manager.camera_prim_paths == paths
        assert len(manager.tiled_cameras) == len(manager.tiled_render_products) == 5
        state['camera_paths'] = paths
        state['active_tiled_products'] = len(manager.tiled_render_products)
    manager.reset = reset
    manager._icl001_resident_camera_state = state
    return state
