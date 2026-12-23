"""Task-private soft-reset fix: reuse five healthy render products."""
def install():
 from env.camera_manager.capture.tiled_capture_manager import TiledCaptureManager
 if getattr(TiledCaptureManager,'_icl035_reuse_installed',False):return
 original=TiledCaptureManager.reset
 def reset(manager):
  paths=[[c.prim_path for c in row] for row in manager.camera_manager.cameras]
  expected=len(manager.camera_manager.camera_names[0])
  if manager.tiled_cameras and manager.camera_prim_paths==paths and len(manager.tiled_cameras)==expected and len(manager.tiled_render_products)==expected:
   manager._icl035_reused_resets=getattr(manager,'_icl035_reused_resets',0)+1
   return
  if manager.tiled_cameras or manager.tiled_render_products:
   for camera in manager.tiled_cameras:
    for annotator in camera._annotators.values():annotator.detach(camera._render_product_path)
    camera._render_product.destroy()
   manager.tiled_cameras.clear();manager.tiled_render_products.clear();manager.annotator.clear();manager.annotator_type.clear();manager.annotator_device.clear();manager._output_buffers.clear()
  manager.cameras=manager.camera_manager.cameras;manager.camera_names=manager.camera_manager.camera_names
  return original(manager)
 TiledCaptureManager.reset=reset;TiledCaptureManager._icl035_reuse_installed=True
