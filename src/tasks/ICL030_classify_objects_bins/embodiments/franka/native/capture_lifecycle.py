"""Task-local lifecycle repair: reuse valid products and release replaced products."""
def install():
 from env.camera_manager.capture.camera_view import CameraView
 from env.camera_manager.capture.tiled_capture_manager import TiledCaptureManager
 def cleanup(view):
  product=getattr(view,'_render_product',None)
  if product is not None:
   for annotator in getattr(view,'_annotators',{}).values():annotator.detach(product.path)
   product.destroy();view._render_product=None
  view._tiled_render_product=None
 CameraView._clean_up_tiled_sensor=cleanup
 def reset(manager):
  cameras=manager.camera_manager.cameras;names=manager.camera_manager.camera_names
  paths=[[c.prim_path for c in row] for row in cameras]
  manager.cameras=cameras;manager.camera_names=names;manager.num_cams=len(cameras[0])
  if paths==manager.camera_prim_paths and len(manager.tiled_cameras)==manager.num_cams:
   print('ICL030_CAPTURE_PRODUCTS_REUSED',manager.num_cams,flush=True);return
  for view in manager.tiled_cameras:cleanup(view)
  manager.tiled_cameras.clear();manager.tiled_render_products.clear();manager.annotator.clear();manager.annotator_type.clear();manager.annotator_device.clear();manager._output_buffers.clear();manager.init_cameras()
  assert len(manager.tiled_cameras)==manager.num_cams
  print('ICL030_CAPTURE_PRODUCTS_REPLACED',manager.num_cams,flush=True)
 TiledCaptureManager.reset=reset
