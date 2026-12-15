"""Native tiled RGB plus common front cameras with unique retry products."""
from shared_runtime.tiled_video_capture import RGBVideoRecorder as NativeRecorder
from native_franka_dataset import FrankaModalities, capture_due


class RGBVideoRecorder(NativeRecorder):
    def __init__(self,*args,common,adapter=None,preview_only=False,**kwargs):
        self._common=common
        self._closed=False
        self._physics_steps=0
        self.modalities=None if preview_only else FrankaModalities(args[0],adapter,args[1].parent,common)
        super().__init__(*args,episode_writer=self.modalities,**kwargs)
        if self.modalities is not None:self.modalities.configure(self.camera_videos)

    def warmup(self,*,render_frames=10):
        for _ in range(render_frames):self._task_env.render()
        self._task_env.sim_step(render=True)
        # The first recorded observation defines the episode's t=0.
        self.capture(force=True)

    def capture(self,*,force=False):
        if not force:
            self._physics_steps+=1
            if self.modalities is not None:self.modalities.step=self._physics_steps
            if not capture_due(self._physics_steps,self.frame_count,float(self._task_env.dt),self._fps):return
        return super().capture(force=True)

    def close(self):
        if self._closed:return
        self._closed=True
        try:
            super().close()
        finally:
            if self.modalities is not None:self.modalities.close(self.frame_count)

    def _setup_third_person_cameras(self):
        import omni.replicator.core as rep
        from pxr import Gf,UsdGeom,Tf
        stage=self._task_env.scene_manager.stage
        suffix=Tf.MakeValidIdentifier(self.output_path.parent.name)
        try:
            for name,spec in self._common['cameras']['front'].items():
                path='/World/'+name
                camera=UsdGeom.Camera.Define(stage,path)
                xf=UsdGeom.Xformable(camera.GetPrim());xf.ClearXformOpOrder()
                xf.AddTranslateOp(opSuffix=suffix).Set(Gf.Vec3d(*spec['pos']))
                q=spec['quat_wxyz']
                xf.AddOrientOp(opSuffix=suffix).Set(Gf.Quatf(q[0],*q[1:]))
                camera.CreateFocalLengthAttr(spec['focal_length_mm'])
                camera.CreateHorizontalApertureAttr(spec['horizontal_aperture_mm'])
                camera.CreateVerticalApertureAttr(spec['vertical_aperture_mm'])
                camera.CreateClippingRangeAttr(Gf.Vec2f(*spec['clipping_range_m']))
                product=rep.create.render_product(path,tuple(spec['resolution']),name=name+'_'+suffix)
                record=dict(product=product,rgb=None,depth=None,resolution=tuple(spec['resolution']))
                self._third_person[name]=record
                record['rgb']=rep.AnnotatorRegistry.get_annotator('rgb',device='cpu',do_array_copy=True)
                record['rgb'].attach(product)
                record['depth']=rep.AnnotatorRegistry.get_annotator('distance_to_image_plane',device='cpu',do_array_copy=True)
                record['depth'].attach(product)
        except Exception:
            self._cleanup_third_person()
            raise
