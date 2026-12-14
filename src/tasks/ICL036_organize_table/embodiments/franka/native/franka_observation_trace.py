"""Direct JPEG observations and all executed physics-step targets, bounded memory."""
import h5py
import numpy as np
import cv2

class ObservationTrace:
    def __init__(self,path,cameras):
        self.file=h5py.File(path,'x')
        v=h5py.vlen_dtype(np.dtype('uint8'))
        self.images={c:self.file.create_dataset('vision/'+c+'/colors',(0,),maxshape=(None,),dtype=v) for c in cameras}
        self.times=self.file.create_dataset('control/time_s',(0,),maxshape=(None,),dtype='f8',chunks=True)
        self.targets=self.file.create_dataset('control/targets',(0,18),maxshape=(None,18),dtype='f4',chunks=True)
        self.pending=[]
    def control(self,time_s,targets):
        self.pending.append((time_s,np.concatenate([targets[s] for s in ('left','right')])))
        if len(self.pending)>=256:self.flush()
    def flush(self):
        if not self.pending:return
        i=len(self.times);j=i+len(self.pending)
        self.times.resize((j,));self.targets.resize((j,18))
        self.times[i:j]=[r[0] for r in self.pending];self.targets[i:j]=[r[1] for r in self.pending];self.pending=[]
    def observation(self,frames):
        for c,frame in frames.items():
            ok,jpeg=cv2.imencode('.jpg',cv2.cvtColor(frame,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,95])
            if not ok:raise ValueError('JPEG encode failed')
            d=self.images[c];n=len(d);d.resize((n+1,));d[n]=jpeg.reshape(-1)
    def close(self):
        self.flush();self.file.close()
