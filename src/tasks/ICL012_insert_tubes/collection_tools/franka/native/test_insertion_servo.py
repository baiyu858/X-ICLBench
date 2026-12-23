m=load('control')
c.insert=m.Control.insert.__get__(c,type(c))
from scipy.spatial.transform import Rotation
import numpy as np,json
p,oR=c.pose('tube1');upright=Rotation.align_vectors(np.array([[0.,0.,1.]]),oR[:,1].reshape(1,3))[0].as_matrix()@oR
p[2]=.86;c.object_move('right','tube1',p,upright,'diagnostic_withdraw',duration=.5)
c.insert('right','tube1',c.holes[5],upright)
c.grips['right']=.04;c.tick('diagnostic_release',30)
print('SERVO_RESULT',json.dumps(c.state('tube1')),flush=True)
