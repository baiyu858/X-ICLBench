m=load('control');c.insert=m.Control.insert.__get__(c,type(c))
p,oR=c.pose('tube1');upright=Rotation.align_vectors(np.array([[0.,0.,1.]]),oR[:,1].reshape(1,3))[0].as_matrix()@oR
c.insert('right','tube1',c.holes[5],upright);c.grips['right']=.04;c.tick('diagnostic_release',30)
print('SERVO_SUCCESS',json.dumps(c.state('tube1')),flush=True)
