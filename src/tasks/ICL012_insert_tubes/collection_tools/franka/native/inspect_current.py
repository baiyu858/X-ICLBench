from PIL import Image
import numpy as np,json
c.env.render();rec=c.rec['cam_head'];payload=rec._capture_manager.step(env_ids=[0],cam_ids=rec._camera_ids);frame=np.asarray(payload[0]['rgb'][0]['data'])[...,:3];Image.fromarray(frame).save(TASK/'reports/third_current.jpg')
d={'tubes':{k:c.state(k) for k in c.rigid},'hands':{s:c.hand(s)[0].tolist() for s in c.robots},'spins':c.report.get('upright_spin_deg')};(TASK/'reports/third_current.json').write_text(json.dumps(d,indent=2));print('CURRENT',json.dumps(d),flush=True)
