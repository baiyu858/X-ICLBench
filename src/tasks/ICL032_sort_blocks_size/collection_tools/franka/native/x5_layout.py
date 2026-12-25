"""Exact first-pass source correspondence and explicitly bounded retry audits."""
from pathlib import Path
import hashlib,json,math
import numpy as np
def verify_x5_layout(layout, output, layout_path):
 meta = layout['icl032_layout']['x5_source']
 source_path = Path(layout_path).resolve().parent / meta['source_path']
 raw = source_path.read_bytes()
 if hashlib.sha256(raw).hexdigest() != meta['layout_sha256']:
  raise ValueError(f'X5 layout digest mismatch: {source_path}')
 source=json.loads(raw);objects={b['label']:b for b in layout['Rigid']['block']};checks={}
 adjustment=layout['icl032_layout'].get('retry_adjustment');changes=adjustment['objects'] if adjustment else {}
 for b in source['blocks']:
  o=objects[b['name']];category,index=b['asset'].split('/');d=changes.get(b['name'],dict(dx=0,dy=0,yaw_deg=0));yaw=math.radians(d['yaw_deg'])/2
  assert max(abs(d['dx']),abs(d['dy']))<=.012+1e-12 and abs(d['yaw_deg'])<=8
  xy=np.asarray(b['initial_xy'])+[d['dx'],d['dy']];q=[math.cos(yaw),0,0,math.sin(yaw)]
  checks[b['name']]=bool(o['category']==category and o['category_idx']==int(index) and np.allclose(o['default_pos'][:2],xy,atol=1e-12,rtol=0) and np.array_equal(o['scale'],b['scale']) and np.array_equal(o['visual']['color'],b['color']) and np.allclose(o['default_ori'],q,atol=1e-12,rtol=0) and np.array_equal(layout['sort_goal']['target_xy'][b['name']],b['target_xy']))
 order=[b['name'] for b in sorted(source['blocks'],key=lambda b:b['target_slot'])]
 assert all(checks.values()) and layout['sort_goal']['order_left_to_right']==order and source['goal']['order']=='ascending_size'
 out=Path(output);(out/'source_layout.json').write_bytes(raw)
 report=dict(passed=True,source_episode=meta['episode'],source_layout_sha256=meta['layout_sha256'],checks=checks,order=source['goal']['order'],exact_initial_source=not bool(adjustment),retry_adjustment=adjustment,height='supported on current central Franka tabletop',hardware='current central Franka configuration')
 (out/'x5_layout_correspondence.json').write_text(json.dumps(report,indent=2)+'\n');return report
