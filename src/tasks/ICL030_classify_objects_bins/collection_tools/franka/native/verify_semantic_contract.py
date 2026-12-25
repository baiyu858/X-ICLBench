from pathlib import Path
import json,copy,numpy as np
from semantic_success import evaluate
from success import TARGETS
B=Path(__file__).resolve().parents[1];m=json.loads((B/'source/x5/clean/episode_000/layout_manifest.json').read_text());models={o['label']:o for o in m['objects']};state={}
for label,model in models.items():
 p=np.array(model['position_m'],float)
 if label in TARGETS:
  bucket=models[TARGETS[label]];p=np.array(bucket['position_m'])+np.r_[m['slots_local_xy'][label],-.0355+.003-model['low_m'][2]]
 state[label]={'position_m':p.tolist(),'quaternion_wxyz':[1.,0,0,0],'linear_velocity_mps':[0.,0,0],'angular_velocity_radps':[0.,0,0]}
m.pop('settled_initial_state',None)
for label in TARGETS:
 if models[label]['role']=='already_sorted':models[label]['position_m']=state[label]['position_m']
samples=[{'timestamp':i/30,'objects':copy.deepcopy(state),'grippers_open':True,'robot_back_to_origin':True,'grippers_retreated':True} for i in range(61)]
a=evaluate(samples,m);assert a['success'],a
bad=copy.deepcopy(samples)
for f in bad:f['objects']['cat1_1']['position_m']=state['basket0']['position_m']
b=evaluate(bad,m);assert not b['success'] and 'wrong_bin_or_outside:cat1_1' in b['failure_reasons'],b
bad=copy.deepcopy(samples);bad[-1]['grippers_open']=False;c=evaluate(bad,m);assert not c['success'] and 'release_not_verified' in c['failure_reasons']
bad=copy.deepcopy(samples)
for f in bad:f['objects']['cat0_0']['position_m'][2]+=.3
d=evaluate(bad,m);assert not d['success'] and 'not_resting_in_bin:cat0_0' in d['failure_reasons']
report={'passed':True,'tests':['all seven correct and stable pass','wrong-category pen rejected','closed gripper rejected','floating object rejected'],'note':'CPU acceptance contract only; no physical execution claimed'};(B/'reports/semantic_acceptance_cpu.json').write_text(json.dumps(report,indent=2));print(report)
