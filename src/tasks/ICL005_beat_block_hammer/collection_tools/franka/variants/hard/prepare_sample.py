import json,hashlib,time
from pathlib import Path
T=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2)+'\n')
src=T/'source/x5/clean/ep_000';layout=json.loads((src/'official_layout.json').read_text());result=json.loads((src/'result.json').read_text());seed=result['seed']
layout['icl005_layout']=dict(coordinate_frame='world',seed=seed,source_episode='clean/ep_000',appearance=dict(table_style='clean',light_color='native',seed=seed))
p=T/'inputs/franka/clean/ep_000/layout.json';save(p,layout)
clock=json.loads((src/'video_clocks.json').read_text())['video.mp4']
row=dict(source_episode='clean/ep_000',source_number=0,source_path='/nas/ouziyi/datasets/sim/ICL005_beat_block_hammer/clean/ep_000',source_video=clock,franka_limit_s=clock['duration_s']+4,source_layout_sha256=sha(src/'official_layout.json'),output_episode='clean/episode_000',existing_path='/nas/ouziyi/datasets/sim_franka/ICL005_beat_block_hammer/clean/episode_000',action='sample_repair_candidate',status='candidate_only_existing_preserved')
save(T/'reports/sample_source_mapping.json',row)
save(T/'configs/sample_plan.json',dict(task='ICL005',franka_config_sha256=sha(Path('/autodl-fs/data/kangning/franka_config/franka.yml')),entries=[dict(split='clean',episode_id=0,source_episode=row['source_episode'],output_episode=row['output_episode'],layout=str(p),layout_sha256=sha(p))]))
print(json.dumps(row))
