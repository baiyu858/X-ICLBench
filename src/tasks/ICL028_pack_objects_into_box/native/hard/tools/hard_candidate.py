"""Offline candidate extension; shared asset hashes checked once, no physics claim."""
from pathlib import Path
import argparse,json,sys
R=Path(__file__).resolve().parents[3];sys.path[:0]=[str(R/'src'),str(R/'runtime')]
from layout import sample
from hard_clutter import placement_for_manifest,mixed_sampler
from hard_profile import config,BATCH_SEED
from shared_runtime.distractor_assets import load_distractor_catalog
import shared_runtime.hard_scene as hs
p=argparse.ArgumentParser();p.add_argument('--slot',type=int,required=True);p.add_argument('--attempt',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
cfg=config(a.slot);cat=load_distractor_catalog(cfg.catalog_path);hs.load_distractor_catalog=lambda path:cat
for n in range(2000):
 seed=7800000+a.slot*1000+a.attempt*500+n
 if seed%3!=a.slot%3:continue
 try:
  _,m=sample(seed,'hard');placement,context=placement_for_manifest(m);mixed_sampler(context)(seed,episode_index=a.slot,batch_seed=BATCH_SEED,config=cfg,light_paths=['/World/NativeLight'],**placement)
 except (ValueError,RuntimeError):continue
 a.output.write_text(json.dumps({'seed':seed,'manifest':m,'scope':'offline placement only'},indent=2)+'\n');break
else:raise RuntimeError('No feasible candidate')
