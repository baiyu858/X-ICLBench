"""Bounded physical axial-feed trial with v7 transfer-continuation checks."""
from pathlib import Path
import hotload

def run(c,start_index=0):
 root=Path(__file__).resolve().parent
 strategy=hotload.load('feed_v8_continuation',root/'continuation_transfer_strategy_v7.py')
 strategy.base=hotload.load('measured_feed_base_v8',root/'measured_feed_base_v8.py')
 return strategy.run(c,start_index=start_index)
