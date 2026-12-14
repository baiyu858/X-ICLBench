"""One deeper physical grasp trial with v7 transfer preflight."""
from pathlib import Path
import hotload

def run(c,start_index=0):
 root=Path(__file__).resolve().parent
 strategy=hotload.load('grip_v9_continuation',root/'continuation_transfer_strategy_v7.py')
 strategy.base=hotload.load('deeper_grip_base_v9',root/'deeper_grip_base_v9.py')
 return strategy.run(c,start_index=start_index)
