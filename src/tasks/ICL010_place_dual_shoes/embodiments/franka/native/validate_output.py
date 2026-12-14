"""Task-local adapter to the unchanged frozen shared Franka validator."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"ICL001_pick_place_block"))
from ICL001_pick_place_block.validate_output import validate
