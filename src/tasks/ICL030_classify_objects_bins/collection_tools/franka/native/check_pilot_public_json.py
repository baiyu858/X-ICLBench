from pathlib import Path
from franka_config.t32_json import validate_json
p=Path(__file__).resolve().parents[1]/'attempts/clean_episode000_20261119T065300'
print(validate_json(p))
