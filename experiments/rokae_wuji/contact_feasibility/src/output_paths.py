"""Paths for a single isolated offline experiment."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = Path(os.environ["WUJI_CONTACT_OUTPUT"]).resolve()
CONTACT_SEED = ROOT / "inputs/contact_seed.json"
