"""Add small rounded visible grip surfaces to the articulated shared red tongs.

The source asset and the previously validated derivative remain untouched.
Both sleeves belong to the moving rails.  The original rail collision meshes
remain physical; the added surface only fills the visual gap at the finger pads.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "assets" / "red_food_tongs_articulated.usda"
OUTPUT = HERE / "assets" / "red_food_tongs_articulated_grip.usda"


def sleeve(name: str, x: float) -> str:
    return f'''
        def Capsule "{name}" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            uniform token axis = "Y"
            double height = 0.03
            double radius = 0.005
            double3 xformOp:translate = ({x}, 0.025, 0)
            uniform token[] xformOpOrder = ["xformOp:translate"]
            rel material:binding = </Tongs/Looks/Red>
        }}
'''


def main() -> None:
    text = SOURCE.read_text()
    for rail, x in (("LeftRail", -0.013), ("RightRail", 0.013)):
        start = text.index(f'    def Xform "{rail}" (')
        mass = text.index('        float physics:mass = 0.035', start)
        at = text.index('\n', mass) + 1
        text = text[:at] + sleeve("FingerGripSleeve", x) + text[at:]
    OUTPUT.write_text(text)
    provenance = {
        "source_articulated_asset": str(SOURCE),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "original_shared_asset": json.loads(SOURCE.with_suffix('.provenance.json').read_text())['source'],
        "derivative": str(OUTPUT),
        "modification": "two rounded 30 mm rail mounted visible finger grip sleeves; original rail collision meshes retained",
        "sleeve_center_x_m": {"LeftRail": -0.013, "RightRail": 0.013},
        "sleeve_center_y_m": 0.025,
        "sleeve_radius_m": 0.005,
    }
    OUTPUT.with_suffix('.provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps(provenance, indent=2))


if __name__ == '__main__':
    main()
