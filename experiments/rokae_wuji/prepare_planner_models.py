"""Resolve checked-in Stage 3 planner templates to a local HandsOn checkout."""
import argparse
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent


def materialize(stage, handson):
    project = ROOT / f"rokae_wuji_stage{stage}"
    source = project / "model_templates"
    output = project / "models"
    if output.exists():
        raise ValueError(f"Model folder already exists: {output}")
    with tempfile.TemporaryDirectory(dir=project) as scratch:
        staging = Path(scratch) / "models"
        for template in sorted(source.rglob("*")):
            if not template.is_file():
                continue
            target = staging / template.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            text = template.read_text().replace("@HANDSON_ROOT@", str(handson))
            text = text.replace("@MODELS_ROOT@", str(output))
            if target.suffix == ".urdf":
                for mesh in ET.fromstring(text).iter("mesh"):
                    path = Path(mesh.attrib["filename"])
                    if not path.is_file():
                        raise FileNotFoundError(path)
            target.write_text(text)
        staging.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handson-root", type=Path, required=True)
    parser.add_argument("--stage", choices=("3", "3_5"), required=True)
    args = parser.parse_args()
    materialize(args.stage, args.handson_root.expanduser().resolve())


if __name__ == "__main__":
    main()
