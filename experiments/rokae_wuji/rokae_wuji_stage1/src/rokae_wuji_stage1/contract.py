"""Source identity and canonical joint order, without importing a simulator."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
HANDSON = Path(os.environ.get("HANDSON_ROOT", ROOT / "vendor/HandsOn")).expanduser().resolve()
SHA = "c9598b53fc2a01355e74837de397bd7b2b1ab602"
XML_DIR = HANDSON / "handson/handson/sim/envs/xmls"


def source_contract(side):
    if side not in ("left", "right"):
        raise ValueError(side)
    head = subprocess.check_output(["git", "-C", str(HANDSON), "rev-parse", "HEAD"], text=True).strip()
    if head != SHA:
        raise RuntimeError(f"Wrong HandsOn commit: {head}")
    path = XML_DIR / f"rokae_wuji1_{side}.xml"
    root = ET.parse(path).getroot()
    canonical = [f"joint{i}_{side}" for i in range(1, 8)] + [
        f"{side}_finger{f}_joint{j}" for f in range(1, 6) for j in range(1, 5)
    ]
    joints = {j.attrib["name"]: dict(j.attrib) for j in root.findall(".//joint") if "name" in j.attrib}
    if set(joints) != set(canonical) or len(joints) != 27:
        raise RuntimeError(f"Source joint mismatch for {side}: {list(joints)}")
    assets = []
    for mesh in root.findall(".//asset/mesh"):
        p = (path.parent / mesh.attrib["file"]).resolve()
        if not p.is_file() or p.read_bytes()[:42].startswith(b"version https://git-lfs"):
            raise RuntimeError(f"Missing real mesh payload: {p}")
        assets.append({"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    return {"side": side, "commit": SHA, "source_mjcf": str(path),
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "canonical_names": canonical, "arm_names": canonical[:7], "hand_names": canonical[7:],
            "xml_joint_attributes": joints, "root_body": root.find("worldbody/body").attrib["name"],
            "palm_body": f"{side}_palm_link", "mesh_assets": assets}


def write_provenance():
    result = {s: source_contract(s) for s in ("left", "right")}
    (ROOT / "configs/source_contract.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def source_fk(side, joint_values):
    """Independent source-MJCF link FK for checking measured PhysX link frames."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    body_root = ET.parse(XML_DIR / f"rokae_wuji1_{side}.xml").getroot().find('worldbody/body')
    transforms = {}
    def visit(body, parent):
        local = np.eye(4)
        local[:3, 3] = np.fromstring(body.get('pos', '0 0 0'), sep=' ')
        quat = np.fromstring(body.get('quat', '1 0 0 0'), sep=' ')
        local[:3, :3] = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
        current = parent @ local
        for joint in body.findall('joint'):
            pivot = np.fromstring(joint.get('pos', '0 0 0'), sep=' ')
            rotation = np.eye(4)
            rotation[:3, :3] = Rotation.from_rotvec(
                np.fromstring(joint.get('axis', '0 0 1'), sep=' ') * joint_values[joint.attrib['name']]).as_matrix()
            rotation[:3, 3] = pivot - rotation[:3, :3] @ pivot
            current = current @ rotation
        transforms[body.attrib['name']] = current
        for child in body.findall('body'):
            visit(child, current)
    visit(body_root, np.eye(4))
    return transforms


if __name__ == "__main__":
    result = write_provenance()
    print(json.dumps({s: {"joints": len(d["canonical_names"]), "meshes": len(d["mesh_assets"]),
                           "root_body": d["root_body"]} for s, d in result.items()}, indent=2))
