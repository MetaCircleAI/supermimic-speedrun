"""Install and validate the G1 robot meshes in the active Python environment."""

import argparse
import shutil
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath

import unisupermimic_g1

REPO_ID = "lvhaidong/LAFAN1_Retargeting_Dataset"
URDF_REMOTE_PATH = "robot_description/g1/g1_29dof_rev_1_0.urdf"
G1_DIR = Path(unisupermimic_g1.__file__).resolve().parent / "assets/robots/g1"
MESH_DIR = G1_DIR / "assets"
URDF_PATH = MESH_DIR / "supermimic/g1_29dof_rev_1_0.urdf"
SCENE_XML = G1_DIR / "scene_supermimic.xml"


def required_mesh_names(urdf_path):
    root = ET.parse(urdf_path).getroot()
    names = sorted({PurePosixPath(mesh.get("filename", "")).name for mesh in root.iter("mesh")})
    if not names or any(not name for name in names):
        raise ValueError(f"no valid mesh references in {urdf_path}")
    return names


def download_assets():
    from huggingface_hub import HfApi, hf_hub_download

    remote_files = set(HfApi().list_repo_files(REPO_ID, repo_type="dataset"))
    if URDF_REMOTE_PATH not in remote_files:
        raise FileNotFoundError(f"missing remote URDF: {URDF_REMOTE_PATH}")
    downloaded = 0
    reused = 0
    with tempfile.TemporaryDirectory(prefix="supermimic-assets-") as temp_dir:

        def fetch(remote_path, target):
            nonlocal downloaded, reused
            if target.is_file() and target.stat().st_size > 0:
                reused += 1
                return
            source = Path(
                hf_hub_download(
                    repo_id=REPO_ID,
                    filename=remote_path,
                    repo_type="dataset",
                    local_dir=temp_dir,
                )
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(source, target)
            downloaded += 1

        fetch(URDF_REMOTE_PATH, URDF_PATH)
        for mesh_name in required_mesh_names(URDF_PATH):
            remote_path = f"robot_description/g1/meshes/{mesh_name}"
            if remote_path not in remote_files:
                raise FileNotFoundError(f"missing remote mesh: {remote_path}")
            fetch(remote_path, MESH_DIR / mesh_name)
    print(f"Asset download: {downloaded} downloaded, {reused} reused")


def validate_assets():
    import mujoco

    mesh_names = set(required_mesh_names(URDF_PATH))
    robot_root = ET.parse(G1_DIR / "supermimic.xml").getroot()
    for mesh in robot_root.findall("./asset/mesh"):
        name = PurePosixPath(mesh.get("file", "")).name
        if name not in mesh_names or not (MESH_DIR / name).is_file():
            raise FileNotFoundError(f"unresolved mesh: {name}")
    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    if model.njnt != 30 or model.nq != 36 or model.nv != 35 or model.nu != 29:
        raise ValueError("unexpected G1 model dimensions")
    print(f"G1 robot assets validated in {G1_DIR}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if not args.validate_only:
        download_assets()
    validate_assets()


if __name__ == "__main__":
    main()
