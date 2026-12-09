"""Hash-check the immutable source archives of the published records."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECORDS = {
    "2026-12-08_cfg07_muon": {
        "code_id": "3176521e38aed6e4c7d3ac267af41cf90ac79dcd1acf4873dc0e94b90cf2b724",
        "helper": "pipeline.py",
        "helper_id": "84b5f4b78b9f21ec47a71cbc928fd971ecf303580514b63bf773bc93c4ca4f01",
    },
    "2026-11-26_joint_muon": {
        "code_id": "dc1cb6a9ccfe4230ab7bc71c201ee7ccbc3ecae67a4f165179f4d831252f5faa",
        "helper": "pipeline.py",
        "helper_id": "84b5f4b78b9f21ec47a71cbc928fd971ecf303580514b63bf773bc93c4ca4f01",
    },
    "2026-11-09_joint_adam": {
        "code_id": "7458df4073505c1565dc545978c156f44aa5ee62dd76c5a7153268175d986f6a",
        "helper": "seeded_pipeline.py",
        "helper_id": "032e3699e7756c18c2b3a37461e4e1dc478eb59a6b8e1c5c5eea9d153b9195b5",
    },
}


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def tree_id(folder):
    files = {
        str(path.relative_to(folder)): digest(path)
        for path in folder.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(), len(files)


def main():
    for name, spec in RECORDS.items():
        record = ROOT / "records" / name
        code_id, count = tree_id(record / "snapshot")
        if code_id != spec["code_id"] or digest(record / spec["helper"]) != spec["helper_id"]:
            raise SystemExit(f"{name}: archived record source checksum mismatch")
        print(f"{name}: verified {count} public source files and the launcher.", flush=True)


if __name__ == "__main__":
    main()
