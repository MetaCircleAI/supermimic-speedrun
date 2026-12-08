"""Load the checked policy export through the record's train and eval factories."""
import hashlib
import json
import os
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def code_identity():
    files = {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in ROOT.rglob("*")
             if p.is_file() and "__pycache__" not in p.parts}
    return digest(json.dumps(files, sort_keys=True).encode())


def validate(arch, checkpoint=None):
    expected = json.loads((ROOT / "candidate_spec.json").read_text())
    code = code_identity()
    parent_files = {str(p.relative_to(ROOT.parent)): digest(p.read_bytes()) for p in ROOT.parent.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    parent_code = digest(json.dumps(parent_files, sort_keys=True).encode())
    if arch != expected or os.environ["SM_CODE_ID"] not in (code, parent_code):
        raise ValueError("Frozen CFG architecture or code identity mismatch")
    if checkpoint is not None:
        identity = checkpoint["experiment_identity"]
        if identity["candidate"] != arch["candidate_id"] or identity["code"] != code:
            raise ValueError("Checkpoint belongs to a different CFG or code release")


def build(arch, *, muon, checkpoint=None):
    from unisupermimic.rl.algos.supermimic import networks

    validate(arch, checkpoint)
    modules = []
    for name in ("cfg_live", "policy_export"):
        path = ROOT / "runtime" / (name + ".py")
        source = path.read_bytes()
        if digest(source) != arch[name + "_sha256"]:
            raise ValueError(f"Frozen CFG source mismatch: {name}")
        module = ModuleType(name)
        module.__file__ = str(path)
        sys.modules[name] = module
        exec(compile(source, str(path), "exec"), module.__dict__)
        modules.append(module)
    adapter, core = modules
    if core.SETTING != arch["setting"]:
        raise ValueError("Policy export disagrees with frozen setting")
    return adapter.build_live(core, networks, muon=muon)
