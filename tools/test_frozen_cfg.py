"""CPU-only identity regressions: python3 -m unittest discover -s tools -p 'test_*.py'."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parent.parent
RECORD = REPO / "records/2026-12-08_cfg07_muon"


class FrozenCFGIdentityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.record = Path(self.temp.name) / "record"
        shutil.copytree(RECORD / "snapshot", self.record / "snapshot",
                        ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copyfile(RECORD / "PROVENANCE.json", self.record / "PROVENANCE.json")
        (self.record / "original").mkdir()
        shutil.copyfile(RECORD / "original/identity.json", self.record / "original/identity.json")
        self.code = self.record / "snapshot/code"
        self.loader = self.load(self.code / "runtime/frozen_cfg.py")
        self.arch = json.loads((self.code / "candidate_spec.json").read_text())
        self.identity = json.loads((self.record / "original/identity.json").read_text())
        self.env = patch.dict(os.environ, {"SM_CODE_ID": self.tree_id(self.code.parent)})
        self.env.start()
        self.addCleanup(self.env.stop)

    @staticmethod
    def load(path):
        spec = importlib.util.spec_from_file_location("tested_frozen_cfg", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def tree_id(self, folder):
        files = {str(p.relative_to(folder)): self.loader.digest(p.read_bytes())
                 for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
        return self.loader.digest(json.dumps(files, sort_keys=True).encode())

    def check(self, identity):
        self.loader.validate(self.arch, {"experiment_identity": identity})

    def test_original_checkpoint(self):
        self.check(self.identity)

    def test_snapshot_launcher_checkpoint(self):
        self.check({**self.identity, "code": os.environ["SM_CODE_ID"]})

    def test_code_only_checkpoint(self):
        code_id = self.loader.code_identity()
        os.environ["SM_CODE_ID"] = code_id
        self.check({**self.identity, "code": code_id})

    def test_fresh_checkpoint_needs_no_archive(self):
        (self.record / "PROVENANCE.json").unlink()
        self.check({**self.identity, "code": os.environ["SM_CODE_ID"]})

    def test_unknown_release_rejected(self):
        with self.assertRaises(ValueError):
            self.check({**self.identity, "code": "0" * 64})

    def test_other_candidate_rejected(self):
        with self.assertRaises(ValueError):
            self.check({**self.identity, "candidate": "another-candidate"})

    def test_other_original_identity_rejected(self):
        with self.assertRaises(ValueError):
            self.check({**self.identity, "data": "0" * 64})

    def test_missing_provenance_rejected(self):
        (self.record / "PROVENANCE.json").unlink()
        with self.assertRaises(ValueError):
            self.check(self.identity)

    def test_changed_publication_rejected_even_with_fresh_declaration(self):
        source = self.code / "runtime/cfg_live.py"
        source.write_bytes(source.read_bytes() + b"\n# changed\n")
        os.environ["SM_CODE_ID"] = self.tree_id(self.code.parent)
        with self.assertRaises(ValueError):
            self.check(self.identity)

    def test_provenance_original_release_mismatch_rejected(self):
        path = self.record / "PROVENANCE.json"
        provenance = json.loads(path.read_text())
        provenance["run_code_sha256"] = "0" * 64
        path.write_text(json.dumps(provenance))
        with self.assertRaises(ValueError):
            self.check(self.identity)

    def test_architecture_mismatch_rejected(self):
        arch = copy.deepcopy(self.arch)
        arch["candidate_id"] = "another-candidate"
        with self.assertRaises(ValueError):
            self.loader.validate(arch)

    def test_current_code_declaration_mismatch_rejected(self):
        os.environ["SM_CODE_ID"] = "0" * 64
        with self.assertRaises(ValueError):
            self.check(self.identity)

    def test_working_train_factory_still_accepts_fresh_checkpoint(self):
        loader = self.load(REPO / "train/runtime/frozen_cfg.py")
        os.environ["SM_CODE_ID"] = loader.code_identity()
        arch = json.loads((REPO / "train/candidate_spec.json").read_text())
        loader.validate(arch, {"experiment_identity": {
            **self.identity, "candidate": arch["candidate_id"],
            "code": os.environ["SM_CODE_ID"],
        }})


if __name__ == "__main__":
    unittest.main()
