"""Hash a ZIP with only equal-length archive-root names changed, without writing it."""

import argparse
import hashlib
import json
import struct
import zipfile
from pathlib import Path


def prove(source, target_root, expected_source, expected_target):
    replacements = []
    with zipfile.ZipFile(source) as archive, source.open("rb") as stream:
        entries = archive.infolist()
        roots = {entry.filename.split("/", 1)[0] for entry in entries}
        if len(roots) != 1:
            raise ValueError("Expected a single archive root")
        root = roots.pop().encode("ascii")
        target = target_root.encode("ascii")
        if len(root) != len(target):
            raise ValueError("Root lengths must match to preserve all ZIP offsets")
        for entry in entries:
            stream.seek(entry.header_offset)
            header = stream.read(30)
            if header[:4] != b"PK\x03\x04":
                raise ValueError("Invalid local ZIP header")
            name_size = struct.unpack_from("<H", header, 26)[0]
            name = stream.read(name_size)
            if name != entry.filename.encode("ascii"):
                raise ValueError("Local and central names disagree")
            replacements.append((entry.header_offset + 30, root, target))
        stream.seek(archive.start_dir)
        for entry in entries:
            offset = stream.tell()
            header = stream.read(46)
            if header[:4] != b"PK\x01\x02":
                raise ValueError("Invalid central ZIP header")
            name_size, extra_size, comment_size = struct.unpack_from("<HHH", header, 28)
            if stream.read(name_size) != entry.filename.encode("ascii"):
                raise ValueError("Unexpected central ZIP name")
            replacements.append((offset + 46, root, target))
            stream.seek(extra_size + comment_size, 1)

    original = hashlib.sha256()
    transformed = hashlib.sha256()
    with source.open("rb") as stream:
        for offset, old, new in sorted(replacements):
            remaining = offset - stream.tell()
            if remaining < 0:
                raise ValueError("Overlapping ZIP header edits")
            while remaining:
                chunk = stream.read(min(8 * 1024 * 1024, remaining))
                if not chunk:
                    raise ValueError("Unexpected EOF")
                original.update(chunk)
                transformed.update(chunk)
                remaining -= len(chunk)
            found = stream.read(len(old))
            if found != old:
                raise ValueError("Archive root does not match")
            original.update(found)
            transformed.update(new)
        while chunk := stream.read(8 * 1024 * 1024):
            original.update(chunk)
            transformed.update(chunk)
    result = {
        "source_bytes": source.stat().st_size,
        "source_sha256": original.hexdigest(),
        "source_zip_root": root.decode(),
        "target_zip_root": target_root,
        "transformed_sha256": transformed.hexdigest(),
        "modified_header_names": len(replacements),
        "archive_members": len(entries),
        "payload_bytes_modified": 0,
        "expected_source_sha256": expected_source,
        "expected_target_sha256": expected_target,
        "passed": original.hexdigest() == expected_source
        and transformed.hexdigest() == expected_target,
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--target-root", required=True)
    parser.add_argument("--expected-source", required=True)
    parser.add_argument("--expected-target", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = prove(args.source, args.target_root, args.expected_source, args.expected_target)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
