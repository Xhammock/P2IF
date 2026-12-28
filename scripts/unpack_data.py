"""Restore the model-ready CSVs without changing existing local data."""

import gzip
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "data" / "dst200" / "bundles"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    for item in json.loads((BUNDLE / "manifest.json").read_text(encoding="utf-8")):
        path = ROOT / item["path"]
        if path.exists():
            if sha256(path) != item["sha256"]:
                raise SystemExit(f"Refusing to overwrite a different file: {item['path']}")
            print(f"Verified {item['path']}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temp:
            archive = Path(temp) / "data.gz"
            restored = Path(temp) / path.name
            with archive.open("wb") as stream:
                for name in item["parts"]:
                    with (BUNDLE / name).open("rb") as part:
                        shutil.copyfileobj(part, stream)
            with gzip.open(archive, "rb") as src, restored.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            if sha256(restored) != item["sha256"]:
                raise SystemExit(f"Checksum mismatch: {item['path']}")
            restored.replace(path)
        print(f"Restored {item['path']}")


if __name__ == "__main__":
    main()
