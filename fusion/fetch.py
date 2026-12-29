import hashlib
import json
import urllib.request
from pathlib import Path


def fetch(manifest="fusion/sources.json", subjects=None):
    root = Path("cache")
    root.mkdir(exist_ok=True)
    for name, digest in json.loads(Path(manifest).read_text()).items():
        if subjects and name.startswith("sub-") and name.split("/")[0] not in subjects:
            continue
        p = root / Path(name).name
        if not p.exists():
            tmp = p.with_suffix(".partial")
            urllib.request.urlretrieve(
                "https://s3.amazonaws.com/openneuro.org/ds000114/" + name, tmp
            )
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != digest:
                raise ValueError("Unexpected public dataset version: " + name)
            tmp.replace(p)
        if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError("Checksum mismatch: " + name)


if __name__ == "__main__":
    fetch()
