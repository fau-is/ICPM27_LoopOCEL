"""Download the public source only if its pinned bytes verify."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

from convert import SOURCE_SHA256, SOURCE_URL


def fetch(destination):
    if destination.exists():
        content = destination.read_bytes()
    else:
        with urlopen(SOURCE_URL, timeout=120) as response:
            content = response.read()
    digest = hashlib.sha256(content).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError(f"Pinned source mismatch: {digest}; destination unchanged")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        temporary = destination.with_suffix(destination.suffix + ".partial")
        temporary.write_bytes(content)
        temporary.replace(destination)
    print(f"Verified {len(content)} bytes; sha256={digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    fetch(parser.parse_args().destination)
