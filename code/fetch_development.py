"""Fetch the pinned development mirror and verify the already tested input hashes."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

REVISION = "c2a3843e536969a6865fe16e4bd943899579f2e7"
BASE = f"https://raw.githubusercontent.com/hxtruong6/pre-order-for-mlc/{REVISION}/data/"
EXPECTED = {
    "emotions.arff": "6f2f790047073d1293ac0872c0d55f2dc98b6177802fc96c6b66b309dfee1e4b",
    "Yeast.arff": "29d571befe0326b584fb41c3c7717100371757fe9dcf36fa2d980c30145548cc",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    for name, expected in EXPECTED.items():
        with urlopen(BASE + name, timeout=30) as response:
            payload = response.read()
        actual = hashlib.sha256(payload).hexdigest()
        if actual != expected:
            raise ValueError(f"Unexpected bytes for {name}. SHA-256: {actual}")
        (args.destination / name).write_bytes(payload)
        print(name, actual, len(payload))


if __name__ == "__main__":
    main()
