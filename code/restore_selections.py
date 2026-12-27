"""Restore losslessly compressed selection ledgers; verify exact original SHA-256."""
from pathlib import Path
import gzip, hashlib, json
root = Path(__file__).resolve().parents[1]
for row in json.loads((root / "results/SELECTIONS_COMPRESSED.json").read_text()):
    dest = root / row["path"]
    data = gzip.decompress((root / row["archive"]).read_bytes())
    assert len(data) == row["size"] and hashlib.sha256(data).hexdigest() == row["sha256"], row["path"]
    if dest.exists() and dest.read_bytes() != data:
        raise RuntimeError(f"Existing result differs: {dest}; restore in a fresh checkout.")
    dest.write_bytes(data)
    print("restored", row["path"], row["sha256"])
