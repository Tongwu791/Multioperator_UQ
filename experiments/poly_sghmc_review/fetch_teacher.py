"""Download a pinned teacher checkpoint. Does not deserialize it."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

url = ("https://raw.githubusercontent.com/Tongwu791/Multioperator-sgHMC/"
       "ed0ced46155ca2ad27084b1eafc35f1e1395c122/assets/teacher_poly_params.pkl")
digest = "25a40a1bcc78a17f626d70d971e7f2d49ae19665ab0154b4fa0728f41039d98c"
path = Path(__file__).resolve().parents[2] / "assets" / url.split("/")[-1]
if path.exists():
    data = path.read_bytes()
else:
    with urlopen(url, timeout=45) as response:
        data = response.read()
if sha256(data).hexdigest() != digest:
    raise SystemExit("Checkpoint hash mismatch. No changes made.")
if not path.exists():
    path.parent.mkdir(exist_ok=True)
    with path.open("xb") as f:
        f.write(data)
print("Verified", path.name)
