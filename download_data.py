"""Download FinQA (Chen et al., EMNLP 2021) from the authors' GitHub repository."""
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/{}.json"
out = Path(__file__).resolve().parent / "data"
out.mkdir(exist_ok=True)
for split in ("train", "dev", "test"):
    dest = out / f"{split}.json"
    if not dest.exists():
        print("downloading", split)
        urllib.request.urlretrieve(URL.format(split), dest)
print("done:", sorted(p.name for p in out.glob("*.json")))
