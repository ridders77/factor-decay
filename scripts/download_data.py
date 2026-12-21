"""Download the pinned Chen-Zimmermann release into data/ (about 40 MB, no login needed)."""
from pathlib import Path

import requests

BASE = "https://huggingface.co/datasets/OpenSourceAP/CrossSection/resolve/Data-Release-2026.10/"
FILES = {
    "SignalDoc.csv": "SignalDoc.csv",
    "PredictorPortsFull.parquet": "Portfolios/Full Sets OP/PredictorPortsFull.parquet",
    "PredictorAltPorts_LiqScreen_ME_gt_NYSE20pct.parquet":
        "Portfolios/Full Sets Alt/PredictorAltPorts_LiqScreen_ME_gt_NYSE20pct.parquet",
    "PredictorAltPorts_LiqScreen_VWforce.parquet":
        "Portfolios/Full Sets Alt/PredictorAltPorts_LiqScreen_VWforce.parquet",
}
DATA = Path(__file__).resolve().parents[1] / "data"

if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for name, remote in FILES.items():
        out = DATA / name
        if out.exists():
            print("have", name)
            continue
        r = requests.get(BASE + remote.replace(" ", "%20"), timeout=300)
        r.raise_for_status()
        out.write_bytes(r.content)
        print("downloaded", name, len(r.content))
