"""Download the Last.fm Asia graph and artist features used by the recommenders.

    python scripts/download_data.py --out data/lastfm_asia

Source: https://snap.stanford.edu/data/lastfm_asia.html
(Rozemberczki & Sarkar, "Characteristic Functions on Graphs", CIKM 2020.)
"""
from __future__ import annotations

import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://snap.stanford.edu/data/lastfm_asia.zip"
MEMBERS = {"lastfm_asia_features.json", "lastfm_asia_edges.csv", "lastfm_asia_target.csv",
           "README.txt"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/lastfm_asia")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"downloading {URL}")
    with urllib.request.urlopen(URL) as response:
        payload = response.read()

    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for member in archive.namelist():
            name = Path(member).name
            if name in MEMBERS:
                (out / name).write_bytes(archive.read(member))
                print(f"wrote {out / name}")


if __name__ == "__main__":
    main()
