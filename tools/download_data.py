"""Fetch the original research workbook via the RepOD Dataverse API."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

BASE = "https://repod.icm.edu.pl"
DOI = "doi:10.18150/AEQF8C"
NAME = "results_2024_05_11.xlsx"

if __name__ == "__main__":
    target = Path("data/raw") / NAME
    if target.exists():
        raise SystemExit(f"Already exists: {target}; inspect it before replacing")
    url = BASE + "/api/datasets/:persistentId/versions/1.0?persistentId=" + DOI
    with urlopen(url, timeout=60) as response:
        metadata = json.load(response)
    if metadata.get("status") != "OK":
        raise SystemExit("RepOD metadata request failed")
    matches = [f["dataFile"] for f in metadata["data"]["files"] if f["dataFile"]["filename"] == NAME]
    if len(matches) != 1:
        raise SystemExit("Expected original workbook not found; inspect dataset version 1.0 manually")
    record = matches[0]
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".part")
    checksum = record.get("checksum", {})
    method = checksum.get("type", "").lower().replace("-", "")
    if method not in ("md5", "sha1", "sha256", "sha512"):
        raise SystemExit("No supported repository checksum; inspect metadata")
    h = hashlib.new(method)
    with urlopen(f'{BASE}/api/access/datafile/{record["id"]}?format=original', timeout=120) as response, temp.open("wb") as f:
        while chunk := response.read(1024 * 1024):
            h.update(chunk)
            f.write(chunk)
    if h.hexdigest().lower() != checksum["value"].lower():
        temp.unlink()
        raise SystemExit("Download checksum mismatch")
    temp.replace(target)
    (target.parent / "repod-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Verified download: {target}. Inspect column values and currency before normalization.")
