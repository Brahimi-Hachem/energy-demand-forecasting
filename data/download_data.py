"""Download one year of Belgian total grid load (15-minute, MW) from Elia Open Data.

Source: Elia Transmission Belgium, Elia Open Data portal, dataset ods001
"Measured and forecasted total load on the Belgian grid (Historical data)".
Licence: Elia Open Data Licence, which states that the data are governed by
Creative Commons Attribution 4.0 International (CC BY 4.0), Belgian law
(https://opendata.elia.be/pages/licence/). No account or API key is needed.
Attribution: "Elia Transmission Belgium SA, Elia Open Data (ods001), CC BY 4.0".

Usage (from the repo root):
    .\\.venv\\Scripts\\python data\\download_data.py

Output: data/raw/elia_total_load_2024.csv with columns period_utc, demand_mw
(15-minute values, UTC; the raw file is git-ignored; only this script is committed).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

EXPORT_URL = "https://opendata.elia.be/api/explore/v2.1/catalog/datasets/ods001/exports/csv"
USER_AGENT = "energy-demand-forecasting/0.1 (data download script)"
EXPECTED_QUARTER_HOURS_2024 = 366 * 96


def download_csv(start: str, end: str, retries: int = 4) -> str:
    params = {
        "where": f'datetime >= "{start}" and datetime < "{end}"',
        "select": "datetime,resolutioncode,totalload",
        "delimiter": ",",
    }
    url = f"{EXPORT_URL}?{urllib.parse.urlencode(params)}"
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                return resp.read().decode("utf-8-sig")
        except (urllib.error.HTTPError, urllib.error.URLError) as err:
            last_err = err
            if attempt < retries:
                time.sleep(2**attempt)
    raise RuntimeError(f"Elia export failed after {retries} attempts: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--start", default="2024-01-01T00:00:00Z")
    parser.add_argument("--end", default="2025-01-01T00:00:00Z")
    parser.add_argument("--out", type=Path, default=Path("data/raw/elia_total_load_2024.csv"))
    args = parser.parse_args()

    text = download_csv(args.start, args.end)
    reader = csv.DictReader(io.StringIO(text))
    rows = []
    for rec in reader:
        if not rec.get("totalload"):
            continue
        rows.append((rec["datetime"], rec["resolutioncode"], float(rec["totalload"])))
    if not rows:
        raise SystemExit("no rows returned")
    rows.sort(key=lambda r: r[0])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["period_utc", "demand_mw"])
        writer.writerows((r[0], r[2]) for r in rows)

    meta = {
        "source": "Elia Open Data, dataset ods001, total load (measured and upscaled)",
        "licence": "Elia Open Data Licence (CC BY 4.0), https://opendata.elia.be/pages/licence/",
        "attribution": "Elia Transmission Belgium SA, Elia Open Data (ods001), CC BY 4.0",
        "requested_start_utc": args.start,
        "requested_end_utc": args.end,
        "rows_written": len(rows),
        "resolution_codes": sorted({r[1] for r in rows}),
        "expected_quarter_hours_2024": EXPECTED_QUARTER_HOURS_2024,
        "downloaded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
