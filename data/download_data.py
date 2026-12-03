"""Download one year of hourly electricity demand from the U.S. EIA API.

Source: U.S. Energy Information Administration, Open Data API v2,
electricity/rto/region-data (hourly demand, respondent CAL = California ISO).
Licence: U.S. government data, public domain (https://www.eia.gov/about/copyrights_reuse.php).

Usage (from the repo root):
    python data/download_data.py                 # uses EIA_API_KEY, or DEMO_KEY
    set EIA_API_KEY=... && python data/download_data.py   # your own free key

Output: data/raw/eia_hourly_demand_CAL_2024.csv with columns period_utc, demand_mwh
(the raw file is git-ignored; only this script is committed).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

API_URL = "https://api.eia.gov/v2/electricity/rto/region-data/data/"
PAGE_LENGTH = 5000
USER_AGENT = "energy-demand-forecasting/0.1 (data download script)"
EXPECTED_HOURS_2024 = 366 * 24


def fetch_page(params: dict, retries: int = 5) -> dict:
    url = f"{API_URL}?{urllib.parse.urlencode(params, doseq=True)}"
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            if err.code not in (429, 500, 502, 503, 504) or attempt == retries:
                raise
            wait = 2**attempt
            print(f"HTTP {err.code}, retry {attempt}/{retries} in {wait} s", file=sys.stderr)
            time.sleep(wait)
        except urllib.error.URLError:
            if attempt == retries:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("unreachable")


def download(api_key: str, respondent: str, start: str, end: str) -> list[tuple[str, float]]:
    rows: dict[str, float] = {}
    offset = 0
    while True:
        params = {
            "api_key": api_key,
            "frequency": "hourly",
            "data[0]": "value",
            "facets[respondent][]": respondent,
            "facets[type][]": "D",
            "start": start,
            "end": end,
            "sort[0][column]": "period",
            "sort[0][direction]": "asc",
            "offset": offset,
            "length": PAGE_LENGTH,
        }
        payload = fetch_page(params)
        block = payload.get("response", {})
        data = block.get("data", [])
        for rec in data:
            value = rec.get("value")
            if value is None:
                continue  # missing hours are handled in data.py
            rows.setdefault(rec["period"], float(value))
        total = int(block.get("total", 0))
        offset += len(data)
        if not data or offset >= total:
            break
        time.sleep(0.5)
    return sorted(rows.items())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--respondent", default="CAL")
    parser.add_argument("--start", default="2024-01-01T00")
    parser.add_argument("--end", default="2024-12-31T23")
    parser.add_argument("--out", type=Path, default=Path("data/raw/eia_hourly_demand_CAL_2024.csv"))
    args = parser.parse_args()

    api_key = os.environ.get("EIA_API_KEY", "DEMO_KEY")
    rows = download(api_key, args.respondent, args.start, args.end)
    if not rows:
        raise SystemExit("no rows returned")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["period_utc", "demand_mwh"])
        writer.writerows(rows)

    meta = {
        "source": "EIA Open Data API v2, electricity/rto/region-data, hourly demand",
        "respondent": args.respondent,
        "requested_start": args.start,
        "requested_end": args.end,
        "rows_written": len(rows),
        "expected_hours_if_full_year": (
            EXPECTED_HOURS_2024 if args.start.startswith("2024") else None
        ),
        "api_key_used": "EIA_API_KEY" if "EIA_API_KEY" in os.environ else "DEMO_KEY",
        "downloaded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
