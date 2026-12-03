# Data

Raw data is git-ignored and is not committed. Only `download_data.py` is in the repo.

## Source
- Source: U.S. Energy Information Administration (EIA), Open Data API v2,
  `electricity/rto/region-data`, hourly demand (type `D`), respondent `CAL` (California ISO).
- Licence: U.S. federal government data, public domain. Checked on
  https://www.eia.gov/about/copyrights_reuse.php (2026-12-03).
  EIA asks users to follow its API Terms of Service; the free API key is requested, not optional for heavy use.
- Why EIA and not Open Power System Data: the OPSD time-series package page states attribution only, and
  its datapackage metadata has no licence field. The CC BY 4.0 notice on the OPSD site covers the website
  text, not verified for the data. Per the portfolio plan fallback, EIA is used.

## Download
```powershell
# optional: your own free key from https://www.eia.gov/opendata/ (otherwise EIA's public DEMO_KEY is used)
$env:EIA_API_KEY = "your-key"
.\.venv\Scripts\python data\download_data.py
```
Output: `data/raw/eia_hourly_demand_CAL_2024.csv` (`period_utc`, `demand_mwh`) and a `.meta.json`
with the download time, row count and key type (never the key itself).

- Period: 2024-01-01T00 to 2024-12-31T23 UTC, 8,784 hours expected (leap year).
- Downloaded: not yet. The first attempts (2026-12-03) hit HTTP 503, then HTTP 429 on the shared DEMO_KEY. A personal EIA key avoids the shared limit. The download date is written to the `.meta.json` file.
