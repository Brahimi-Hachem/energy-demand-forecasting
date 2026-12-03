# Data

Raw data is git-ignored and is not committed. Only `download_data.py` is in the repo.

## Source
- Source: Elia Transmission Belgium, Elia Open Data portal, dataset `ods001`,
  "Measured and forecasted total load on the Belgian grid (Historical data)".
  Columns used: `datetime` (UTC) and `totalload` (MW, 15-minute values).
- Licence: Elia Open Data Licence = Creative Commons Attribution 4.0 International (CC BY 4.0), Belgian law.
  Checked on https://opendata.elia.be/pages/licence/ (2026-12-03).
- Attribution: "Elia Transmission Belgium SA, Elia Open Data (ods001), CC BY 4.0".
- No account or API key needed.
- Sources tried and dropped: Open Power System Data (no licence stated on the package page); U.S. EIA API
  (HTTP 503 on every request on 2026-12-03). Details in `05-portfolio/dataset-licences.md`.

## Download
```powershell
.\.venv\Scripts\python data\download_data.py
```
Output: `data/raw/elia_total_load_2024.csv` (`period_utc`, `demand_mw`, 15-minute, 2024 UTC) and
`data/raw/elia_total_load_2024.meta.json` (download time, row count, licence and attribution).
The loader averages the four quarter-hours of each hour and keeps only complete hours.
