# Data & Asset Licenses

## 1. Synthetic Datasets (100% Generated In-Code)
**All experimental data, parquet ledgers, traces, fixtures, and figures** produced by `conformal-loop` are generated deterministically from **100% synthetic mathematical simulators** implemented in `src/conformal_loop/envs.py` using `numpy.random.default_rng` with explicit integer seeds.

- **Zero real-world personal data (PII), clinical records, financial histories, customer datasets, or scraped third-party corpora** are included in this repository.
- **Zero copyrighted or non-commercial external datasets** (no Kaggle-restricted files, no `CC BY-NC` datasets, no `Open-Meteo` free tier, no `WorldClim`, no WMO-restricted meteorological rows) are bundled or downloaded at runtime.
- **Generated synthetic outputs** (tables, Parquet outputs, example CSVs, and rendered figures produced by this repository's scripts) are released under **CC0-1.0** / **Apache-2.0** compatible terms — free to reuse, modify, and cite for research or commercial work with zero attribution trap (courtesy citation via `CITATION.cff` is appreciated).

## 2. Software Code & Literature Credits
- **Repository source code:** Licensed under the **Apache License 2.0** (`LICENSE`).
- **Clean-room literature implementations:** All baseline algorithms (`ACI`, `DtACI`, `ConformalPID`, `POGO`, `MFPCP`) are clean-room Python implementations written from publicly described academic equations — see [`NOTICE`](NOTICE) for full citations and arXiv identifiers. No third-party source code or proprietary model weights are copied into this package.
- **Core Python runtime dependencies:** Pure OSI/permissive open-source stack (`numpy`, `scipy`, `pyarrow`, `duckdb`, `matplotlib`) plus dev tools (`pytest`, `ruff`). Zero GPL/AGPL runtime dependencies and zero non-commercial open-weight AI models are bundled.
- **Interactive playground (`docs/index.html`):** Self-contained HTML/CSS/JS/Canvas with zero external CDNs, zero third-party web fonts, and zero cookies or trackers.
