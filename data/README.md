# Data and provenance

This repository commits only compact, redistributable inputs:

- `toy_rules.csv`, used by the zero-download CLI/API smoke test;
- `synthetic/planted_patterns/`, the structural synthetic log and ground truth;
- `synthetic/temporal_patterns/`, the mixed structural-temporal synthetic log
  and ground truth;
- `order_management_manual_adjustment.example.json`, retained for the earlier
  paper-data preparation helper.

Third-party event logs and large prepared CSVs are excluded from Git. Download
and prepare them locally with:

```bash
python scripts/download_benchmark_data.py --dataset bpi_2017
python scripts/download_benchmark_data.py --dataset road_fines
python scripts/download_benchmark_data.py --dataset sepsis

python scripts/prepare_benchmark_data.py --dataset bpi_2017
python scripts/prepare_benchmark_data.py --dataset road_fines
python scripts/prepare_benchmark_data.py --dataset sepsis
```

The downloader records concrete 4TU.ResearchData endpoints in
`scripts/download_benchmark_data.py`. It retrieves:

| Dataset | Expected source file | Paper partition |
| --- | --- | --- |
| BPI Challenge 2017 | `BPI Challenge 2017.xes.gz` | six frequent exact variants |
| Road Traffic Fine Management | `Road_Traffic_Fine_Management_Process.xes.gz` | resolution outcome |
| Sepsis Cases | `Sepsis Cases - Event Log.xes.gz` | three trace-profile clusters |

The final benchmark also uses two generated datasets:

```bash
python scripts/generate_synthetic_log.py
python scripts/generate_temporal_synthetic_log.py
```

Generated and downloaded data follow this local layout:

```text
data/
  raw/          downloaded source logs (ignored)
  interim/      prepared event CSVs (ignored)
  processed/    caches and regenerated analyses (ignored)
  synthetic/    committed generators' reference outputs
```

Do not assume the repository's MIT license applies to third-party logs. Consult
the terms and citation requirements at each source before redistribution.
