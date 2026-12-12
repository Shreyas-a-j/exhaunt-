# Measured runtime

Fill this only with numbers printed by a command in this repository. Do not estimate.
Record the machine, the detector path, the number of stars, and whether the run was
offline or used the network.

| Date | Machine | Mission | Detector | Stars | Points/star | Seconds/star (median) | Total wall clock | Command / notes |
|---|---|---|---|---|---|---|---|---|
|  |  | kepler | `tls` | 5 | 3500 (fixture) | 0.0 (stub) | 0.03 s | scaffold smoke run, **not scientific** |
| 2026-12-12 | Shreyas laptop (Linux, Python 3.14.4) | kepler | `tls` (stub detector) | 5 | 3500 (fixture) | 0.007 s | 0.18 s | `python3.14 -m venv /tmp/sf-venv && /usr/bin/time -f "wall %e s" /tmp/sf-venv/bin/python run_pipeline.py --stars configs/smoke.txt --mission kepler --offline` — stub detector, **not scientific** |

## How to measure

```bash
/usr/bin/time -f "wall %e s" \
  python run_pipeline.py --stars configs/smoke.txt --mission kepler --offline
```

Per-star seconds are printed by `run_pipeline.py` and stored in
`results/run_manifest.json`. For the validation harness, time three stars first and
tell A before launching the full run; choose sizes to finish in about 90 minutes.

## What to report to A

- seconds per star (median and worst);
- detector actually used (`tls_gp`, `tls`, `bls`) and the TLS commit SHA if patched;
- download time separately from compute time;
- memory if a run was killed;
- anything that failed and was skipped.
