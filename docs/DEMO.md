# Five-minute demo

Use the tested commit/tag recorded in `docs/RUNTIME.md`. Start the dashboard before
presenting. A real offline run requires a populated cache; `--offline` does not
provide a fixture-backed loader.

```bash
source .venv/bin/activate
streamlit run dashboard/app.py
```

1. **Problem and method:** show `load → clean/protect → search → vet → empirical FAP
   → rank`. Explain that no ML or LLM makes a scientific decision.
2. **Quick check:** open a stored candidate and walk through input raw, distinct
   quality/NaN and flare markers, screened raw plus fitted trend, cleaned flux,
   and the folded/binned transit. Read the removal counts and a vetting flag.
3. **Calibration:** show confidence with its interval. State that it is one minus
   an empirical false-alarm probability, not a planet probability. The null sample
   must use the detector that actually ran.
4. **Accuracy:** read `k/n` and the interval from the generated file. Name the
   planet/EB/quiet sample sizes and detector shown on screen. State the limits of
   the small sample and the fact that quiet catalogue stars may hide planets.
5. **Compare detectors:** read the paired recovery counts, held-out false alarms and runtime. State the fixed injection grid and reuse of two quiet-star backgrounds. Read the measured conclusion even if BLS wins or the methods tie.
6. **Paired case:** show the real profile, the exact common-period reference,
   calibration/test controls, timing requirement and verdict. Read the reason for
   an abstention. Do not turn a likelihood ratio or a pair of dips into a claim
   about planets, co-orbital dynamics, masses or stability.

## Reproduce before the audience

```bash
python -m starforge.validate.run_validation --offline \
  --n-planets 5 --n-eb 2 --n-quiet 2 --n-null 2000 --null-mode gp_parametric --max-points 5000 --detector tls_gp --seed 0 --out results
python run_pipeline.py --stars configs/validation_smoke.txt --mission kepler \
  --detector tls_gp --max-points 5000 --offline --null results/null_table.parquet --out results
python run_case_study.py --star "EPIC 212700926" --mission k2 --author EVEREST \
  --detector tls_gp --max-points 5000 --offline --control-stars configs/case_quiet.txt \
  --n-null 200 --n-alt 100 --n-jobs 4 --resume --out results
```

The first online download commands are in the README. Do not start an unbounded
calibration during the talk: use the stored completed controls or a matching
checkpoint. `--controls results/pair_controls.parquet` validates saved provenance.

## Backup

- Cache unavailable: show clearly labelled committed display fixtures, without
  presenting their numbers as measured accuracy.
- TLS slow/unavailable: use the saved explicit BLS run in `results/bls/` with its matching BLS null table, or change the detector and output directory together. Never reuse GP calibration for BLS.
- Real results partially missing: show the app's information message; do not mix
  fixture metrics with real candidates.
- Case calibration insufficient: show the recorded abstention and its reason.
- Port busy: `streamlit run dashboard/app.py --server.port 8502`.

Measured outputs, commands and limitations belong in `docs/RUNTIME.md` and the
ignored run logs. Do not improvise a favourable result.
