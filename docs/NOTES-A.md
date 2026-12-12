# A's cross-owner notes

Teammates write requests here only through A; A forwards/answers. Keep entries short:
what is needed, which contract field or file, why, and the hour it blocks.

## Open requests

| Hour | From | File / interface | Request | Status |
|---|---|---|---|---|
|  | A -> D | `starforge.validate.run_validation`, `build_null_table`, `evaluate_accuracy` | Real harness that writes `results/null_table.parquet` + `results/accuracy.json`; until then `empirical_fap` stays NaN and the confidence column is blank by design | blocked on D |
|  | A -> C | `starforge.pair.joint.pair_lambda`, `profile_dP`, `validate.pair_controls.run_pair_controls` | Real Λ profile and injected controls so `run_case_study.py` can call `decide` with data; the CLI abstains meanwhile | blocked on C |  |

## Decisions made by A

| Hour | Decision | Reason | Everyone must |
|---|---|---|---|
| 0 | `Candidate.fap_lo` / `fap_hi` added | dashboard needs a confidence interval | rebase; read `contracts.py` |
|  |  |  |  |

## Contract-change log

Only A edits `starforge/contracts.py`. Record the PR, the time, and the rebase notice.

| Time | PR | Change | Rebase notice sent |
|---|---|---|---|
|  |  |  |  |

## BLS calibration correction (2026-12-13)

The five known periods were already found by v1 BLS; 0/5 meant accepted recovery
under the old false-alarm threshold, not failed period search. Whole-spectrum
SDE normalisation saturates as a transit strengthens. C now exposes a named
BLS residual-scaled depth SNR and preserves diagnostic SDE separately. A ranking,
FAP intervals, post-calibration and CLI null loading use that detector statistic.
Old BLS nulls are rejected, including tables that claim the new implementation
but omit its named statistic. TLS/GP continues to calibrate its own SDE.

D adds explicit statistic columns and pre-gate period recovery; B labels those
quantities. Contracts and leading signatures are unchanged. The original 1% FAP
rule and 2000-trial/72-injection protocol remain fixed. The initial unscaled-SNR
pilot was stopped and archived; it is not a delivered calibration. New measured
results must replace the explicitly historical v1 comparison after validation.
