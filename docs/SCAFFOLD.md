# Scaffold: what is real, what is a stub

The bootstrap tree exists so all four owners can work in parallel from hour 0.
Nothing here is a scientific result. Every placeholder says so in its docstring.

## Status by module

| Module | Owner | Bootstrap status |
|---|---|---|
| `starforge/contracts.py` | A | **Real and frozen.** `Candidate` includes `fap_lo`/`fap_hi` for the dashboard interval. |
| `starforge/pipeline.py` | A | **Real orchestration.** Calls the stubs correctly, including the protected second pass. |
| `starforge/rank/score.py` | A | **Real** empirical FAP, Clopper–Pearson interval, harmonic flag, tiers, ranking. |
| `starforge/data/loader.py` | B | Stub: every id resolves to `fixtures/synthetic_lc.npz`. Replace with lightkurve + cache. |
| `starforge/data/clean.py` | B | Stub: trend = 1. Replace with wotan + positive-only clipping + protection. |
| `starforge/detect/search.py` | C | Stub: two fixed candidates and a display periodogram. Replace with TLS/BLS. |
| `starforge/pair/power.py` | C | **Real** timing-precision formulas. |
| `starforge/pair/noise.py`, `joint.py` | C | Stubs: identity covariance, trapezoid template, flat ΔP profile. |
| `starforge/vet/flags.py` | D | Stub: every flag present, all `note="stub"`. Replace with real tests. |
| `starforge/validate/*` | D | Stubs except `invert_flux`, `is_recovered`, `clopper_pearson`, `make_pair_specs` and the smooth injection helper. |
| `starforge/decide/verdict.py` | A | **Real** fixed decision rule (Λ, 99th-percentile threshold, p-value, power, abstain below 100 nulls or power 0.8). Tests: `tests/integration/test_verdict.py`. |
| `dashboard/*` | B | **Working shell**: leaderboard, quick check (raw/trend/cleaned/folded), flags, accuracy, case study. |
| `fixtures/*` | A | Seeded synthetic light curves + stub results. Regenerate with `python fixtures/make_fixtures.py`. |
| `.github/*` | A | Path guard + tests. Logins are placeholders. |

## What A must do before sharing the repo

1. Replace `REPLACE_A`, `REPLACE_B`, `REPLACE_C`, `REPLACE_D` in
   `.github/owners.json` **and** `CODEOWNERS` with real GitHub logins.
2. `git init`, commit the bootstrap, create the public GitHub repository, push `main`.
3. Protect `main`: require a PR, one approval, `path-guard` and `tests` checks,
   squash merging only, no force pushes, administrators may bypass (so A can merge A's
   own PRs).
4. Require approval for first-time fork PRs, invite B/C/D, tell them the URL.
5. Confirm each teammate can fork and open a first small PR (gate G0).

The scaffold does not create a git repository; that is A's deliberate step.

## Dashboard status

The shell runs against `fixtures/stub_results/` with a visible STUB warning. It has:

- a tier-filterable leaderboard with confidence and its interval;
- the one-screen quick check as a level strip: input raw with dropped points marked,
  screened raw + trend, cleaned, folded and binned transit;
- a periodogram and the complete flag table (including "not evaluated");
- accuracy metrics with intervals, and optional injection-recovery scatter;
- the Layer 2 case-study page with an abstain box and the "what photometry cannot
  tell you" panel.

Acceptance details: `docs/DASHBOARD.md`.

## Contract note

The only deviation from the original plan is the addition of `fap_lo` and `fap_hi` to
`Candidate`. Reason: the dashboard requirement says "confidence with its interval", and
`Candidate` previously stored only a point estimate. `score_and_rank` fills them with a
95% Clopper–Pearson interval on the empirical tail probability. All other fields and
signatures match `EXPECTED_PARAMS`.

## Known limitations of the scaffold

- The loader stub ignores `cache_dir`, `author` and real mission products.
- The detector stub hard-codes periods and does not mask found candidates.
- The cleaning stub cannot demonstrate depth preservation.
- The validation stubs do not write accuracy/null parquet files; the dashboard uses
  committed fixture values until D's real run exists.
- The pair stubs do not fit noise or produce a real Λ; the case study abstains.
- CI installs the full scientific stack and may take several minutes; Python 3.11 is
  the supported version.

These are intentional. They are the work the role prompts assign.
