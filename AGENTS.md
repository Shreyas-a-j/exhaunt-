# Rules for any AI coding agent in this repository

You work for **one** human owner, named in your role prompt (`prompts/<letter>-*.md`).
Read this file, `starforge/contracts.py`, and your role prompt before writing code.

## 1. Edit only your owner paths

The ownership table is `.github/owners.json`; CI enforces it on every pull request.

| Owner | Paths |
|---|---|
| **A** integrator | `starforge/contracts.py`, `starforge/pipeline.py`, `starforge/rank/`, `starforge/decide/`, `run_pipeline.py`, `run_case_study.py`, `configs/`, `fixtures/`, `tests/integration/`, `tests/rank/`, root config, `.github/`, `docs/`, `prompts/` |
| **B** data + dashboard | `starforge/data/`, `dashboard/`, `tests/data/` |
| **C** detection + pair | `starforge/detect/`, `starforge/pair/`, `tests/detect/`, `tests/pair/` |
| **D** vetting + validation | `starforge/vet/`, `starforge/validate/`, `tests/vet/`, `tests/validate/` |

Need a change outside your paths? Write it in `NOTES.md` inside your own folder, tell your
human, and continue against the frozen contract. Never "fix" someone else's file.

## 2. The contracts are frozen

`starforge/contracts.py` defines the dataclasses, `EXPECTED_PARAMS`, `slugify` and
`to_jsonable`. Implement the signatures **exactly**, with the same parameter names and
order. A signature test (`tests/integration/test_signatures.py`) fails CI otherwise.
Only A changes contracts, in a one-file PR, and everyone rebases at once.

## 3. Dependencies

Do not add dependencies. Use only `requirements.txt`. If a pinned package cannot install,
report the failure to A; C decides the TLS fallback at hour 1.

## 4. No black boxes in scientific decisions

No ML, no LLM calls, no unmeasured numbers. Plain numpy/scipy/celerite2/astropy/wotan/
transitleastsquares/batman. If a script did not print a number, it does not go in code,
docs, slides or the dashboard.

## 5. Repo hygiene

- Do not rename, move or reformat files you do not own.
- No repo-wide formatters or refactors.
- Small commits, small PRs (aim for one per hour, 40–200 lines).
- Before a PR: `git fetch upstream`, `git rebase upstream/main`, run your tests,
  `git diff --stat upstream/main`, and confirm every path is yours.
- Never force-push except your own feature branch after a rebase. Never push to `upstream`.

## 6. Tests

Every function gets a test in your own `tests/` folder. Tests run **offline** on
`fixtures/synthetic_lc.npz` (or another committed fixture). Anything that needs the
network is marked `@pytest.mark.network` and skipped in CI.

## 7. Dashboard acceptance

The finished dashboard must show, for any candidate, in one quick-check view:

1. input raw flux with the dropped points still visible but marked: quality/NaN drops
   and clipped positive outliers (flares) each get a distinct marker;
2. screened raw flux (survivors) with the fitted trend overlaid;
3. cleaned (flattened) flux;
4. the phase-folded transit, binned, with the in-transit window shaded.

Each level is captioned with what changed at that level (n dropped, n clipped, trend
removed). To make this possible, `results/stars/<slug>.npz` also carries `time_in`,
`flux_in`, an int `stage` (0 used, 1 quality/NaN dropped, 2 clipped outlier) and the
counts `n_quality`, `n_nan`, `n_clipped`; with an older npz the dashboard degrades to
the three-panel raw+trend / cleaned / folded view instead of crashing.

Rendering reads only saved `results/` artifacts and falls back to `fixtures/stub_results/`.
Folding and binning for display are allowed. Explicit user-triggered Run buttons may
launch the project CLI with matching calibration into isolated output folders; they
must preserve the previous successful run on failure. Rendering itself never
re-cleans, detects, re-ranks, or recomputes scientific decisions.
Missing files produce an information message, never a stack trace.

## 8. Honesty

Confidence is `1 − empirical false-alarm probability`, not the probability that a planet
exists. "Abstain" is a valid result. Report measured values only, with the command that
produced them. Do not commit manuscripts, private email, credentials or unpublished data.

## 9. Workflow

- One AI tool per clone. For a second tool, use `git worktree add ../wt-2 -b <letter>/<topic>-2`.
- Merge order when several PRs are open: A, B, C, D. If `main` is red, nobody merges until
  A says it is green.
- The bootstrap commit is the only direct push to `main`; everything after goes through a PR.
