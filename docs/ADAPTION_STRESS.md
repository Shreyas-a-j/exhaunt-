# Adaption robustness test

Adaption is an optional source of synthetic **scenario settings**, outside the
scientific pipeline. It receives ten text/JSON seed examples describing transits,
eclipsing binaries, isolated dips, noise, gaps and flares. It receives no cached
stellar photometry. Its output is validated against fixed numeric bounds before
local code constructs any light curve.

Both standard BLS and TLS 2.x + GP search identical, seeded synthetic inputs using
the existing `process_star` implementation. Input SHA-256 hashes and the detector
actually used are recorded. The API key stays in the ignored local environment;
no key is passed to the local science workers. The dashboard launches no Adaption
requests.

## Execution and credit control

The 13 December 2026 test uses the provider's dataset import, cost-estimate,
`augment(similar_rows=...)`, status and download endpoints. It imports the seeds
as raw prompt/completion pairs. It requests five generated scenarios first, checks
them through both pipelines, then permits a bounded follow-up batch. Every paid
request has an idempotency key. A local guard rejects quotes exceeding the
session's 10-credit cap, within the owner's approximately 1,000 available credits.

The provider's quote/reservation is recorded separately from an account balance;
the test does not infer a remaining balance. API authentication, seed upload,
generation and download passed the five-scenario canary: all five settings were
valid, and both pipelines completed them without crashes or detector fallbacks.
Input hashes matched for all five pairs. That gate checks execution and data
integrity; it does not require every injected planet to survive vetting.

The canary and the 45-scenario follow-up were each quoted at 1 credit, for a total
of 2 quoted/reserved credits. The follow-up remains gated on the canary and does
not start a model-training job. Results are recorded in the local execution
receipts described below.

## Interpretation

This is an exploratory robustness test, not a replacement for the paired,
calibrated [detector benchmark](RUNTIME.md). Synthetic scenarios can intentionally
be too noisy, too sparse or outside a detector's template assumptions. A missed
transit is a measured limitation; it is distinct from a software crash.

Recovery requires period or harmonic timing agreement **and** epoch agreement.
Planet recovery denominators exclude cases with fewer than three observed events.
We report detection separately from survival of the fixed vetting rules. A
surviving warning is not a confirmed planet. Binary and no-signal cases are
reported separately.

The saved quiet-star null distributions do not describe these arbitrary synthetic
backgrounds. No empirical FAP or "99% confidence" is transferred to them. Control
outputs describe uncalibrated detections after vetting, not false-alarm rates at
the benchmark's 1% operating point. Worker runtimes include cold starts and
concurrency and are not a detector speed benchmark.

## Local receipts

Execution artifacts live in ignored `results/adaption_stress/2026-12-13/` in the
delivery checkout. They include the seed snapshot, validated and rejected
scenarios, paired per-case JSONL outputs, API quotes/reservations, request timings,
input hashes, source commit, executable local audit scripts and processing logs.
They contain no API key or signed upload URL. These generated artifacts are not
part of a fresh Git clone.

Provider references: [augmentation and estimates](https://docs.adaptionlabs.ai/api/resources/datasets/methods/augment/),
[scenario expansion](https://docs.adaptionlabs.ai/adaptive-data/expand-data/),
[dataset upload](https://docs.adaptionlabs.ai/api/resources/datasets/methods/create/).
