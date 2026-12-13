# Six-minute Exhaunt prototype demo

Use the completed saved results. Start the app before the audience:

```bash
python -m streamlit run dashboard/app.py --server.port 8511
```

Prepare the TLS + GP run, KIC 8191672 (Kepler-5 b), signal near 3.5485 days.
Use the saved candidate for the walkthrough. Explain what the Run buttons do;
starting a pipeline or calibration is not necessary during this six-minute demo.

| Time | Screen/action | Main point |
|---|---|---|
| 0:00–0:40 | Candidate overview | A brightness dip can have several causes; Exhaunt ranks signals for investigation. |
| 0:40–1:15 | Saved run information | MAST photometry via Lightkurve, NASA catalogue references; nine Kepler benchmark stars and two separate K2 sources. |
| 1:15–2:45 | Pipelines, TLS + GP, KIC 8191672 | Walk through input/drop markers, screened flux plus Wotan trend, flattened display, and folded/binned transit. Point to the roughly 3.55-day repeat. |
| 2:45–3:35 | Two pipeline tabs | BLS uses box-shaped dips and flattened flux. TLS + GP uses transit-shaped templates and models correlated variability in screened raw flux. |
| 3:35–4:30 | Vetting and FAP | Show measured flags and uncertainty. Confidence is one minus empirical FAP; outputs remain unconfirmed candidates. |
| 4:30–5:20 | Accuracy and Compare detectors | Both methods pass all five reference periods at 1% FAP. Read injection counts, held-out alarms, runtime and intervals together. |
| 5:20–6:00 | Folded transit or overview | A reproducible path from observations to inspectable evidence; broader validation and longer curves are the next steps. |

The current paired comparison has 64/72 phase-aligned injected recoveries for
TLS + GP and 15/72 for BLS, at the 1% empirical-FAP gate. Held-out simulated alarms
are 8/1000 and 6/1000. Median warm runtimes are 5.343 s and 15.704 s per star.
These measurements use at most 5000 screened points per star, a fixed injection
grid and two repeated quiet backgrounds. They do not establish universal
superiority, a full-mission runtime or planet confirmation.

The orange Wotan trend and flattened view are display/vetting products for the
GP branch; its detector searches screened raw flux. The five known references
are evaluation examples, not five newly discovered planets. Validation precision
at 10/20 sorts by confidence; the leaderboard prioritises vetting tier first.

Keep the separate K2 period-difference audit for questions. Its saved verdict is
`not_supported`; this does not identify the companions or establish orbital
architecture, masses or stability. Do not turn a pair of dips into confirmation.

If real data are unavailable, the app can show committed display fixtures with
a visible STUB warning. Their numbers are not measured accuracy. Missing files
should produce an information message. Read exact commands and the limits in
`docs/RUNTIME.md` and `docs/DATA.md` rather than improvising favourable results.
