# StarForge dashboard

Start with `streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8511`.
See the repository README for installation and real-data setup.

**Pipelines** contains separate TLS 2.x + GP and standard BLS tabs. Each has its
own run button, star/signal selection, point-retention chart, full-width input,
screened/trend, flattened, folded and period-search graphs. Charts support pan,
zoom, reset and full-screen viewing. Select Overview for a compact comparison;
expand Saved data & chart export for CSV and a print-quality PNG.

TLS + GP searches raw screened flux. The Wotan trend and flattened view are
labelled display/vetting products, not saved GP predictions. Missing or legacy
artifacts remain explicit; fixture values never fill partial real results.

Buttons launch the existing project CLI offline using the corresponding null
table's exact configuration. They serialize jobs and publish an immutable result
folder through `results/run_index.json` only after all requested stars complete
with matching calibration. Previous results survive failure or timeout. Live
logs and completion status stay above the graphs. Each detector's saved run
selector keeps its candidates and accuracy together. Accuracy is carried forward
only when configuration and input hashes match the original evaluated run.

The comparison, calibration and case-study pages plot recorded outputs. Rendering
never cleans, detects, re-ranks or makes scientific decisions. The dashboard does
not use Adaption or transmit API keys.
