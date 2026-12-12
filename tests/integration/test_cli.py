import json

import numpy as np

from run_pipeline import run


def test_cli_run_writes_the_dashboard_contract(tmp_path, stub_loader):
    out = tmp_path / "results"

    run(["KIC 11904151", "KIC 6922244"], mission="kepler", out=out,
        detector="auto", offline=True, verbose=False)

    candidates = json.loads((out / "candidates.json").read_text())
    assert len(candidates) >= 1
    assert all("rank" in candidate and "flags" in candidate for candidate in candidates)
    assert [c["rank"] for c in candidates] == list(range(1, len(candidates) + 1))

    manifest = json.loads((out / "run_manifest.json").read_text())
    assert manifest["n_stars_requested"] == 2
    assert len(manifest["stars"]) == 2

    for star in manifest["stars"]:
        path = out / star["npz"]
        assert path.exists()
        data = np.load(path)
        assert data["time"].size == data["flux_raw"].size == data["flux_flat"].size
        assert data["periods"].size == data["power"].size > 0
