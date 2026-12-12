"""Presentation regressions: units, unknowns, status semantics and navigation."""
from pathlib import Path

import pytest

from dashboard import app, data_access as da, plots


def test_formatting_keeps_zero_and_unknown_values_distinct():
    assert app._f(0) == '0.000'
    assert app._pct(0) == '0.0%'
    assert app._f(None) == app._pct(float('nan')) == '—'
    assert app._interval([0, 1]) == '0.0% – 100.0%'
    assert app._interval(None) == '— – —'


def test_filters_preserve_stored_order_and_match_star_text():
    rows = [dict(star_id='KIC 12', tier='candidate', rank=2),
            dict(star_id='KIC 123', tier='likely_fp', rank=1)]
    assert app._filter_candidates(rows, ['candidate'], ' kic 12 ') == rows[:1]
    assert app._filter_candidates(rows, list(app.TIER_LABEL), '') == rows
    assert app._filter_candidates(rows, [], '') == []


def test_unevaluated_check_never_looks_like_a_pass():
    table = app._flags_table({'flags': {'secondary': {'flag': False, 'note': 'not evaluated'},
                                       'odd_even': {'flag': True}}})
    assert list(table['Result']) == ['not evaluated', 'Flag raised']
    assert table.iloc[0]['Check'] == 'Secondary eclipse'


def test_open_candidate_retains_identity_before_navigation(monkeypatch):
    state = {}
    monkeypatch.setattr(app.st, 'session_state', state)
    app._open_candidate(4)
    assert state == {'selected_rank': 4, 'view': 'Candidate quick check'}


def test_grid_keeps_four_evidence_levels_and_removal_markers(monkeypatch, tmp_path):
    monkeypatch.setattr(da, 'RESULTS_DIR', tmp_path/'absent')
    candidate = da.load_candidates()[0]
    figure = plots.level_strip_figure(da.load_star_curve(candidate), candidate, layout='grid')
    assert len(figure.axes) == 4
    assert figure.axes[0].get_position().y0 > figure.axes[2].get_position().y0
    labels = {line.get_label() for line in figure.axes[0].lines}
    assert {'quality/NaN dropped', 'clipped positive outlier'} <= labels
    assert any(p.get_label() == 'in-transit window' for p in figure.axes[3].patches)
    app.plt.close(figure)


def test_candidate_view_uses_ppm_and_exposes_confidence_interval(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(da, 'RESULTS_DIR', tmp_path/'absent')
    original = da.load_candidates
    candidates = original()
    candidates[0] = dict(candidates[0], depth=.003, fap_lo=.01, fap_hi=.05)
    monkeypatch.setattr(da, 'load_candidates', lambda: candidates)
    at = AppTest.from_file(str(Path(app.__file__)), default_timeout=60).run()
    at.sidebar.radio[0].set_value('Candidate quick check').run()
    assert not at.exception
    assert next(m.value for m in at.metric if m.label == 'Dip depth') == '3000 ppm'
    assert any('95.0% – 99.0%' in c.value for c in at.caption)
    assert any('Vetting checks' in e.label for e in at.expander)


def test_case_verdict_is_explained_without_dumping_notes(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(da, 'RESULTS_DIR', tmp_path/'absent')
    monkeypatch.setattr(da, 'load_pair_summary', lambda: {
        'star_id': 'target', 'dP_hat': 0., 'verdict': {
            'label': 'not_supported', 'p_value': 1., 'power': .88, 'lam': 0.,
            'notes': {'snr_filtered': False, 'n_power_rows': 50}}})
    at = AppTest.from_file(str(Path(app.__file__)), default_timeout=60).run()
    at.sidebar.radio[0].set_value('Case study').run()
    assert not at.exception
    assert any('Different periods are not supported' == h.value for h in at.subheader)
    assert any('No alternative trials matched' in w.value for w in at.warning)
    assert not any('Verdict notes:' in c.value for c in at.caption)


def test_few_event_signals_are_visible_below_primary_table(monkeypatch,tmp_path):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setattr(da,'RESULTS_DIR',tmp_path/'absent')
    monkeypatch.setattr(da,'load_few_event_candidates',lambda:[dict(star_id='few',n_transits=2,rank=0,tier='warning')])
    at=AppTest.from_file(str(Path(app.__file__)),default_timeout=60).run()
    assert not at.exception
    assert any('outside primary ranking' in e.label for e in at.expander)
