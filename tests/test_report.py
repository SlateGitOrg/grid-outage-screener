from __future__ import annotations

import re

import pytest

from grid_outage_screener.report import compare_screens, format_missed, format_report, format_table


@pytest.fixture(scope="module")
def comparison(dataset, model):
    return compare_screens(dataset, model)


def test_table_has_one_row_per_screen_with_the_four_columns(comparison):
    lines = format_table(comparison).splitlines()
    assert lines[0] == "Test cycle: 360 contingencies, 32 with an overloaded line"
    header = lines[1].split()
    assert header[:3] == ["screen", "caught", "missed"]
    rows = [ln for ln in lines if re.match(r"^(DC|GNN)", ln)]
    assert len(rows) == 3
    gnn = next(ln for ln in rows if ln.startswith("GNN"))
    assert re.search(
        r"GNN \(validation-calibrated\)\s+32\s+0\s+\d+/360 \(\d+\.\d%\)\s+\d+\.\d{3}$", gnn
    )


def test_missed_listing_shows_ac_and_dc_loadings(comparison):
    text = format_missed(comparison.reports[0].missed_overloads, "Missed by DC at 1.0")
    rows = text.splitlines()[2:]
    assert len(rows) == comparison.reports[0].missed
    for row in rows:
        *_, ac_s, ac_p, dc = row.split()
        assert float(ac_s) >= 1.0 >= float(dc) and float(ac_p) > 0


def test_an_empty_miss_list_is_stated(comparison):
    assert format_missed([], "Missed by X") == "Missed by X: none"


def test_report_has_a_section_for_every_screen(comparison):
    text = format_report(comparison)
    assert text.count("Missed by ") == 3
    assert text.endswith("\n")
