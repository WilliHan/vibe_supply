from __future__ import annotations

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pandas as pd


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "investor_column_matching_scan.py"
_SPEC = spec_from_file_location("investor_column_matching_scan", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_mod = module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _mod
_SPEC.loader.exec_module(_mod)


def test_build_and_rank_rows_smoke() -> None:
    df = pd.DataFrame(
        {
            "외국인": [1000, -500, 200],
            "기타외국인": [100, 100, 100],
            "금융투자": [500, 500, 500],
        }
    )

    rows = _mod.build_single_column_rows(df, hts_target_thousand=1)
    rows += _mod.build_combo_rows(df, [("외국인+기타외국인", ["외국인", "기타외국인"])], hts_target_thousand=1)

    ranked = _mod.rank_top(rows, top_n=3)
    assert len(ranked) <= 3
    for c in ["candidate", "krx_value_thousand_round", "ratio", "ape", "sign_match"]:
        assert c in ranked.columns


def test_metric_row_sign_match() -> None:
    row = _mod.metric_row("x", won_sum=2_000.0, hts_target_thousand=2)
    assert row["sign_match"] == 1
    assert row["krx_value_thousand_round"] == 2
