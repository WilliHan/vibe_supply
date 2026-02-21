from __future__ import annotations

import sys
from datetime import date
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pandas as pd


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "boundary_sweep_shinhan.py"
_SPEC = spec_from_file_location("boundary_sweep_shinhan", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_mod = module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _mod
_SPEC.loader.exec_module(_mod)


class DummyStock:
    @staticmethod
    def get_market_ohlcv_by_date(fromdate: str, todate: str, ticker: str) -> pd.DataFrame:
        idx = pd.date_range("2025-02-10", periods=40, freq="B")
        return pd.DataFrame({"종가": [1] * len(idx)}, index=idx)

    @staticmethod
    def get_market_trading_value_by_date(fromdate: str, todate: str, ticker: str, on: str, detail: bool) -> pd.DataFrame:
        s = pd.to_datetime(fromdate)
        e = pd.to_datetime(todate)
        idx = pd.date_range(s, e, freq="B")
        n = len(idx)
        return pd.DataFrame({"외국인": [1_000_000] * n}, index=idx)


def test_generate_49_cases() -> None:
    cfg = _mod.SweepConfig(base_start=date(2025, 2, 20), base_end=date(2025, 3, 7))
    trading_days = [d.date() for d in pd.date_range("2025-02-10", periods=40, freq="B")]
    s_idx = _mod.find_base_index(trading_days, cfg.base_start, mode="start")
    e_idx = _mod.find_base_index(trading_days, cfg.base_end, mode="end")
    cases = _mod.generate_offset_cases(trading_days=trading_days, base_start_idx=s_idx, base_end_idx=e_idx, offsets=cfg.offsets)
    assert len(cases) == 49


def test_run_sweep_and_summary_columns() -> None:
    cfg = _mod.SweepConfig(base_start=date(2025, 2, 20), base_end=date(2025, 3, 7))
    out = _mod.run_sweep(
        config=cfg,
        hts_foreign_thousand_round=100,
        fetch_ohlcv_fn=DummyStock.get_market_ohlcv_by_date,
        fetch_value_fn=DummyStock.get_market_trading_value_by_date,
    )

    assert len(out) == 49
    for col in [
        "ticker",
        "start_offset",
        "end_offset",
        "from_date",
        "to_date",
        "hts_foreign",
        "krx_foreign",
        "diff",
        "ratio",
        "ape",
    ]:
        assert col in out.columns

    summary, meta = _mod.summarize_cases(out)
    assert {"kind", "start_offset", "end_offset", "ape", "ratio"}.issubset(summary.columns)
    assert "improvement_pct" in meta
