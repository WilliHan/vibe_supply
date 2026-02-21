import math
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pandas as pd


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "reproduce_hts_netbuy.py"
_SPEC = spec_from_file_location("reproduce_hts_netbuy", SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_mod = module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _mod
_SPEC.loader.exec_module(_mod)


def test_infer_session_type_regular_only() -> None:
    assert _mod.infer_session_type(False, False) == "regular_only"


def test_infer_session_type_afterhours_requested_not_supported() -> None:
    assert _mod.infer_session_type(True, False) == "regular_plus_afterhours_requested_not_supported"


def test_convert_won_value_modes() -> None:
    assert _mod.convert_won_value(1234, "won") == 1234
    assert _mod.convert_won_value(1999, "thousand_floor") == 1
    assert _mod.convert_won_value(1501, "thousand_round") == 2


def test_compute_metric_bundle_exclusion() -> None:
    hts = pd.Series([100.0, 200.0, 50.0])
    model = pd.Series([90.0, 240.0, 55.0])
    hts_won = pd.Series([2_000_000.0, 500_000.0, 5_000_000.0])

    _, summary = _mod.compute_metric_bundle(
        hts_cmp=hts,
        model_cmp=model,
        hts_won_for_eps=hts_won,
        mape_eps_won=1_000_000,
        prefix="x",
    )

    assert summary["x_excluded_count"] == 1
    assert not math.isnan(summary["x_mape"])
    assert not math.isnan(summary["x_mape_excl_small_denom"])


def test_find_foreign_related_labels() -> None:
    labels = ["개인", "외국인", "기타외국인", "기관합계"]
    out = _mod.find_foreign_related_labels(labels)
    assert "외국인" in out
    assert "기타외국인" in out
    assert "개인" not in out
