from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable

import pandas as pd
from pykrx import stock


TICKER = "055550"
BASE_START = date(2025, 2, 20)
BASE_END = date(2026, 2, 19)
OFFSETS = (-3, -2, -1, 0, 1, 2, 3)

DEFAULT_EXCEL = Path("/mnt/d/DATA/VibeCoding/projects/sugup-cld/logs/순매수금액(250220_1y).xlsx")
OUT_CSV = Path("/mnt/d/DATA/VibeCoding/projects/vibe_supply/outputs/shinhan_boundary_sweep.csv")
OUT_SUMMARY_CSV = Path("/mnt/d/DATA/VibeCoding/projects/vibe_supply/outputs/shinhan_boundary_sweep_summary.csv")


@dataclass(frozen=True)
class SweepConfig:
    ticker: str = TICKER
    base_start: date = BASE_START
    base_end: date = BASE_END
    offsets: tuple[int, ...] = OFFSETS



def ymd(d: date) -> str:
    return d.strftime("%Y%m%d")



def parse_ymd(s: str) -> date:
    return datetime.strptime(s, "%Y%m%d").date()



def pick_foreign_col(df: pd.DataFrame) -> str:
    for col in ("외국인", "외국인합계"):
        if col in df.columns:
            return col
    raise KeyError(f"foreign column not found: {list(df.columns)}")



def convert_won_to_thousand_round(value_won: float) -> int:
    return int(round(float(value_won) / 1000.0))



def resolve_excel_path(input_path: Path | None = None) -> Path:
    if input_path and input_path.exists():
        return input_path

    # Reuse loader utilities from reproduce_hts_netbuy.py if available.
    rep_path = Path(__file__).resolve().parent / "reproduce_hts_netbuy.py"
    if rep_path.exists():
        try:
            import importlib.util

            spec = importlib.util.spec_from_file_location("reproduce_hts_netbuy", rep_path)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                resolved = mod.resolve_input_path("/mnt/data/순매수금액(250220_1y).xlsx")
                if Path(resolved).exists():
                    return Path(resolved)
        except Exception:
            pass

    if DEFAULT_EXCEL.exists():
        return DEFAULT_EXCEL
    raise FileNotFoundError("HTS excel path not found")



def load_hts_shinhan_foreign_thousand_round(excel_path: Path | None = None) -> int:
    p = resolve_excel_path(excel_path)
    df = pd.read_excel(p, sheet_name="HTS")
    hit = df[df["종목명"].astype(str).str.strip() == "신한지주"]
    if hit.empty:
        raise ValueError("신한지주 row not found in HTS sheet")
    hts_kkrw = float(pd.to_numeric(hit.iloc[0]["외인순매수"], errors="coerce"))
    return int(round(hts_kkrw))



def get_trading_days(
    ticker: str,
    cal_start: date,
    cal_end: date,
    fetch_ohlcv_fn: Callable[..., pd.DataFrame] = stock.get_market_ohlcv_by_date,
) -> list[date]:
    ohlcv = fetch_ohlcv_fn(ymd(cal_start), ymd(cal_end), ticker)
    if ohlcv is None or ohlcv.empty:
        raise RuntimeError("failed to fetch trading days")
    return [pd.Timestamp(x).date() for x in ohlcv.index]



def find_base_index(trading_days: list[date], target: date, *, mode: str) -> int:
    if mode == "start":
        for i, d in enumerate(trading_days):
            if d >= target:
                return i
        return len(trading_days) - 1
    if mode == "end":
        for i in range(len(trading_days) - 1, -1, -1):
            if trading_days[i] <= target:
                return i
        return 0
    raise ValueError("mode must be start or end")



def generate_offset_cases(
    *,
    trading_days: list[date],
    base_start_idx: int,
    base_end_idx: int,
    offsets: tuple[int, ...],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    n = len(trading_days)

    for s_off in offsets:
        for e_off in offsets:
            start_i = base_start_idx + s_off
            end_i = base_end_idx + e_off

            if start_i < 0 or end_i < 0 or start_i >= n or end_i >= n:
                rows.append(
                    {
                        "start_offset": s_off,
                        "end_offset": e_off,
                        "valid": 0,
                        "skip_reason": "index_out_of_range",
                    }
                )
                continue

            from_d = trading_days[start_i]
            to_d = trading_days[end_i]
            if start_i > end_i:
                rows.append(
                    {
                        "start_offset": s_off,
                        "end_offset": e_off,
                        "from_date": from_d.isoformat(),
                        "to_date": to_d.isoformat(),
                        "valid": 0,
                        "skip_reason": "start_after_end",
                    }
                )
                continue

            rows.append(
                {
                    "start_offset": s_off,
                    "end_offset": e_off,
                    "from_date": from_d.isoformat(),
                    "to_date": to_d.isoformat(),
                    "valid": 1,
                    "skip_reason": "",
                }
            )
    return rows



def fetch_foreign_sum_thousand_round(
    *,
    ticker: str,
    from_date: date,
    to_date: date,
    fetch_value_fn: Callable[..., pd.DataFrame] = stock.get_market_trading_value_by_date,
) -> int:
    df = fetch_value_fn(
        fromdate=ymd(from_date),
        todate=ymd(to_date),
        ticker=ticker,
        on="순매수",
        detail=True,
    )
    if df is None or df.empty:
        return int(0)
    foreign_col = pick_foreign_col(df)
    won_sum = float(pd.to_numeric(df[foreign_col], errors="coerce").fillna(0.0).sum())
    return convert_won_to_thousand_round(won_sum)



def summarize_cases(result_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    valid = result_df[result_df["valid"] == 1].copy()
    if valid.empty:
        raise ValueError("no valid rows")

    ape_min_row = valid.loc[valid["ape"].idxmin()].copy()
    ratio_min_row = valid.loc[(valid["ratio"] - 1.0).abs().idxmin()].copy()

    base_row = valid[(valid["start_offset"] == 0) & (valid["end_offset"] == 0)]
    if base_row.empty:
        base_ape = float("nan")
    else:
        base_ape = float(base_row.iloc[0]["ape"])

    best_ape = float(ape_min_row["ape"])
    if pd.notna(base_ape) and base_ape != 0:
        improvement_pct = (base_ape - best_ape) / base_ape * 100.0
    else:
        improvement_pct = float("nan")

    summary_df = pd.DataFrame(
        [
            {
                "kind": "ape_min",
                **ape_min_row.to_dict(),
            },
            {
                "kind": "ratio_closest_to_1",
                **ratio_min_row.to_dict(),
            },
            {
                "kind": "base_0_0",
                **(base_row.iloc[0].to_dict() if not base_row.empty else {}),
            },
        ]
    )

    meta = {
        "base_ape": base_ape,
        "best_ape": best_ape,
        "improvement_pct": improvement_pct,
    }
    return summary_df, meta



def run_sweep(
    *,
    config: SweepConfig,
    hts_foreign_thousand_round: int,
    fetch_ohlcv_fn: Callable[..., pd.DataFrame] = stock.get_market_ohlcv_by_date,
    fetch_value_fn: Callable[..., pd.DataFrame] = stock.get_market_trading_value_by_date,
) -> pd.DataFrame:
    cal_start = config.base_start - timedelta(days=30)
    cal_end = config.base_end + timedelta(days=30)

    trading_days = get_trading_days(config.ticker, cal_start, cal_end, fetch_ohlcv_fn=fetch_ohlcv_fn)
    base_start_idx = find_base_index(trading_days, config.base_start, mode="start")
    base_end_idx = find_base_index(trading_days, config.base_end, mode="end")

    cases = generate_offset_cases(
        trading_days=trading_days,
        base_start_idx=base_start_idx,
        base_end_idx=base_end_idx,
        offsets=config.offsets,
    )

    out_rows: list[dict[str, object]] = []
    for row in cases:
        out = {
            "ticker": config.ticker,
            "base_start": config.base_start.isoformat(),
            "base_end": config.base_end.isoformat(),
            **row,
        }

        if int(row["valid"]) == 0:
            out.update(
                {
                    "hts_foreign": hts_foreign_thousand_round,
                    "krx_foreign": pd.NA,
                    "diff": pd.NA,
                    "ratio": pd.NA,
                    "ape": pd.NA,
                }
            )
            out_rows.append(out)
            continue

        from_d = date.fromisoformat(str(row["from_date"]))
        to_d = date.fromisoformat(str(row["to_date"]))
        krx_foreign = fetch_foreign_sum_thousand_round(
            ticker=config.ticker,
            from_date=from_d,
            to_date=to_d,
            fetch_value_fn=fetch_value_fn,
        )

        hts = float(hts_foreign_thousand_round)
        krx = float(krx_foreign)
        diff = krx - hts
        ratio = (krx / hts) if hts != 0 else pd.NA
        ape = (abs(diff) / abs(hts)) if hts != 0 else pd.NA

        out.update(
            {
                "hts_foreign": int(hts_foreign_thousand_round),
                "krx_foreign": int(krx_foreign),
                "diff": diff,
                "ratio": ratio,
                "ape": ape,
            }
        )
        out_rows.append(out)

    return pd.DataFrame(out_rows)



def main() -> None:
    cfg = SweepConfig()
    hts_foreign = load_hts_shinhan_foreign_thousand_round()
    result_df = run_sweep(config=cfg, hts_foreign_thousand_round=hts_foreign)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    summary_df, meta = summarize_cases(result_df)
    summary_df["base_ape"] = meta["base_ape"]
    summary_df["best_ape"] = meta["best_ape"]
    summary_df["improvement_pct_vs_0_0"] = meta["improvement_pct"]
    summary_df.to_csv(OUT_SUMMARY_CSV, index=False, encoding="utf-8-sig")

    ape_min = summary_df[summary_df["kind"] == "ape_min"].iloc[0]
    ratio_min = summary_df[summary_df["kind"] == "ratio_closest_to_1"].iloc[0]

    print(f"OUTPUT={OUT_CSV}")
    print(f"OUTPUT_SUMMARY={OUT_SUMMARY_CSV}")
    print(f"APE_MIN_CASE=start_offset={int(ape_min['start_offset'])}, end_offset={int(ape_min['end_offset'])}, from={ape_min['from_date']}, to={ape_min['to_date']}, ape={float(ape_min['ape'])}, ratio={float(ape_min['ratio'])}")
    print(f"RATIO_MIN_CASE=start_offset={int(ratio_min['start_offset'])}, end_offset={int(ratio_min['end_offset'])}, from={ratio_min['from_date']}, to={ratio_min['to_date']}, ape={float(ratio_min['ape'])}, ratio={float(ratio_min['ratio'])}")
    print(f"IMPROVEMENT_VS_0_0_PCT={meta['improvement_pct']}")


if __name__ == "__main__":
    main()
