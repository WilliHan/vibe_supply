from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from pykrx import stock


TICKER = "055550"
BASE_START = date(2025, 2, 20)
BASE_END = date(2026, 2, 19)
OFFSETS = [-3, -2, -1, 0, 1, 2, 3]

EXCEL_PATH = Path("/mnt/d/DATA/VibeCoding/projects/sugup-cld/logs/순매수금액(250220_1y).xlsx")
OUTPUT_CSV = Path("/mnt/d/DATA/VibeCoding/projects/vibe_supply/outputs/shinhan_boundary_sweep.csv")



def ymd(d: date) -> str:
    return d.strftime("%Y%m%d")



def pick_foreign_col(df: pd.DataFrame) -> str:
    for c in ("외국인", "외국인합계"):
        if c in df.columns:
            return c
    raise KeyError(f"Foreign column not found: {list(df.columns)}")



def resolve_trading_day(base: date, trading_days: list[date], *, mode: str) -> int:
    # mode=start: first trading day >= base
    # mode=end: last trading day <= base
    if mode == "start":
        for i, d in enumerate(trading_days):
            if d >= base:
                return i
        return len(trading_days) - 1

    for i in range(len(trading_days) - 1, -1, -1):
        if trading_days[i] <= base:
            return i
    return 0



def load_hts_shinhan_foreign_kkrw() -> float:
    df = pd.read_excel(EXCEL_PATH, sheet_name="HTS")
    hit = df[df["종목명"].astype(str).str.strip() == "신한지주"]
    if hit.empty:
        raise ValueError("신한지주 row not found in HTS sheet")
    return float(pd.to_numeric(hit.iloc[0]["외인순매수"], errors="coerce"))



def fetch_foreign_cum_won(start_d: date, end_d: date) -> float:
    df = stock.get_market_trading_value_by_date(
        fromdate=ymd(start_d),
        todate=ymd(end_d),
        ticker=TICKER,
        on="순매수",
        detail=True,
    )
    if df is None or df.empty:
        return float("nan")
    col = pick_foreign_col(df)
    return float(pd.to_numeric(df[col], errors="coerce").fillna(0.0).sum())



def main() -> None:
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    # Build trading calendar around boundary window.
    cal_start = BASE_START - timedelta(days=20)
    cal_end = BASE_END + timedelta(days=20)
    ohlcv = stock.get_market_ohlcv_by_date(ymd(cal_start), ymd(cal_end), TICKER)
    if ohlcv is None or ohlcv.empty:
        raise RuntimeError("Failed to fetch trading calendar")

    trading_days = [pd.Timestamp(x).date() for x in ohlcv.index]
    base_s_idx = resolve_trading_day(BASE_START, trading_days, mode="start")
    base_e_idx = resolve_trading_day(BASE_END, trading_days, mode="end")

    hts_kkrw = load_hts_shinhan_foreign_kkrw()
    hts_won = hts_kkrw * 1000.0

    rows: list[dict[str, object]] = []
    for s_off in OFFSETS:
        for e_off in OFFSETS:
            s_idx = max(0, min(len(trading_days) - 1, base_s_idx + s_off))
            e_idx = max(0, min(len(trading_days) - 1, base_e_idx + e_off))

            start_d = trading_days[s_idx]
            end_d = trading_days[e_idx]

            if start_d > end_d:
                rows.append(
                    {
                        "start_offset": s_off,
                        "end_offset": e_off,
                        "start_date": start_d.isoformat(),
                        "end_date": end_d.isoformat(),
                        "valid": 0,
                        "krx_foreign_cum_won": float("nan"),
                        "hts_foreign_won": hts_won,
                        "ratio": float("nan"),
                        "APE": float("nan"),
                    }
                )
                continue

            krx = fetch_foreign_cum_won(start_d, end_d)
            ratio = (krx / hts_won) if hts_won != 0 else float("nan")
            ape = (abs(krx - hts_won) / abs(hts_won)) if hts_won != 0 else float("nan")

            rows.append(
                {
                    "start_offset": s_off,
                    "end_offset": e_off,
                    "start_date": start_d.isoformat(),
                    "end_date": end_d.isoformat(),
                    "valid": 1,
                    "krx_foreign_cum_won": krx,
                    "hts_foreign_won": hts_won,
                    "ratio": ratio,
                    "APE": ape,
                }
            )

    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    valid = out[out["valid"] == 1].copy()
    best_ape = valid.loc[valid["APE"].idxmin()]
    best_ratio = valid.loc[(valid["ratio"] - 1.0).abs().idxmin()]
    base = valid[(valid["start_offset"] == 0) & (valid["end_offset"] == 0)]

    if base.empty:
        base_ape = float("nan")
    else:
        base_ape = float(base.iloc[0]["APE"])

    best_ape_val = float(best_ape["APE"])
    if pd.notna(base_ape) and base_ape != 0:
        improvement_pct = (base_ape - best_ape_val) / base_ape * 100.0
    else:
        improvement_pct = float("nan")

    print(f"OUTPUT={OUTPUT_CSV}")
    print(f"BASE_APE={base_ape}")
    print("BEST_APE_CASE")
    print(best_ape.to_string())
    print("BEST_RATIO_CASE")
    print(best_ratio.to_string())
    print(f"IMPROVEMENT_VS_BASE_PCT={improvement_pct}")


if __name__ == "__main__":
    main()
