from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pykrx import stock


FROM_DATE = "20250220"
TO_DATE = "20260219"
TICKER = "055550"
OUTPUT_DIR = Path("/mnt/d/DATA/VibeCoding/projects/vibe_supply/outputs")


def pick_foreign_col(df: pd.DataFrame) -> str:
    for c in ("외국인", "외국인합계"):
        if c in df.columns:
            return c
    raise KeyError(f"Foreign column not found. columns={list(df.columns)}")



def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = stock.get_market_trading_value_by_date(
        fromdate=FROM_DATE,
        todate=TO_DATE,
        ticker=TICKER,
        on="순매수",
        detail=True,
    )
    if df is None or df.empty:
        raise RuntimeError("Empty dataframe from pykrx")

    foreign_col = pick_foreign_col(df)

    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df.index).strftime("%Y-%m-%d"),
            "daily_netbuy": pd.to_numeric(df[foreign_col], errors="coerce").fillna(0.0),
        }
    )
    out["cumulative_netbuy"] = out["daily_netbuy"].cumsum()
    out["rolling_5d_sum"] = out["daily_netbuy"].rolling(window=5, min_periods=1).sum()
    out["abs_daily_netbuy"] = out["daily_netbuy"].abs()

    detail_csv = OUTPUT_DIR / "shinhan_foreign_daily_breakdown.csv"
    out.to_csv(detail_csv, index=False, encoding="utf-8-sig")

    top_spikes = out.nlargest(5, "abs_daily_netbuy").copy()

    # turning points: sign change in daily netbuy (excluding zero days)
    s = np.sign(out["daily_netbuy"]).replace(0, np.nan)
    prev = s.shift(1)
    turning_mask = s.notna() & prev.notna() & (s != prev)
    turning_points = out.loc[turning_mask, ["date", "daily_netbuy", "cumulative_netbuy"]].copy()

    final_total = float(out["cumulative_netbuy"].iloc[-1])
    top_spikes["pct_of_final_total"] = np.nan
    top_spikes["abs_pct_of_final_total"] = np.nan
    if final_total != 0:
        top_spikes["pct_of_final_total"] = top_spikes["daily_netbuy"] / final_total * 100.0
        top_spikes["abs_pct_of_final_total"] = top_spikes["abs_daily_netbuy"] / abs(final_total) * 100.0

    spike_csv = OUTPUT_DIR / "shinhan_foreign_spike_days.csv"
    top_spikes.to_csv(spike_csv, index=False, encoding="utf-8-sig")

    print(f"TICKER={TICKER}")
    print(f"PERIOD={FROM_DATE}~{TO_DATE}")
    print(f"FOREIGN_COL={foreign_col}")
    print(f"FINAL_CUMULATIVE={final_total}")
    print(f"TURNING_POINTS_COUNT={int(turning_points.shape[0])}")
    print(f"WROTE={detail_csv}")
    print(f"WROTE={spike_csv}")
    print("TOP_SPIKES")
    print(top_spikes[["date", "daily_netbuy", "cumulative_netbuy", "abs_daily_netbuy", "pct_of_final_total", "abs_pct_of_final_total"]].to_string(index=False))


if __name__ == "__main__":
    main()
