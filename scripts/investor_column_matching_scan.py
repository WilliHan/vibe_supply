from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from pykrx import stock


TICKER = "055550"
FROM_DATE = "20250220"
TO_DATE = "20260219"
TOP_N = 10

OUT_FOREIGN = Path("/mnt/d/DATA/VibeCoding/projects/vibe_supply/outputs/shinhan_investor_column_match_foreign.csv")
OUT_INST = Path("/mnt/d/DATA/VibeCoding/projects/vibe_supply/outputs/shinhan_investor_column_match_institution.csv")



def to_thousand_round(value_won: float) -> int:
    return int(round(float(value_won) / 1000.0))



def load_hts_shinhan_values_thousand_round() -> tuple[int, int]:
    excel = Path("/mnt/d/DATA/VibeCoding/projects/sugup-cld/logs/순매수금액(250220_1y).xlsx")
    df = pd.read_excel(excel, sheet_name="HTS")
    row = df[df["종목명"].astype(str).str.strip() == "신한지주"]
    if row.empty:
        raise ValueError("신한지주 row not found")

    hts_foreign = int(round(float(pd.to_numeric(row.iloc[0]["외인순매수"], errors="coerce"))))
    hts_inst = int(round(float(pd.to_numeric(row.iloc[0]["기관순매수"], errors="coerce"))))
    return hts_foreign, hts_inst



def fetch_investor_detail_df() -> pd.DataFrame:
    df = stock.get_market_trading_value_by_date(
        fromdate=FROM_DATE,
        todate=TO_DATE,
        ticker=TICKER,
        on="순매수",
        detail=True,
    )
    if df is None or df.empty:
        raise RuntimeError("empty investor detail df")
    return df.copy()



def metric_row(name: str, won_sum: float, hts_target_thousand: int) -> dict[str, object]:
    krx_thousand = to_thousand_round(won_sum)
    diff = krx_thousand - hts_target_thousand

    if hts_target_thousand == 0:
        ratio = np.nan
        ape = np.nan
    else:
        ratio = krx_thousand / hts_target_thousand
        ape = abs(diff / hts_target_thousand)

    sign_match = int(np.sign(krx_thousand) == np.sign(hts_target_thousand))

    return {
        "candidate": name,
        "krx_value_thousand_round": krx_thousand,
        "hts_value_thousand_round": int(hts_target_thousand),
        "diff": diff,
        "ratio": ratio,
        "ape": ape,
        "sign_match": sign_match,
    }



def build_single_column_rows(df: pd.DataFrame, hts_target_thousand: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for col in df.columns:
        won_sum = float(pd.to_numeric(df[col], errors="coerce").fillna(0.0).sum())
        rows.append(metric_row(col, won_sum, hts_target_thousand))
    return rows



def build_combo_rows(
    df: pd.DataFrame,
    combos: Iterable[tuple[str, list[str]]],
    hts_target_thousand: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for combo_name, cols in combos:
        if not all(c in df.columns for c in cols):
            continue
        won_sum = float(df[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).sum(axis=1).sum())
        rows.append(metric_row(combo_name, won_sum, hts_target_thousand))
    return rows



def rank_top(rows: list[dict[str, object]], top_n: int = TOP_N) -> pd.DataFrame:
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(by=["ape", "sign_match"], ascending=[True, False]).head(top_n).reset_index(drop=True)



def main() -> None:
    OUT_FOREIGN.parent.mkdir(parents=True, exist_ok=True)

    hts_foreign, hts_inst = load_hts_shinhan_values_thousand_round()
    detail_df = fetch_investor_detail_df()

    foreign_rows = build_single_column_rows(detail_df, hts_foreign)
    foreign_rows += build_combo_rows(
        detail_df,
        [
            ("외국인_only", ["외국인"]),
            ("기타외국인_only", ["기타외국인"]),
            ("외국인+기타외국인", ["외국인", "기타외국인"]),
        ],
        hts_foreign,
    )

    inst_rows = build_single_column_rows(detail_df, hts_inst)
    inst_rows += build_combo_rows(
        detail_df,
        [
            ("기관합(연기금제외)", ["금융투자", "보험", "투신", "사모", "은행", "기타금융"]),
            ("기관합(연기금포함)", ["금융투자", "보험", "투신", "사모", "은행", "기타금융", "연기금"]),
            ("기관합+기타법인", ["금융투자", "보험", "투신", "사모", "은행", "기타금융", "연기금", "기타법인"]),
        ],
        hts_inst,
    )

    foreign_top = rank_top(foreign_rows, TOP_N)
    inst_top = rank_top(inst_rows, TOP_N)

    foreign_top.to_csv(OUT_FOREIGN, index=False, encoding="utf-8-sig")
    inst_top.to_csv(OUT_INST, index=False, encoding="utf-8-sig")

    print(f"OUTPUT_FOREIGN={OUT_FOREIGN}")
    print(f"OUTPUT_INSTITUTION={OUT_INST}")
    print(f"HTS_FOREIGN={hts_foreign}")
    print(f"HTS_INSTITUTION={hts_inst}")
    print("FOREIGN_TOP3")
    print(foreign_top.head(3).to_string(index=False))
    print("INSTITUTION_TOP3")
    print(inst_top.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
