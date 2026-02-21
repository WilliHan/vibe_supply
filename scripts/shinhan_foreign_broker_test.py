from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import requests
from pykrx import stock
from pykrx.website.krx.market.ticker import get_stock_ticker_isin


TICKER = "055550"
FROM_DATE = "20250220"
TO_DATE = "20260219"
OUT_CSV = Path("/mnt/d/DATA/VibeCoding/projects/vibe_supply/outputs/shinhan_broker_test.csv")

URL = "https://data.krx.co.kr/comm/bldAttendant/getJsonData.cmd"
HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Referer": "https://data.krx.co.kr/contents/MDC/MDI/outerLoader/index.cmd",
}

BROKER_NAME_FIELDS = [
    "MEMB_NM",
    "MBR_NM",
    "BRK_NM",
    "ORGN_NM",
    "SECU_NM",
    "TRDP_NM",
    "회원사",
    "창구",
    "증권사",
]
NETBUY_FIELDS = [
    "NETBID_TRDVAL",
    "NET_TRDVAL",
    "NET_TRD_VAL",
    "순매수거래대금",
]

FOREIGN_BROKER_KEYWORDS = [
    "JP", "JPMORGAN", "UBS", "GOLDMAN", "MORGAN", "CREDIT", "DEUTSCHE", "HSBC", "CITI", "NOMURA",
    "맥쿼리", "모건", "골드만", "씨티", "노무라", "메릴", "바클레이", "도이치", "크레디트",
]

CANDIDATE_BLDS = [
    "dbms/MDC/STAT/standard/MDCSTAT02304",
    "dbms/MDC/STAT/standard/MDCSTAT02305",
    "dbms/MDC/STAT/standard/MDCSTAT02306",
    "dbms/MDC/STAT/standard/MDCSTAT02501",
    "dbms/MDC/STAT/standard/MDCSTAT02502",
    "dbms/MDC/STAT/standard/MDCSTAT02503",
    "dbms/MDC/STAT/standard/MDCSTAT02601",
    "dbms/MDC/STAT/standard/MDCSTAT02602",
    "dbms/MDC/STAT/standard/MDCSTAT02603",
]



def to_thousand_round(won: float) -> int:
    return int(round(float(won) / 1000.0))



def load_hts_thousand_round() -> int:
    excel = Path("/mnt/d/DATA/VibeCoding/projects/sugup-cld/logs/순매수금액(250220_1y).xlsx")
    df = pd.read_excel(excel, sheet_name="HTS")
    row = df[df["종목명"].astype(str).str.strip() == "신한지주"]
    if row.empty:
        raise ValueError("신한지주 not found in HTS")
    return int(round(float(pd.to_numeric(row.iloc[0]["외인순매수"], errors="coerce"))))



def pykrx_foreign_thousand_round() -> int:
    df = stock.get_market_trading_value_by_date(
        fromdate=FROM_DATE,
        todate=TO_DATE,
        ticker=TICKER,
        on="순매수",
        detail=True,
    )
    col = "외국인" if "외국인" in df.columns else "외국인합계"
    won = float(pd.to_numeric(df[col], errors="coerce").fillna(0).sum())
    return to_thousand_round(won)



def try_fetch_bld(bld: str, isin: str) -> pd.DataFrame | None:
    payloads = [
        {"bld": bld, "strtDd": FROM_DATE, "endDd": TO_DATE, "isuCd": isin, "inqTpCd": 2, "trdVolVal": 2, "askBid": 3, "detailView": 1},
        {"bld": bld, "strtDd": FROM_DATE, "endDd": TO_DATE, "isuCd": isin},
        {"bld": bld, "trdDd": TO_DATE, "isuCd": isin},
    ]
    for p in payloads:
        try:
            r = requests.post(URL, headers=HEADERS, data=p, timeout=20)
            if r.status_code != 200:
                continue
            j = r.json()
            out = j.get("output")
            if isinstance(out, list) and out:
                return pd.DataFrame(out)
        except Exception:
            continue
    return None



def detect_broker_columns(df: pd.DataFrame) -> tuple[str | None, str | None]:
    broker_col = None
    for c in BROKER_NAME_FIELDS:
        if c in df.columns:
            broker_col = c
            break

    net_col = None
    for c in NETBUY_FIELDS:
        if c in df.columns:
            net_col = c
            break

    return broker_col, net_col



def compute_foreign_broker_sum(df: pd.DataFrame, broker_col: str, net_col: str) -> int:
    names = df[broker_col].astype(str).str.upper()
    mask = names.apply(lambda x: any(k.upper() in x for k in FOREIGN_BROKER_KEYWORDS))
    vals = pd.to_numeric(df.loc[mask, net_col].astype(str).str.replace(",", "", regex=False), errors="coerce").fillna(0)
    return int(round(float(vals.sum())))



def ratio_ape(value: float, hts: float) -> tuple[float, float]:
    if hts == 0:
        return float("nan"), float("nan")
    ratio = value / hts
    ape = abs((value - hts) / hts)
    return ratio, ape



def main() -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    hts = load_hts_thousand_round()
    pykrx_val = pykrx_foreign_thousand_round()

    isin = get_stock_ticker_isin(TICKER)

    broker_value = np.nan
    broker_bld = None
    broker_detail = "broker_bld_not_found_or_no_broker_columns"

    tried_info: list[dict[str, object]] = []
    for bld in CANDIDATE_BLDS:
        df = try_fetch_bld(bld, isin)
        if df is None or df.empty:
            tried_info.append({"bld": bld, "status": "no_output"})
            continue

        broker_col, net_col = detect_broker_columns(df)
        tried_info.append({"bld": bld, "status": "output", "columns": "|".join(df.columns), "broker_col": broker_col or "", "net_col": net_col or ""})
        if broker_col and net_col:
            won = compute_foreign_broker_sum(df, broker_col, net_col)
            broker_value = to_thousand_round(won)
            broker_bld = bld
            broker_detail = f"matched:{bld}:{broker_col}:{net_col}"
            break

    py_ratio, py_ape = ratio_ape(pykrx_val, hts)
    br_ratio, br_ape = ratio_ape(float(broker_value) if pd.notna(broker_value) else np.nan, hts)

    rows = [
        {"source": "hts", "value_thousand_round": hts, "ratio_to_hts": 1.0, "ape": 0.0, "detail": "baseline"},
        {"source": "pykrx_foreign", "value_thousand_round": pykrx_val, "ratio_to_hts": py_ratio, "ape": py_ape, "detail": "get_market_trading_value_by_date(detail=True, 외국인)"},
        {"source": "krx_broker_foreign", "value_thousand_round": broker_value, "ratio_to_hts": br_ratio, "ape": br_ape, "detail": broker_detail, "bld": broker_bld},
    ]

    out = pd.DataFrame(rows)
    out["ticker"] = TICKER
    out["from_date"] = FROM_DATE
    out["to_date"] = TO_DATE

    tried_df = pd.DataFrame(tried_info)
    if not tried_df.empty:
        tried_df = tried_df.add_prefix("probe_")
        tried_df["source"] = "probe"
        tried_df["ticker"] = TICKER
        tried_df["from_date"] = FROM_DATE
        tried_df["to_date"] = TO_DATE
        out = pd.concat([out, tried_df], ignore_index=True, sort=False)

    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    improved = False
    improve_pct = np.nan
    if pd.notna(br_ape) and pd.notna(py_ape) and py_ape != 0:
        improve_pct = (py_ape - br_ape) / py_ape * 100.0
        improved = br_ape < py_ape

    print(f"OUTPUT={OUT_CSV}")
    print(f"HTS={hts}")
    print(f"PYKRX={pykrx_val} ratio={py_ratio} ape={py_ape}")
    print(f"BROKER={broker_value} ratio={br_ratio} ape={br_ape} detail={broker_detail}")
    print(f"RATIO_IMPROVED={improved}")
    print(f"IMPROVEMENT_PCT={improve_pct}")


if __name__ == "__main__":
    main()
