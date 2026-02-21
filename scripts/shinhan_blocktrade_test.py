from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests
from pykrx import stock
from pykrx.website.krx.market.ticker import get_stock_ticker_isin


TICKER = "055550"
FROM_DATE = "20250220"
TO_DATE = "20260219"

OUT_CSV = Path("/mnt/d/DATA/VibeCoding/projects/vibe_supply/outputs/shinhan_blocktrade_test.csv")

URL = "https://data.krx.co.kr/comm/bldAttendant/getJsonData.cmd"
HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Referer": "https://data.krx.co.kr/contents/MDC/MDI/outerLoader/index.cmd",
}



def to_thousand_round(won: float) -> int:
    return int(round(float(won) / 1000.0))



def load_hts_foreign_thousand_round() -> int:
    excel = Path("/mnt/d/DATA/VibeCoding/projects/sugup-cld/logs/순매수금액(250220_1y).xlsx")
    df = pd.read_excel(excel, sheet_name="HTS")
    row = df[df["종목명"].astype(str).str.strip() == "신한지주"]
    if row.empty:
        raise ValueError("신한지주 not found in HTS")
    kkrw = float(pd.to_numeric(row.iloc[0]["외인순매수"], errors="coerce"))
    return int(round(kkrw))



def pykrx_foreign_sum_thousand_round() -> int:
    df = stock.get_market_trading_value_by_date(
        fromdate=FROM_DATE,
        todate=TO_DATE,
        ticker=TICKER,
        on="순매수",
        detail=True,
    )
    if df is None or df.empty:
        raise RuntimeError("pykrx empty df")
    col = "외국인" if "외국인" in df.columns else "외국인합계"
    won = float(pd.to_numeric(df[col], errors="coerce").fillna(0).sum())
    return to_thousand_round(won)



def raw_api_fetch_foreign_sum_thousand_round(extra_params: dict[str, object] | None = None) -> tuple[int, int]:
    isin = get_stock_ticker_isin(TICKER)
    params: dict[str, object] = {
        "bld": "dbms/MDC/STAT/standard/MDCSTAT02303",
        "strtDd": FROM_DATE,
        "endDd": TO_DATE,
        "isuCd": isin,
        "inqTpCd": 2,
        "trdVolVal": 2,
        "askBid": 3,
        "detailView": 1,
    }
    if extra_params:
        params.update(extra_params)

    resp = requests.post(URL, headers=HEADERS, data=params, timeout=30)
    resp.raise_for_status()
    rows = resp.json().get("output", [])

    foreign_won = 0
    for r in rows:
        foreign_won += int(str(r.get("TRDVAL10", "0")).replace(",", "") or 0)
    return to_thousand_round(foreign_won), len(rows)



def main() -> None:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    hts = load_hts_foreign_thousand_round()
    pykrx_val = pykrx_foreign_sum_thousand_round()
    raw_regular, rows_regular = raw_api_fetch_foreign_sum_thousand_round()

    # Candidate params for block-trade inclusion probing (KRX raw API direct).
    block_candidates = [
        {"trdTpCd": "0"},
        {"trdTpCd": "1"},
        {"trdTpCd": "2"},
        {"trdTpCd": "3"},
        {"trdTpCd": "4"},
        {"blkYn": "Y"},
        {"blockYn": "Y"},
        {"offHr": "Y"},
        {"allTrd": "Y"},
    ]

    probe_rows: list[dict[str, object]] = []
    best_block = raw_regular
    best_params: dict[str, object] | None = None
    best_score = abs((raw_regular / hts) - 1.0) if hts != 0 else float("inf")

    for ex in block_candidates:
        try:
            v, row_cnt = raw_api_fetch_foreign_sum_thousand_round(ex)
            ratio = (v / hts) if hts != 0 else float("nan")
            score = abs(ratio - 1.0) if pd.notna(ratio) else float("inf")
            changed = int(v != raw_regular)

            probe_rows.append(
                {
                    "source": "krx_raw_block_candidate",
                    "extra_params": str(ex),
                    "value": v,
                    "rows": row_cnt,
                    "ratio_to_hts": ratio,
                    "ape": abs((v - hts) / hts) if hts != 0 else float("nan"),
                    "changed_vs_regular": changed,
                }
            )

            if score < best_score:
                best_score = score
                best_block = v
                best_params = ex
        except Exception as e:
            probe_rows.append(
                {
                    "source": "krx_raw_block_candidate",
                    "extra_params": str(ex),
                    "value": pd.NA,
                    "rows": pd.NA,
                    "ratio_to_hts": pd.NA,
                    "ape": pd.NA,
                    "changed_vs_regular": pd.NA,
                    "error": str(e),
                }
            )

    rows = [
        {
            "source": "hts",
            "mode": "thousand_round",
            "value": hts,
            "ratio_to_hts": 1.0,
            "ape": 0.0,
        },
        {
            "source": "pykrx",
            "mode": "detail_foreign",
            "value": pykrx_val,
            "ratio_to_hts": (pykrx_val / hts) if hts != 0 else float("nan"),
            "ape": abs((pykrx_val - hts) / hts) if hts != 0 else float("nan"),
        },
        {
            "source": "krx_raw",
            "mode": "regular",
            "value": raw_regular,
            "ratio_to_hts": (raw_regular / hts) if hts != 0 else float("nan"),
            "ape": abs((raw_regular - hts) / hts) if hts != 0 else float("nan"),
            "rows": rows_regular,
        },
        {
            "source": "krx_raw",
            "mode": "block_candidate_best",
            "value": best_block,
            "ratio_to_hts": (best_block / hts) if hts != 0 else float("nan"),
            "ape": abs((best_block - hts) / hts) if hts != 0 else float("nan"),
            "best_params": str(best_params) if best_params else "none_changed",
            "rows": rows_regular,
        },
    ]

    out = pd.concat([pd.DataFrame(rows), pd.DataFrame(probe_rows)], ignore_index=True)
    out["ticker"] = TICKER
    out["from_date"] = FROM_DATE
    out["to_date"] = TO_DATE
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    ratio_regular = (raw_regular / hts) if hts != 0 else float("nan")
    ratio_block = (best_block / hts) if hts != 0 else float("nan")
    ape_regular = abs((raw_regular - hts) / hts) if hts != 0 else float("nan")
    ape_block = abs((best_block - hts) / hts) if hts != 0 else float("nan")

    if pd.notna(ape_regular) and ape_regular != 0:
        improve_pct = (ape_regular - ape_block) / ape_regular * 100.0
    else:
        improve_pct = float("nan")

    changed_any = any((r.get("changed_vs_regular") == 1) for r in probe_rows)

    print(f"OUTPUT={OUT_CSV}")
    print(f"HTS_THOUSAND_ROUND={hts}")
    print(f"PYKRX_THOUSAND_ROUND={pykrx_val}")
    print(f"KRX_RAW_REGULAR_THOUSAND_ROUND={raw_regular}")
    print(f"KRX_RAW_BLOCK_CANDIDATE_THOUSAND_ROUND={best_block}")
    print(f"BLOCK_PARAM_CHANGED_ANY={changed_any}")
    print(f"BEST_BLOCK_PARAMS={best_params if best_params else 'none_changed'}")
    print(f"RATIO_REGULAR={ratio_regular}")
    print(f"RATIO_BLOCK={ratio_block}")
    print(f"APE_REGULAR={ape_regular}")
    print(f"APE_BLOCK={ape_block}")
    print(f"IMPROVEMENT_PCT={improve_pct}")


if __name__ == "__main__":
    main()
