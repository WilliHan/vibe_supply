from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from pykrx import stock


FOREIGN_CANDIDATES = ["외국인", "외국인합계"]
FOREIGN_EXTRA_CANDIDATES = ["기타외국인"]
PENSION_CANDIDATES = ["연기금", "연기금등", "연기금 등"]
FOREIGN_RELATED_KEYWORDS = ["외국인", "기타외국인", "등록외국인", "외국계", "Other Foreign", "Foreign"]

INSTITUTION_MEMBERS_EX_PENSION = [
    "금융투자",
    "보험",
    "투신",
    "사모",
    "은행",
    "기타금융",
]

MANUAL_NAME_TO_TICKER = {
    "SK": "034730",
    "S-Oil": "010950",
    "SOIL": "010950",
    "에스오일": "010950",
    "리가켐바이오": "141080",
}

FOREIGN_MODES = ("foreign_only", "foreign_plus_other")
UNIT_MODES = ("won", "thousand_floor", "thousand_round")



def normalize_name(name: str) -> str:
    text = str(name).strip().upper()
    return text.replace(" ", "")



def pick_col(df: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None



def available_cols(df: pd.DataFrame, names: Iterable[str]) -> list[str]:
    return [c for c in names if c in df.columns]



def safe_number(value: object) -> float:
    if pd.isna(value):
        return 0.0
    try:
        return float(value)
    except Exception:
        return 0.0



def load_hts_top20(excel_path: Path, sheet_name: str = "HTS", top_n: int = 20) -> pd.DataFrame:
    df = pd.read_excel(excel_path, sheet_name=sheet_name)
    required = ["종목명", "외인순매수", "기관순매수", "동시순매수"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df[required].copy()
    out = out.dropna(subset=["종목명"]).head(top_n).copy()
    out["종목명"] = out["종목명"].astype(str).str.strip()
    return out



def build_name_to_ticker_map(asof_yyyymmdd: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    all_tickers: list[str] = []

    for market in ("KOSPI", "KOSDAQ", "KONEX"):
        all_tickers.extend(stock.get_market_ticker_list(date=asof_yyyymmdd, market=market))

    for ticker in all_tickers:
        name = stock.get_market_ticker_name(ticker)
        if not name:
            continue
        mapping.setdefault(normalize_name(name), ticker)

    for name, ticker in MANUAL_NAME_TO_TICKER.items():
        mapping[normalize_name(name)] = ticker

    return mapping



def map_names_to_tickers(hts_df: pd.DataFrame, name_to_ticker: dict[str, str]) -> pd.DataFrame:
    rows = []
    for _, row in hts_df.iterrows():
        name = str(row["종목명"]).strip()
        ticker = name_to_ticker.get(normalize_name(name))
        rows.append(
            {
                "종목명": name,
                "ticker": ticker,
                "외인순매수": safe_number(row["외인순매수"]),
                "기관순매수": safe_number(row["기관순매수"]),
                "동시순매수": safe_number(row["동시순매수"]),
            }
        )

    out = pd.DataFrame(rows)
    unresolved = out[out["ticker"].isna()]
    if not unresolved.empty:
        names = ", ".join(unresolved["종목명"].tolist())
        raise ValueError(f"Unresolved tickers: {names}")

    out["ticker"] = out["ticker"].astype(str).str.zfill(6)
    return out



def _session_split_supported(columns: list[str]) -> bool:
    session_keywords = ("시간외", "장전", "장후", "단일가", "블록", "대량")
    return any(any(k in c for k in session_keywords) for c in columns)



def infer_session_type(include_afterhours: bool, session_split_supported: bool) -> str:
    if include_afterhours and session_split_supported:
        return "regular_plus_afterhours"
    if include_afterhours and not session_split_supported:
        return "regular_plus_afterhours_requested_not_supported"
    return "regular_only"



def convert_won_value(value_won: float, unit_mode: str) -> float:
    if pd.isna(value_won):
        return float("nan")
    v = float(value_won)
    if unit_mode == "won":
        return v
    if unit_mode == "thousand_floor":
        return float(math.floor(v / 1000.0))
    if unit_mode == "thousand_round":
        return float(int(round(v / 1000.0)))
    raise ValueError(f"Unknown unit_mode: {unit_mode}")



def convert_won_series(series: pd.Series, unit_mode: str) -> pd.Series:
    # Policy: convert after period aggregation (누적 후 변환)
    return series.apply(lambda x: convert_won_value(x, unit_mode))



def sign_match_rate(a: pd.Series, b: pd.Series) -> float:
    aa = pd.to_numeric(a, errors="coerce")
    bb = pd.to_numeric(b, errors="coerce")
    mask = aa.notna() & bb.notna()
    if mask.sum() == 0:
        return float("nan")
    return float((np.sign(aa[mask]) == np.sign(bb[mask])).mean() * 100.0)



def compute_metric_bundle(
    hts_cmp: pd.Series,
    model_cmp: pd.Series,
    hts_won_for_eps: pd.Series,
    mape_eps_won: float,
    prefix: str,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    hts_num = pd.to_numeric(hts_cmp, errors="coerce")
    model_num = pd.to_numeric(model_cmp, errors="coerce")

    abs_err = (model_num - hts_num).abs()
    pct_err = abs_err / hts_num.abs().replace(0, pd.NA) * 100
    ape = abs_err / hts_num.abs().replace(0, pd.NA)

    small_mask = pd.to_numeric(hts_won_for_eps, errors="coerce").abs() < float(mape_eps_won)

    mape = float(ape.mean(skipna=True) * 100) if ape.notna().any() else float("nan")
    valid_excl = (~small_mask) & ape.notna()
    mape_excl = float(ape[valid_excl].mean() * 100) if valid_excl.any() else float("nan")
    excluded_count = int((small_mask & ape.notna()).sum())

    mae = float(abs_err.mean(skipna=True)) if abs_err.notna().any() else float("nan")
    sign_rate = sign_match_rate(hts_num, model_num)

    detail = pd.DataFrame(
        {
            f"{prefix}_abs_err": abs_err,
            f"{prefix}_pct_err": pct_err,
            f"{prefix}_ape": ape,
            f"{prefix}_excluded_small_denom": small_mask.astype(int),
        }
    )
    summary = {
        f"{prefix}_mape": mape,
        f"{prefix}_mape_excl_small_denom": mape_excl,
        f"{prefix}_mae": mae,
        f"{prefix}_sign_match_rate": sign_rate,
        f"{prefix}_excluded_count": excluded_count,
    }
    return detail, summary



def find_foreign_related_labels(labels: Iterable[str]) -> list[str]:
    out: list[str] = []
    for label in labels:
        text = str(label)
        if any(k.lower() in text.lower() for k in FOREIGN_RELATED_KEYWORDS):
            out.append(text)
    return out



def _get_investor_period_df(from_date: str, to_date: str, ticker: str) -> pd.DataFrame:
    # Some pykrx versions do not support on= for this API. Fallback safely.
    try:
        df = stock.get_market_trading_value_by_investor(
            fromdate=from_date,
            todate=to_date,
            ticker=ticker,
            on="순매수",
            etf=False,
        )
    except TypeError:
        df = stock.get_market_trading_value_by_investor(
            fromdate=from_date,
            todate=to_date,
            ticker=ticker,
            etf=False,
        )
    return df



def fetch_yearly_netbuy_by_ticker(
    ticker: str,
    from_date: str,
    to_date: str,
    include_afterhours: bool,
) -> dict[str, float | str | bool | None]:
    daily = stock.get_market_trading_value_by_date(
        fromdate=from_date,
        todate=to_date,
        ticker=ticker,
        on="순매수",
        detail=True,
    )
    if daily is None or daily.empty:
        raise RuntimeError(f"Empty trading value frame: {ticker}")

    cols = list(daily.columns)
    session_split_supported = _session_split_supported(cols)

    foreign_col = pick_col(daily, FOREIGN_CANDIDATES)
    foreign_extra_col = pick_col(daily, FOREIGN_EXTRA_CANDIDATES)
    if foreign_col is None:
        raise KeyError(f"Missing foreign column for {ticker}. columns={cols}")

    inst_b_cols = available_cols(daily, INSTITUTION_MEMBERS_EX_PENSION)
    if not inst_b_cols:
        raise KeyError(f"Missing institution member columns for {ticker}. columns={cols}")

    foreign_only_won = float(pd.to_numeric(daily[foreign_col], errors="coerce").fillna(0).sum())

    foreign_plus_won: float | None = None
    if foreign_extra_col is not None:
        foreign_extra_won = float(pd.to_numeric(daily[foreign_extra_col], errors="coerce").fillna(0).sum())
        foreign_plus_won = float(foreign_only_won + foreign_extra_won)

    inst_b_won = float(daily[inst_b_cols].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1).sum())

    return {
        "foreign_only_won": foreign_only_won,
        "foreign_plus_won": foreign_plus_won,
        "inst_b_won": inst_b_won,
        "foreign_col": foreign_col,
        "foreign_extra_col": foreign_extra_col or "",
        "inst_b_cols": ",".join(inst_b_cols),
        "include_afterhours_requested": bool(include_afterhours),
        "session_split_supported": bool(session_split_supported),
        "available_columns": "|".join(cols),
    }



def resolve_input_path(input_arg: str) -> Path:
    p = Path(input_arg)
    if p.exists():
        return p
    fallback = Path("/mnt/d/DATA/VibeCoding/projects/sugup-cld/logs/순매수금액(250220_1y).xlsx")
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"Input not found: {input_arg}")



def _median_abs_log10_ratio(ratio_series: pd.Series) -> float:
    s = pd.to_numeric(ratio_series, errors="coerce")
    s = s.replace([np.inf, -np.inf], np.nan).dropna()
    s = s[s != 0]
    if s.empty:
        return float("nan")
    return float(np.median(np.abs(np.log10(np.abs(s)))))



def run_foreign_api_crosscheck(
    *,
    mapped: pd.DataFrame,
    from_date: str,
    to_date: str,
    unit_mode: str,
    output_dir: Path,
) -> None:
    detail_rows: list[dict[str, object]] = []

    for _, row in mapped.iterrows():
        ticker = str(row["ticker"])
        name = str(row["종목명"])
        hts_foreign_kkrw = safe_number(row["외인순매수"])
        hts_foreign_won = hts_foreign_kkrw * 1000.0

        # Path A: by-date detail, sum all foreign-related columns.
        daily = stock.get_market_trading_value_by_date(
            fromdate=from_date,
            todate=to_date,
            ticker=ticker,
            on="순매수",
            detail=True,
        )
        if daily is None or daily.empty:
            raise RuntimeError(f"Empty trading value frame for crosscheck A: {ticker}")

        foreign_cols_a = find_foreign_related_labels(list(daily.columns))
        if foreign_cols_a:
            krx_foreign_a_won = float(daily[foreign_cols_a].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1).sum())
            foreign_a_reason = "ok"
        else:
            krx_foreign_a_won = float("nan")
            foreign_a_reason = "no_foreign_related_columns_in_by_date_detail"

        # Path B: by-investor period aggregate.
        inv = _get_investor_period_df(from_date=from_date, to_date=to_date, ticker=ticker)
        if inv is None or inv.empty:
            raise RuntimeError(f"Empty trading value frame for crosscheck B: {ticker}")

        foreign_labels_b = find_foreign_related_labels(list(inv.index))
        if foreign_labels_b and "순매수" in inv.columns:
            krx_foreign_b_won = float(pd.to_numeric(inv.loc[foreign_labels_b, "순매수"], errors="coerce").fillna(0).sum())
            foreign_b_reason = "ok"
        elif foreign_labels_b and inv.shape[1] == 1:
            only_col = inv.columns[0]
            krx_foreign_b_won = float(pd.to_numeric(inv.loc[foreign_labels_b, only_col], errors="coerce").fillna(0).sum())
            foreign_b_reason = f"single_value_col:{only_col}"
        else:
            krx_foreign_b_won = float("nan")
            foreign_b_reason = "no_foreign_related_rows_in_by_investor"

        hts_cmp = convert_won_value(hts_foreign_won, unit_mode)
        a_cmp = convert_won_value(krx_foreign_a_won, unit_mode) if pd.notna(krx_foreign_a_won) else float("nan")
        b_cmp = convert_won_value(krx_foreign_b_won, unit_mode) if pd.notna(krx_foreign_b_won) else float("nan")

        ratio_a = (a_cmp / hts_cmp) if (pd.notna(a_cmp) and pd.notna(hts_cmp) and hts_cmp != 0) else float("nan")
        ratio_b = (b_cmp / hts_cmp) if (pd.notna(b_cmp) and pd.notna(hts_cmp) and hts_cmp != 0) else float("nan")

        sign_match_a = int(np.sign(a_cmp) == np.sign(hts_cmp)) if (pd.notna(a_cmp) and pd.notna(hts_cmp)) else np.nan
        sign_match_b = int(np.sign(b_cmp) == np.sign(hts_cmp)) if (pd.notna(b_cmp) and pd.notna(hts_cmp)) else np.nan

        detail_rows.append(
            {
                "ticker": ticker,
                "name": name,
                "unit_mode": unit_mode,
                "hts_foreign": hts_cmp,
                "krx_foreign_A": a_cmp,
                "krx_foreign_B": b_cmp,
                "ratio_A": ratio_a,
                "ratio_B": ratio_b,
                "sign_match_A": sign_match_a,
                "sign_match_B": sign_match_b,
                "foreign_cols_A": "|".join(foreign_cols_a),
                "foreign_rows_B": "|".join(foreign_labels_b),
                "foreign_cols_A_found": len(foreign_cols_a),
                "foreign_rows_B_found": len(foreign_labels_b),
                "foreign_A_reason": foreign_a_reason,
                "foreign_B_reason": foreign_b_reason,
                "krx_a_minus_b": (a_cmp - b_cmp) if (pd.notna(a_cmp) and pd.notna(b_cmp)) else float("nan"),
                "krx_a_div_b": (a_cmp / b_cmp) if (pd.notna(a_cmp) and pd.notna(b_cmp) and b_cmp != 0) else float("nan"),
            }
        )

    detail_df = pd.DataFrame(detail_rows)

    compare_csv = output_dir / "hts_vs_krx_foreign_api_crosscheck_top20.csv"
    summary_csv = output_dir / "hts_vs_krx_foreign_api_crosscheck_summary.csv"
    detail_df.to_csv(compare_csv, index=False, encoding="utf-8-sig")

    # Path-level summary metrics.
    def _path_summary(path: str) -> dict[str, object]:
        ratio_col = f"ratio_{path}"
        sign_col = f"sign_match_{path}"
        model_col = f"krx_foreign_{path}"

        valid_ratio = pd.to_numeric(detail_df[ratio_col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        q1 = float(valid_ratio.quantile(0.25)) if not valid_ratio.empty else float("nan")
        med = float(valid_ratio.median()) if not valid_ratio.empty else float("nan")
        q3 = float(valid_ratio.quantile(0.75)) if not valid_ratio.empty else float("nan")

        sign_rate = float(pd.to_numeric(detail_df[sign_col], errors="coerce").mean(skipna=True) * 100.0)

        hts = pd.to_numeric(detail_df["hts_foreign"], errors="coerce")
        model = pd.to_numeric(detail_df[model_col], errors="coerce")
        mae = float((model - hts).abs().mean(skipna=True))

        med_abs_log10 = _median_abs_log10_ratio(valid_ratio)

        return {
            "path": path,
            "sign_match_rate": sign_rate,
            "median_ratio": med,
            "ratio_q1": q1,
            "ratio_q3": q3,
            "median_abs_log10_ratio": med_abs_log10,
            "mae": mae,
        }

    summary_a = _path_summary("A")
    summary_b = _path_summary("B")
    summary_df = pd.DataFrame([summary_a, summary_b])

    rank = summary_df.sort_values(
        by=["sign_match_rate", "median_abs_log10_ratio", "mae"],
        ascending=[False, True, True],
    ).reset_index(drop=True)
    recommended = str(rank.loc[0, "path"])

    summary_df["recommended"] = summary_df["path"].apply(lambda p: 1 if p == recommended else 0)
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    best = rank.iloc[0]
    print(f"CROSSCHECK_RECOMMENDED_PATH={recommended}")
    print(f"CROSSCHECK_SIGN_MATCH_RATE={float(best['sign_match_rate']):.6f}")
    print(f"CROSSCHECK_MEDIAN_RATIO={float(best['median_ratio']):.6f}")
    print(f"CROSSCHECK_MAE={float(best['mae']):.6f}")
    print(f"WROTE={compare_csv}")
    print(f"WROTE={summary_csv}")



def run_standard_experiment(args: argparse.Namespace, mapped: pd.DataFrame, output_dir: Path) -> None:
    rows: list[dict[str, object]] = []
    colmeta_rows: list[dict[str, object]] = []
    session_supported_all = True

    for _, row in mapped.iterrows():
        ticker = str(row["ticker"])
        stats = fetch_yearly_netbuy_by_ticker(ticker, args.from_date, args.to_date, args.include_afterhours)
        session_supported_all = session_supported_all and bool(stats["session_split_supported"])

        colmeta_rows.append(
            {
                "ticker": ticker,
                "name": row["종목명"],
                "foreign_col": stats["foreign_col"],
                "foreign_extra_col": stats["foreign_extra_col"],
                "inst_b_cols": stats["inst_b_cols"],
                "session_split_supported": stats["session_split_supported"],
            }
        )

        rows.append(
            {
                "ticker": ticker,
                "name": row["종목명"],
                "hts_foreign_kkrw": safe_number(row["외인순매수"]),
                "hts_inst_kkrw": safe_number(row["기관순매수"]),
                "hts_sum_kkrw": safe_number(row["동시순매수"]),
                "hts_foreign_won": safe_number(row["외인순매수"]) * 1000.0,
                "hts_inst_won": safe_number(row["기관순매수"]) * 1000.0,
                "hts_sum_won": safe_number(row["동시순매수"]) * 1000.0,
                "krx_foreign_only_won": stats["foreign_only_won"],
                "krx_foreign_plus_won": stats["foreign_plus_won"],
                "krx_inst_b_won": stats["inst_b_won"],
            }
        )

    out_df = pd.DataFrame(rows)

    foreign_mode_supported = True
    if args.foreign_mode == "foreign_plus_other" and out_df["krx_foreign_plus_won"].isna().any():
        foreign_mode_supported = False
        print("[WARN] foreign_plus_other requested but '기타외국인' missing. Marking metrics as NA.")

    if args.foreign_mode == "foreign_only":
        krx_foreign_won = pd.to_numeric(out_df["krx_foreign_only_won"], errors="coerce")
    else:
        krx_foreign_won = pd.to_numeric(out_df["krx_foreign_plus_won"], errors="coerce")

    krx_inst_won = pd.to_numeric(out_df["krx_inst_b_won"], errors="coerce")
    krx_sum_won = krx_foreign_won + krx_inst_won

    out_df["krx_foreign_won_selected"] = krx_foreign_won
    out_df["krx_inst_won_selected"] = krx_inst_won
    out_df["krx_sum_won_selected"] = krx_sum_won

    hts_foreign_cmp = convert_won_series(out_df["hts_foreign_won"], args.unit_mode)
    hts_inst_cmp = convert_won_series(out_df["hts_inst_won"], args.unit_mode)
    hts_sum_cmp = convert_won_series(out_df["hts_sum_won"], args.unit_mode)

    krx_foreign_cmp = convert_won_series(out_df["krx_foreign_won_selected"], args.unit_mode)
    krx_inst_cmp = convert_won_series(out_df["krx_inst_won_selected"], args.unit_mode)
    krx_sum_cmp = convert_won_series(out_df["krx_sum_won_selected"], args.unit_mode)

    out_df["hts_foreign_cmp"] = hts_foreign_cmp
    out_df["hts_inst_cmp"] = hts_inst_cmp
    out_df["hts_sum_cmp"] = hts_sum_cmp
    out_df["krx_foreign_cmp"] = krx_foreign_cmp
    out_df["krx_inst_cmp"] = krx_inst_cmp
    out_df["krx_sum_cmp"] = krx_sum_cmp

    session_type = infer_session_type(args.include_afterhours, session_supported_all)

    compare_csv = output_dir / (
        f"hts_vs_krx_netbuy_compare_top20_{session_type}_{args.foreign_mode}_{args.unit_mode}.csv"
    )
    mapping_csv = output_dir / "hts_top20_ticker_mapping.csv"
    colmeta_csv = output_dir / (
        f"pykrx_investor_columns_by_ticker_{session_type}_{args.foreign_mode}_{args.unit_mode}.csv"
    )
    summary_csv = output_dir / "hts_vs_krx_mape_foreign_unit_grid.csv"

    if foreign_mode_supported:
        foreign_detail, foreign_summary = compute_metric_bundle(
            hts_cmp=out_df["hts_foreign_cmp"],
            model_cmp=out_df["krx_foreign_cmp"],
            hts_won_for_eps=out_df["hts_foreign_won"],
            mape_eps_won=args.mape_eps,
            prefix="foreign",
        )
        inst_detail, inst_summary = compute_metric_bundle(
            hts_cmp=out_df["hts_inst_cmp"],
            model_cmp=out_df["krx_inst_cmp"],
            hts_won_for_eps=out_df["hts_inst_won"],
            mape_eps_won=args.mape_eps,
            prefix="inst",
        )
        sum_detail, sum_summary = compute_metric_bundle(
            hts_cmp=out_df["hts_sum_cmp"],
            model_cmp=out_df["krx_sum_cmp"],
            hts_won_for_eps=out_df["hts_sum_won"],
            mape_eps_won=args.mape_eps,
            prefix="sum",
        )

        out_df = pd.concat([out_df, foreign_detail, inst_detail, sum_detail], axis=1)

        summary_row = {
            "session_type": session_type,
            "include_afterhours_requested": bool(args.include_afterhours),
            "session_split_supported": bool(session_supported_all),
            "foreign_mode": args.foreign_mode,
            "unit_mode": args.unit_mode,
            "mape_eps": float(args.mape_eps),
            **foreign_summary,
            **inst_summary,
            **sum_summary,
        }
    else:
        for p in ("foreign", "inst", "sum"):
            out_df[f"{p}_abs_err"] = np.nan
            out_df[f"{p}_pct_err"] = np.nan
            out_df[f"{p}_ape"] = np.nan
            out_df[f"{p}_excluded_small_denom"] = np.nan

        summary_row = {
            "session_type": session_type,
            "include_afterhours_requested": bool(args.include_afterhours),
            "session_split_supported": bool(session_supported_all),
            "foreign_mode": args.foreign_mode,
            "unit_mode": args.unit_mode,
            "mape_eps": float(args.mape_eps),
            "foreign_mape": np.nan,
            "foreign_mape_excl_small_denom": np.nan,
            "foreign_mae": np.nan,
            "foreign_sign_match_rate": np.nan,
            "foreign_excluded_count": np.nan,
            "inst_mape": np.nan,
            "inst_mape_excl_small_denom": np.nan,
            "inst_mae": np.nan,
            "inst_sign_match_rate": np.nan,
            "inst_excluded_count": np.nan,
            "sum_mape": np.nan,
            "sum_mape_excl_small_denom": np.nan,
            "sum_mae": np.nan,
            "sum_sign_match_rate": np.nan,
            "sum_excluded_count": np.nan,
        }

    out_df["session_type"] = session_type
    out_df["foreign_mode"] = args.foreign_mode
    out_df["unit_mode"] = args.unit_mode
    out_df["mape_eps"] = float(args.mape_eps)
    out_df.to_csv(compare_csv, index=False, encoding="utf-8-sig")

    mapped[["종목명", "ticker", "외인순매수", "기관순매수", "동시순매수"]].to_csv(
        mapping_csv, index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(colmeta_rows).to_csv(colmeta_csv, index=False, encoding="utf-8-sig")

    new_row_df = pd.DataFrame([summary_row])
    if summary_csv.exists():
        prev = pd.read_csv(summary_csv)
        key_cols = ["session_type", "include_afterhours_requested", "foreign_mode", "unit_mode", "mape_eps"]
        for c in key_cols:
            if c not in prev.columns:
                prev[c] = np.nan
        mask = pd.Series([True] * len(prev))
        for c in key_cols:
            mask &= prev[c].astype(str) == str(summary_row[c])
        prev = prev[~mask]
        summary_out = pd.concat([prev, new_row_df], ignore_index=True)
    else:
        summary_out = new_row_df
    summary_out.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    print(f"INPUT={resolve_input_path(args.input)}")
    print(f"TOP_N={args.top_n} PERIOD={args.from_date}~{args.to_date}")
    print(f"SESSION_TYPE={session_type}")
    print(f"AFTERHOURS_REQUESTED={bool(args.include_afterhours)}")
    print(f"SESSION_SPLIT_SUPPORTED={bool(session_supported_all)}")
    print(f"FOREIGN_MODE={args.foreign_mode}")
    print(f"UNIT_MODE={args.unit_mode}")
    print(f"MAPE_EPS_WON={float(args.mape_eps)}")
    print(f"FOREIGN_MAPE={summary_row['foreign_mape']}")
    print(f"FOREIGN_MAPE_EXCL={summary_row['foreign_mape_excl_small_denom']}")
    print(f"FOREIGN_MAE={summary_row['foreign_mae']}")
    print(f"FOREIGN_SIGN_MATCH={summary_row['foreign_sign_match_rate']}")
    print(f"FOREIGN_EXCLUDED_COUNT={summary_row['foreign_excluded_count']}")
    print(f"WROTE={compare_csv}")
    print(f"WROTE={summary_csv}")
    print(f"WROTE={mapping_csv}")
    print(f"WROTE={colmeta_csv}")



def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce HTS 1Y net buy amounts with pykrx")
    parser.add_argument("--input", default="/mnt/data/순매수금액(250220_1y).xlsx")
    parser.add_argument("--sheet", default="HTS")
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--from-date", default="20250220")
    parser.add_argument("--to-date", default="20260219")
    parser.add_argument("--asof", default="20260219")
    parser.add_argument("--output-dir", default="/mnt/d/DATA/VibeCoding/projects/vibe_supply/outputs")
    parser.add_argument("--include_afterhours", action="store_true")
    parser.add_argument("--foreign_mode", choices=FOREIGN_MODES, default="foreign_only")
    parser.add_argument("--unit_mode", choices=UNIT_MODES, default="thousand_round")
    parser.add_argument("--mape_eps", type=float, default=1_000_000.0)
    parser.add_argument("--run_foreign_api_crosscheck", action="store_true")
    args = parser.parse_args()

    input_path = resolve_input_path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    hts_top20 = load_hts_top20(input_path, sheet_name=args.sheet, top_n=args.top_n)
    name_to_ticker = build_name_to_ticker_map(args.asof)
    mapped = map_names_to_tickers(hts_top20, name_to_ticker)

    if args.run_foreign_api_crosscheck:
        run_foreign_api_crosscheck(
            mapped=mapped,
            from_date=args.from_date,
            to_date=args.to_date,
            unit_mode=args.unit_mode,
            output_dir=output_dir,
        )
        return

    run_standard_experiment(args, mapped, output_dir)


if __name__ == "__main__":
    main()
