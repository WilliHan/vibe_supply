from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd



def safe_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")



def main() -> None:
    parser = argparse.ArgumentParser(description="Decompose foreign APE contribution from crosscheck output")
    parser.add_argument(
        "--input",
        default="/mnt/d/DATA/VibeCoding/projects/vibe_supply/outputs/hts_vs_krx_foreign_api_crosscheck_top20.csv",
    )
    parser.add_argument(
        "--summary",
        default="/mnt/d/DATA/VibeCoding/projects/vibe_supply/outputs/hts_vs_krx_foreign_api_crosscheck_summary.csv",
    )
    parser.add_argument("--path", choices=["A", "B", "auto"], default="auto")
    parser.add_argument(
        "--output",
        default="/mnt/d/DATA/VibeCoding/projects/vibe_supply/outputs/hts_foreign_error_decomposition_top20.csv",
    )
    parser.add_argument("--small_won_threshold", type=float, default=1_000_000.0)
    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"Input not found: {in_path}")

    df = pd.read_csv(in_path)
    if df.empty:
        raise ValueError("Input dataframe is empty")

    path_sel = args.path
    if path_sel == "auto":
        summary_path = Path(args.summary)
        if summary_path.exists():
            s = pd.read_csv(summary_path)
            rec = s[s.get("recommended", 0) == 1]
            if not rec.empty:
                path_sel = str(rec.iloc[0]["path"])
            else:
                path_sel = "A"
        else:
            path_sel = "A"

    hts_col = "hts_foreign"
    krx_col = f"krx_foreign_{path_sel}"
    ratio_col = f"ratio_{path_sel}"
    sign_col = f"sign_match_{path_sel}"

    if krx_col not in df.columns:
        raise KeyError(f"Missing column: {krx_col}")

    out = df.copy()
    out["hts_foreign"] = safe_num(out[hts_col])
    out["krx_foreign"] = safe_num(out[krx_col])
    out["diff"] = out["krx_foreign"] - out["hts_foreign"]
    out["ratio"] = safe_num(out[ratio_col]) if ratio_col in out.columns else (out["krx_foreign"] / out["hts_foreign"]) 
    out["APE"] = out["diff"].abs() / out["hts_foreign"].abs().replace(0, np.nan)
    out["APE_pct"] = out["APE"] * 100.0
    out["sign_match"] = safe_num(out[sign_col]) if sign_col in out.columns else (np.sign(out["krx_foreign"]) == np.sign(out["hts_foreign"])).astype(int)

    total_ape = float(out["APE"].sum(skipna=True))
    out["mape_contribution_pct"] = out["APE"] / total_ape * 100.0 if total_ape != 0 else np.nan

    out = out.sort_values(by="APE", ascending=False).reset_index(drop=True)
    out.to_csv(args.output, index=False, encoding="utf-8-sig")

    top5 = out.head(5)
    top3 = out.head(3)
    top3_share = float(top3["mape_contribution_pct"].sum(skipna=True))

    unit_mode = str(out.get("unit_mode", pd.Series(["thousand_round"])).iloc[0])
    if unit_mode == "won":
        small_thresh = float(args.small_won_threshold)
    else:
        small_thresh = float(args.small_won_threshold) / 1000.0

    zero_or_small = out[(out["hts_foreign"].abs() == 0) | (out["hts_foreign"].abs() < small_thresh)][["ticker", "name", "hts_foreign"]]

    print(f"SELECTED_PATH={path_sel}")
    print(f"OUTPUT={args.output}")
    print(f"MAPE={float(out['APE'].mean(skipna=True) * 100.0):.6f}")
    print(f"TOP3_CONTRIBUTION_PCT={top3_share:.6f}")
    print("TOP5_APE")
    print(top5[["ticker", "name", "APE", "ratio", "mape_contribution_pct"]].to_string(index=False))
    print("SMALL_OR_ZERO_HTS")
    if zero_or_small.empty:
        print("(none)")
    else:
        print(zero_or_small.to_string(index=False))


if __name__ == "__main__":
    main()
