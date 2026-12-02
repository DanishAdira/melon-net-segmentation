import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import curve_fit

# =============================================================================
# コマンドライン引数
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="時系列平滑化済みの生育指標CSVを読み込み、シグモイド近似で生育イベントを算出し出力する。"
                     "melon/time/Datetime/days_after_pollination以外の数値列を全て近似対象とするため、"
                     "網目以外の指標（肥大度合いなど）が列として追加されても自動的に扱える。"
    )
    parser.add_argument("--input_csv",          type=str,   required=True, help="入力CSV（複数個体が結合されていてもよい）。")
    parser.add_argument("--output_csv",         type=str,   required=True, help="出力するCSVのファイルパス。")
    parser.add_argument("--time_col",           type=str,   default="days_after_pollination",
                         help="シグモイド近似・網目発生判定に使う時間軸の列名（デフォルト: days_after_pollination）。")
    parser.add_argument("--density_threshold",  type=float, default=0.1,   help="網目発生判定: overall_density の閾値。")
    parser.add_argument("--vcomp_threshold",    type=float, default=250.0, help="網目発生判定: v_component の閾値。")
    parser.add_argument("--hcomp_threshold",    type=float, default=250.0, help="網目発生判定: h_component の閾値。")
    parser.add_argument("--use_hcomp",          action="store_true",       help="横ネット(h_component)を網目発生判定条件に含める場合に指定。")
    parser.add_argument("--saturation_ratio",   type=float, default=0.95,  help="シグモイドの最大値に対する飽和とみなす割合。")
    parser.add_argument("--exclude_cols",       type=str,   default="",
                         help="近似対象から除外する追加の列名（カンマ区切り）。")
    return parser.parse_args()

# =============================================================================
# 設定
# =============================================================================

# 個体ID・時刻・日付など、近似対象にしない列
NON_METRIC_COLS = {"melon", "time", "Datetime", "days_after_pollination", "filename", "detected"}

# =============================================================================
# シグモイド関数・フィッティング
# =============================================================================

def sigmoid(x, L, k, x0):
    z = np.clip(-k * (x - x0), -500, 500)
    return L / (1 + np.exp(z))


def fit_sigmoid(x: np.ndarray, y: np.ndarray):
    L0      = float(np.nanmax(y)) or 1.0
    k0      = 0.3
    x00     = float(np.nanmean(x))
    x_range = max(1.0, float(np.max(x) - np.min(x)))
    bounds  = (
        (0.0,  1e-6, float(np.min(x)) - 2.0 * x_range),
        (max(1.0, 10.0 * abs(L0)), 10.0, float(np.max(x)) + 2.0 * x_range),
    )
    try:
        params, _ = curve_fit(sigmoid, x, y, p0=[L0, k0, x00],
                              bounds=bounds, maxfev=20000)
        L, k, x0 = params
        y_pred = sigmoid(x, *params)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2     = 1 - ss_res / ss_tot if ss_tot > 0 else (1.0 if ss_res == 0 else 0.0)
        return round(float(L), 4), round(float(k), 4), round(float(x0), 2), round(float(r2), 4)
    except Exception:
        return None, None, None, None


def calc_saturation_x(L, k, x0, ratio: float):
    if None in (L, k, x0) or k <= 0:
        return None
    try:
        return round(float(x0) + np.log(ratio / (1.0 - ratio)) / float(k), 2)
    except Exception:
        return None


def get_xy(group: pd.DataFrame, x_col: str, y_col: str):
    if x_col not in group.columns or y_col not in group.columns:
        return None, None
    sub = group[[x_col, y_col]].dropna()
    if len(sub) < 3:
        return None, None
    x = sub[x_col].to_numpy(dtype=float)
    y = sub[y_col].to_numpy(dtype=float)
    if np.isclose(y.std(ddof=0), 0.0):
        return None, None
    return x, y

# =============================================================================
# 補助関数
# =============================================================================

def get_metric_columns(df: pd.DataFrame, time_col: str, extra_exclude: set[str]) -> list[str]:
    """近似対象の指標列を自動判定する。

    melon/time/Datetime/days_after_pollinationなどのID・時間列と、
    列名に'ratio'を含む比率系の列（vh_ratioなど、S字カーブに馴染まないため）は除外する。
    それ以外の数値列は、網目以外の指標（肥大度合いなど）が追加された場合でも自動的に近似対象となる。
    """
    exclude = NON_METRIC_COLS | {time_col} | extra_exclude
    return [
        c for c in df.columns
        if c not in exclude
        and pd.api.types.is_numeric_dtype(df[c])
        and "ratio" not in c.lower()
    ]


def mesh_onset(group: pd.DataFrame, x_col: str, density_thr: float,
               vcomp_thr: float, hcomp_thr: float, use_hcomp: bool):
    conditions = [("overall_density", density_thr), ("v_component", vcomp_thr)]
    if use_hcomp:
        conditions.append(("h_component", hcomp_thr))
    onset_vals = []
    for val_col, thr in conditions:
        if val_col not in group.columns:
            continue
        sub = group[[x_col, val_col]].dropna().sort_values(x_col)
        hit = sub.loc[sub[val_col] > thr, x_col]
        if not hit.empty:
            onset_vals.append(hit.iloc[0])
    if not onset_vals:
        return None
    val = min(onset_vals)
    return int(val) if x_col == "days_after_pollination" else round(float(val), 2)


def extract_start_month(group: pd.DataFrame):
    if "Datetime" not in group.columns:
        return None
    dts = (group["Datetime"].astype(str).str.strip()
           .str.replace(r"\.0$", "", regex=True).dropna())
    dts = dts[dts.str.match(r"^\d{8}$")]
    return dts.min()[4:6] if not dts.empty else None


def extract_start_date(group: pd.DataFrame):
    if "Datetime" not in group.columns:
        return None
    dts = (group["Datetime"].astype(str).str.strip()
           .str.replace(r"\.0$", "", regex=True).dropna())
    dts = dts[dts.str.match(r"^\d{8}$")]
    return dts.min() if not dts.empty else None


def extract_start_days(group: pd.DataFrame):
    if "days_after_pollination" not in group.columns:
        return None
    days = pd.to_numeric(group["days_after_pollination"], errors="coerce").dropna()
    return int(days.min()) if not days.empty else None


def extract_end_days(group: pd.DataFrame):
    if "days_after_pollination" not in group.columns:
        return None
    days = pd.to_numeric(group["days_after_pollination"], errors="coerce").dropna()
    return int(days.max()) if not days.empty else None


def main():
    args = parse_args()
    extra_exclude = {c.strip() for c in args.exclude_cols.split(",") if c.strip()}

    # =============================================================================
    # 読み込み
    # =============================================================================

    df = pd.read_csv(args.input_csv, dtype={"melon": str})

    if "melon" not in df.columns:
        print("[ERROR] 入力CSVに melon 列が存在しません。")
        return
    if args.time_col not in df.columns:
        print(f"[ERROR] --time_col={args.time_col} を指定しましたが、その列が入力CSVに見つかりません。")
        return

    if "days_after_pollination" in df.columns:
        df["days_after_pollination"] = pd.to_numeric(df["days_after_pollination"], errors="coerce")
    df[args.time_col] = pd.to_numeric(df[args.time_col], errors="coerce")

    metric_cols = get_metric_columns(df, args.time_col, extra_exclude)
    if not metric_cols:
        print("[ERROR] 近似対象となる数値列が見つかりませんでした。")
        return

    for col in metric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    print(f"読み込み完了: {len(df)}行  個体数: {df['melon'].nunique()}")
    print(f"時間軸: {args.time_col}")
    print(f"近似対象の指標列: {metric_cols}")

    # =============================================================================
    # 個体ごとにシグモイド近似
    # =============================================================================

    records = []

    for melon_id, group in df.groupby("melon", sort=True):
        group = group.dropna(subset=[args.time_col]).sort_values(args.time_col).reset_index(drop=True)
        if group.empty:
            continue
        print(f"処理中: melon={melon_id}  ({len(group)}行)")

        row = {
            "melon":       melon_id,
            "start_month": extract_start_month(group),
            "start_date":  extract_start_date(group),
            "start_days":  extract_start_days(group),
            "end_days":    extract_end_days(group),
        }

        # ── 網目発生（posting）
        row[f"posting_{args.time_col}"] = mesh_onset(
            group, args.time_col,
            args.density_threshold, args.vcomp_threshold,
            args.hcomp_threshold,   args.use_hcomp,
        )

        # ── 各指標のシグモイド近似
        for metric in metric_cols:
            x, y = get_xy(group, args.time_col, metric)

            if x is not None:
                L, k, x0, r2 = fit_sigmoid(x, y)
            else:
                L, k, x0, r2 = None, None, None, None

            row[f"L_{metric}"]  = L
            row[f"k_{metric}"]  = k
            row[f"x0_{metric}"] = x0
            row[f"r2_{metric}"] = r2
            row[f"saturation_{args.time_col}_{metric}"] = calc_saturation_x(L, k, x0, args.saturation_ratio)

        records.append(row)

    if not records:
        print("有効な結果がありませんでした。")
        return

    # =============================================================================
    # 列順の構築
    # =============================================================================

    base_cols = ["melon", "start_month", "start_date", "start_days", "end_days",
                 f"posting_{args.time_col}"]
    metric_col_blocks = []
    for metric in metric_cols:
        metric_col_blocks += [
            f"L_{metric}", f"k_{metric}", f"x0_{metric}", f"r2_{metric}",
            f"saturation_{args.time_col}_{metric}",
        ]

    all_cols  = base_cols + metric_col_blocks
    all_cols  = [c for c in all_cols if any(c in r for r in records)]
    result_df = pd.DataFrame(records, columns=all_cols)

    # =============================================================================
    # 出力
    # =============================================================================

    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(args.output_csv, index=False)
    print(f"\n保存完了: {args.output_csv}")
    print(f"個体数: {len(result_df)}")
    print(result_df.to_string(index=False))


if __name__ == "__main__":
    main()
