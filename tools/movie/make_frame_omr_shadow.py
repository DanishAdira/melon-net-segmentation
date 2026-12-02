import argparse
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import japanize_matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from tqdm import tqdm

# =============================================================================
# 設定
# =============================================================================

X_AXIS_COLUMNS = {
    "days":             "days_after_pollination",
    "ect":              "effective_cumulative_temperature",
    "ect_from_posting": "effective_cumulative_temperature_from_posting",
}
X_AXIS_LABELS = {
    "days":             "交配後日数",
    "ect":              "有効積算温度（℃・日、計測開始起点）",
    "ect_from_posting": "有効積算温度（℃・日、網目発生日起点）",
}

DEFAULT_METRICS = ["overall_density,branch_points", "v_component+h_component"]

_PALETTE = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown", "tab:cyan", "tab:pink"]

TIME_FORMAT = "%Y%m%d-%H%M"
TIME_AXIS_LABEL = "日時"
IMAGE_EXT = ".png"
MASK_PREFIX = "pr_"

# =============================================================================
# コマンドライン引数
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="生育指標CSV（time列に撮影時刻 YYYYMMDD-HHMM、source_file列にマスク相対パスを持つ時刻粒度データ）と、"
                     "影除去済み画像・マスク画像フォルダから可視化フレームを生成する（左上=影除去画像版）。"
                     "影除去画像は source_file 列から導出する: 日付サブフォルダ（{shadow_dir}/{date}*/）を"
                     "glob検索し、ファイル名はベースから 'pr_' を除いて .png を付ける"
                     "（例: source_file='20260815/pr_R_0060' → {shadow_dir}/20260815_s1-g10/R_0060.png）。"
                     "マスク画像は source_file 列を直接パスとして解決する"
                     "（{mask_dir}/{source_file}.png、例: {mask_dir}/20260815/pr_R_0060.png）。"
                     "グラフのX軸は日時（time列）そのものを使用し、"
                     "--x_axis で選んだ指標はX軸の下に補助軸として表示する。"
    )
    parser.add_argument("--csv_path",  type=str, required=True, help="生育指標CSVのパス")
    parser.add_argument("--shadow_dir", type=str, required=True,
                         help="影除去画像のベースディレクトリ。配下に 'YYYYMMDD*'（例: 20260815_s1-g10）"
                              "サブフォルダがあり、その中に R_NNNN.png が入っている構成を想定"
                              "（例: /home/hidayat/omriid/videos/proposal/_pinode45_HDR1）")
    parser.add_argument("--mask_dir",  type=str, required=True,
                         help="マスク画像のベースディレクトリ。source_file列の相対パスがこの直下に展開されている想定"
                              "（例: /home/hidayat/omriid/videos/proposal/_pinode45_HDR1/_result_omr）")
    parser.add_argument("--output_dir", type=str, required=True, help="出力フレームの保存先ディレクトリ")
    parser.add_argument("--melon_id",  type=str, default=None,
                         help="対象個体ID。CSVに複数個体が含まれる場合は指定必須。")
    parser.add_argument("--start_time", type=str, default=None,
                         help="フレーム生成対象期間の開始日時 (YYYYMMDD-HHMM)。省略時は制限なし。")
    parser.add_argument("--end_time", type=str, default=None,
                         help="フレーム生成対象期間の終了日時 (YYYYMMDD-HHMM)。省略時は制限なし。")
    parser.add_argument(
        "--x_axis", type=str, default="days", choices=list(X_AXIS_COLUMNS.keys()),
        help="X軸（日時）の下に補助軸として表示する指標。days=交配後日数 / "
             "ect=有効積算温度(計測開始起点) / ect_from_posting=有効積算温度(網目発生日起点)。既定: days"
    )
    parser.add_argument(
        "--metrics", type=str, nargs="+", default=None,
        help=(
            "グラフの各段に表示する指標を、段の数だけ指定する（1引数=1段、段数は可変）。"
            "各引数の書式: "
            "'col' で1指標のみ表示。 "
            "'colA,colB' で2指標をスケール別（左右に別々の目盛りを持つtwin軸）として重ねる。 "
            "'colA+colB' で2指標をスケール共通（1つの軸・1組の目盛りのみ）として重ねる"
            "（例: v_component と h_component はスケールが同じなので colA+colB を使う）。"
            f" 未指定時のデフォルト: {DEFAULT_METRICS}"
        )
    )
    return parser.parse_args()

# =============================================================================
# 指標指定のパース
# =============================================================================

def parse_metric_spec(spec: str):
    """
    'col' / 'colA,colB' / 'colA+colB' をパースし (mode, [col, ...]) を返す。
    mode: 'single'（1指標） | 'twin'（左右別軸） | 'shared'（単一軸に重ね書き）
    """
    if "+" in spec:
        cols = [c.strip() for c in spec.split("+") if c.strip()]
        return "shared", cols
    if "," in spec:
        cols = [c.strip() for c in spec.split(",") if c.strip()]
        if len(cols) > 2:
            print(f"[WARN] twin軸指定は最大2指標までです。先頭2つのみ使用します: {spec}")
            cols = cols[:2]
        return "twin", cols
    return "single", [spec.strip()]

# =============================================================================
# 時刻パース・画像検索ヘルパー
# =============================================================================

def parse_time(s: str):
    """'YYYYMMDD-HHMM' 形式の文字列をdatetimeに変換する。失敗時はNone。"""
    try:
        return datetime.strptime(s, TIME_FORMAT)
    except ValueError:
        return None


# shadow_dir内で解決済みの日付サブフォルダをキャッシュ（毎回globしないようにする）
_SHADOW_DATE_FOLDER_CACHE: dict = {}


def _resolve_shadow_date_folder(shadow_dir: Path, date_str: str):
    """
    shadow_dir配下から '{date_str}*' にマッチするサブフォルダ（例: 20260815_s1-g10）を返す。
    複数ある場合はソートして先頭を採用し、警告を出す。
    """
    cached = _SHADOW_DATE_FOLDER_CACHE.get((str(shadow_dir), date_str))
    if cached is not None:
        return cached if cached != "__MISS__" else None

    candidates = sorted(p for p in shadow_dir.glob(f"{date_str}*") if p.is_dir())
    if not candidates:
        _SHADOW_DATE_FOLDER_CACHE[(str(shadow_dir), date_str)] = "__MISS__"
        return None
    if len(candidates) > 1:
        names = [c.name for c in candidates]
        print(f"[WARN] date={date_str} に対して複数の影除去サブフォルダが見つかりました。先頭を採用します: {names}")
    _SHADOW_DATE_FOLDER_CACHE[(str(shadow_dir), date_str)] = candidates[0]
    return candidates[0]


def resolve_shadow_path(shadow_dir: Path, source_file: str):
    """
    CSVのsource_file列（例: '20260815/pr_R_0060'）から影除去画像の実パスを解決する。
    - 日付サブフォルダは shadow_dir/{date}* をglob検索（接尾辞 '_s1-g10' などに対応）
    - ファイル名はベースから先頭 'pr_' を除去し、.png を付ける（例: pr_R_0060 -> R_0060.png）
    """
    if not source_file:
        return None
    rel = source_file.strip()
    if not rel:
        return None

    parts = Path(rel).parts
    if len(parts) < 2:
        print(f"[WARN] source_fileに日付サブディレクトリが含まれません: {source_file}")
        return None

    date_str = parts[0]
    basename = Path(parts[-1]).stem  # 拡張子があっても除く
    if basename.startswith(MASK_PREFIX):
        shadow_stem = basename[len(MASK_PREFIX):]
    else:
        shadow_stem = basename
    shadow_name = shadow_stem + IMAGE_EXT

    date_folder = _resolve_shadow_date_folder(shadow_dir, date_str)
    if date_folder is None:
        return None

    candidate = date_folder / shadow_name
    return candidate if candidate.exists() else None


def resolve_mask_path(mask_dir: Path, source_file: str):
    """
    CSVのsource_file列（例: '20260815/pr_R_0060'）をマスク画像の実パスに解決する。
    拡張子は常に .png とする。
    """
    if not source_file:
        return None
    rel = source_file.strip()
    if not rel:
        return None
    if Path(rel).suffix == "":
        rel = rel + IMAGE_EXT
    candidate = mask_dir / rel
    return candidate if candidate.exists() else None

# =============================================================================
# 画像リサイズ
# =============================================================================

def resize_with_pad(image, target_height, target_width):
    h, w = image.shape[:2]
    scale = min(target_width / w, target_height / h)
    nw, nh = int(w * scale), int(h * scale)
    image_resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    if len(image_resized.shape) == 2:
        image_resized = cv2.cvtColor(image_resized, cv2.COLOR_GRAY2BGR)
    canvas = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    y_offset = (target_height - nh) // 2
    x_offset = (target_width - nw) // 2
    canvas[y_offset:y_offset + nh, x_offset:x_offset + nw] = image_resized
    return canvas

# =============================================================================
# グラフ生成
# =============================================================================

def _build_aux_axis_transforms(times, aux_values):
    """
    日時 ⇔ 補助軸（例: 交配後日数）の相互変換関数を作る。
    forward: 日時(matplotlib内部数値) → 補助軸の値
    inverse: 補助軸の値 → 日時(matplotlib内部数値)
    """
    x_num = mdates.date2num(times)
    y_val = np.asarray(aux_values, dtype=float)

    uniq_y, first_idx = np.unique(y_val, return_index=True)
    uniq_x = x_num[first_idx]

    def forward(x):
        return np.interp(x, x_num, y_val)

    def inverse(y):
        return np.interp(y, uniq_y, uniq_x)

    return forward, inverse


def create_plot_image(df, current_idx, target_height, target_width, x_col, x_label, metric_specs):
    dpi = 100
    num_plots = len(metric_specs)
    fig, axes = plt.subplots(num_plots, 1, figsize=(target_width / dpi, target_height / dpi),
                              dpi=dpi, sharex=True)
    if num_plots == 1:
        axes = [axes]

    x = df["_time_dt"]
    current_x = x.iloc[current_idx]
    color_cycle = iter(_PALETTE * 10)

    for ax, (mode, cols) in zip(axes, metric_specs):
        if mode == "single":
            col = cols[0]
            if col not in df.columns:
                ax.set_ylabel(f"{col}（列なし）", fontsize=9)
                continue
            color = next(color_cycle)
            ax.plot(x, df[col], color="gray", alpha=0.3, linestyle="--")
            ax.plot(x.iloc[:current_idx + 1], df[col].iloc[:current_idx + 1],
                     color=color, label=col, linewidth=2)
            if pd.notna(current_x) and pd.notna(df.iloc[current_idx][col]):
                ax.scatter(current_x, df.iloc[current_idx][col], color=color, s=80, zorder=5)
            ax.set_ylabel(col, fontsize=10)
            ax.legend(loc="upper left", fontsize=8)

        elif mode == "shared":
            plotted_any = False
            for col in cols:
                if col not in df.columns:
                    print(f"[WARN] 列が見つかりません（スキップ）: {col}")
                    continue
                plotted_any = True
                color = next(color_cycle)
                ax.plot(x, df[col], color="gray", alpha=0.15, linestyle="--")
                ax.plot(x.iloc[:current_idx + 1], df[col].iloc[:current_idx + 1],
                         color=color, label=col, linewidth=2)
                if pd.notna(current_x) and pd.notna(df.iloc[current_idx][col]):
                    ax.scatter(current_x, df.iloc[current_idx][col], color=color, s=80, zorder=5)
            if plotted_any:
                ax.set_ylabel(" / ".join(cols), fontsize=10)
                ax.legend(loc="upper left", fontsize=8)

        elif mode == "twin":
            col_left = cols[0]
            col_right = cols[1] if len(cols) > 1 else None

            lines, labels = [], []
            if col_left in df.columns:
                color_left = next(color_cycle)
                ax.plot(x, df[col_left], color="gray", alpha=0.3, linestyle="--")
                ax.plot(x.iloc[:current_idx + 1], df[col_left].iloc[:current_idx + 1],
                         color=color_left, label=col_left, linewidth=2)
                if pd.notna(current_x) and pd.notna(df.iloc[current_idx][col_left]):
                    ax.scatter(current_x, df.iloc[current_idx][col_left], color=color_left, s=80, zorder=5)
                ax.set_ylabel(col_left, color=color_left, fontsize=10)
                ax.tick_params(axis="y", labelcolor=color_left, labelsize=9)
                lines, labels = ax.get_legend_handles_labels()
            else:
                print(f"[WARN] 列が見つかりません（スキップ）: {col_left}")

            if col_right:
                if col_right in df.columns:
                    ax_right = ax.twinx()
                    color_right = next(color_cycle)
                    ax_right.plot(x, df[col_right], color="gray", alpha=0.3, linestyle="--")
                    ax_right.plot(x.iloc[:current_idx + 1], df[col_right].iloc[:current_idx + 1],
                                   color=color_right, label=col_right, linewidth=2, linestyle="--")
                    if pd.notna(current_x) and pd.notna(df.iloc[current_idx][col_right]):
                        ax_right.scatter(current_x, df.iloc[current_idx][col_right],
                                          color=color_right, s=80, marker="d", zorder=5)
                    ax_right.set_ylabel(col_right, color=color_right, fontsize=10)
                    ax_right.tick_params(axis="y", labelcolor=color_right, labelsize=9)
                    lines_r, labels_r = ax_right.get_legend_handles_labels()
                    lines += lines_r
                    labels += labels_r
                else:
                    print(f"[WARN] 列が見つかりません（スキップ）: {col_right}")

            if lines:
                ax.legend(lines, labels, loc="upper left", fontsize=8)

        ax.grid(True, alpha=0.5)

    current_time_str = str(df.iloc[current_idx]["time"]).strip()
    title_text = datetime.strptime(current_time_str, TIME_FORMAT).strftime("%Y-%m-%d %H:%M")
    axes[0].set_title(f"日時: {title_text}", fontsize=14, fontweight="bold", pad=10)

    for ax in axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m/%d %H:%M"))
    axes[-1].set_xlabel(TIME_AXIS_LABEL, fontsize=10)
    plt.setp(axes[-1].get_xticklabels(), rotation=30, ha="right", fontsize=8)

    if x_col in df.columns:
        forward, inverse = _build_aux_axis_transforms(df["_time_dt"], df[x_col])
        aux_ax = axes[-1].secondary_xaxis(-0.28, functions=(forward, inverse))
        aux_ax.set_xlabel(x_label, fontsize=9)
        aux_ax.tick_params(labelsize=8)

    plt.tight_layout()
    fig.subplots_adjust(bottom=0.22)

    canvas = FigureCanvas(fig)
    canvas.draw()
    img_plot = np.array(canvas.buffer_rgba())
    img_plot = cv2.cvtColor(img_plot, cv2.COLOR_RGBA2BGR)
    plt.close(fig)
    return img_plot

# =============================================================================
# メイン処理
# =============================================================================

def generate_frames(csv_path, shadow_dir, mask_dir, output_dir, melon_id, start_time, end_time,
                     x_axis, metrics):
    TOTAL_W, TOTAL_H = 1920, 1080
    HALF_W = TOTAL_W // 2
    HALF_H = TOTAL_H // 2

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    shadow_dir = Path(shadow_dir)
    mask_dir = Path(mask_dir)

    print(f"CSVを読み込み中: {csv_path}")
    df = pd.read_csv(csv_path, dtype={"melon": str, "time": str, "date": str, "source_file": str})

    for required in ("melon", "time", "source_file"):
        if required not in df.columns:
            print(f"[ERROR] {required}列が見つかりません。")
            return

    if melon_id is not None:
        df = df[df["melon"] == str(melon_id)].copy()
    else:
        unique_melons = df["melon"].dropna().unique()
        if len(unique_melons) > 1:
            print(f"[ERROR] CSVに複数個体が含まれています: {list(unique_melons)}。--melon_id で対象を指定してください。")
            return

    if df.empty:
        print("[ERROR] 対象データが空です。")
        return

    df = df[df["time"].notna() & (df["time"].astype(str).str.strip() != "")].copy()
    if df.empty:
        print("[ERROR] time列が有効な行がありません。")
        return

    df["_time_dt"] = df["time"].apply(lambda s: parse_time(str(s).strip()))
    invalid = df["_time_dt"].isna()
    if invalid.any():
        print(f"[WARN] time列の解析に失敗した行を除外します: {df.loc[invalid, 'time'].tolist()}")
        df = df[~invalid].copy()
    if df.empty:
        print("[ERROR] 解析可能なtime列の行がありません。")
        return

    if start_time:
        start_dt = parse_time(start_time)
        if start_dt is None:
            print(f"[ERROR] --start_time の形式が不正です（YYYYMMDD-HHMM）: {start_time}")
            return
        df = df[df["_time_dt"] >= start_dt]
    if end_time:
        end_dt = parse_time(end_time)
        if end_dt is None:
            print(f"[ERROR] --end_time の形式が不正です（YYYYMMDD-HHMM）: {end_time}")
            return
        df = df[df["_time_dt"] <= end_dt]

    if df.empty:
        print("[ERROR] 指定期間内に対象データがありません。")
        return

    x_col = X_AXIS_COLUMNS[x_axis]
    x_label = X_AXIS_LABELS[x_axis]
    if x_col not in df.columns:
        print(f"[ERROR] X軸に指定された列 '{x_col}' がCSVに存在しません。")
        return

    df = df.dropna(subset=[x_col]).sort_values("_time_dt").reset_index(drop=True)
    if df.empty:
        print(f"[ERROR] '{x_col}' が有効な行がありません。")
        return

    metric_specs = [parse_metric_spec(spec) for spec in (metrics or DEFAULT_METRICS)]
    print(f"グラフ段数: {len(metric_specs)}  内訳: {list(zip((m[0] for m in metric_specs), (m[1] for m in metric_specs)))}")
    print(f"X軸: 日時 (time)  補助軸: {x_col} ({x_label})")
    print(f"対象フレーム数: {len(df)}")

    frame_count = 0
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        time_str = str(row["time"]).strip()
        source_file = str(row["source_file"]).strip() if pd.notna(row.get("source_file")) else ""

        img_path = resolve_shadow_path(shadow_dir, source_file)
        mask_path = resolve_mask_path(mask_dir, source_file)

        if img_path is None:
            print(f"[WARN] 影除去画像が見つかりません（スキップ）: source_file={source_file}")
            continue
        if mask_path is None:
            print(f"[WARN] マスク画像が見つかりません（スキップ）: source_file={source_file}")
            continue

        img_melon = cv2.imread(str(img_path))
        img_mask = cv2.imread(str(mask_path))
        if img_melon is None or img_mask is None:
            print(f"[WARN] 画像を読み込めません（スキップ）: time={time_str}")
            continue

        img_top_left = resize_with_pad(img_melon, HALF_H, HALF_W)
        img_bottom_left = resize_with_pad(img_mask, HALF_H, HALF_W)

        try:
            img_right = create_plot_image(df, idx, TOTAL_H, HALF_W, x_col, x_label, metric_specs)
            if img_right.shape[:2] != (TOTAL_H, HALF_W):
                img_right = cv2.resize(img_right, (HALF_W, TOTAL_H))
        except Exception as e:
            print(f"グラフ生成エラー (フレーム {frame_count}): {e}")
            continue

        img_left = np.vstack((img_top_left, img_bottom_left))
        frame = np.hstack((img_left, img_right))

        save_name = out_path / f"frame_{frame_count:05d}.jpg"
        cv2.imwrite(str(save_name), frame)
        frame_count += 1

    print(f"フレームを保存しました: {output_dir} ({frame_count} フレーム)")


if __name__ == "__main__":
    args = parse_args()
    generate_frames(
        csv_path=args.csv_path,
        shadow_dir=args.shadow_dir,
        mask_dir=args.mask_dir,
        output_dir=args.output_dir,
        melon_id=args.melon_id,
        start_time=args.start_time,
        end_time=args.end_time,
        x_axis=args.x_axis,
        metrics=args.metrics,
    )