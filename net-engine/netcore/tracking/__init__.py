"""
果実の位置・大きさを時系列で追跡し、見切れても同じ果面（果実の中央領域）を切り抜くための処理。
net_timeseries_tracked_app_gradio.py から使う（元は app/fruit_tracking.py）。UI（gradio）には依存しない。

段階:
  1. 検出と見切れの判定  detect_fruit / edge_flags
     YOLO（セグメンテーション版）の果実マスクの輪郭点と BBox。BBox が画像の端から delta px 以内なら見切れ。
  2. 円の当てはめ        fit_circle_ransac（RANSAC → Taubin 法の最小二乗）
     画像の端から delta px 以内の輪郭点を除き、3点を通る円で RANSAC。半径が前回の推定値の
     r_lo〜r_hi 倍の外にある円は除外する。出力: 中心・半径・見えている弧の割合・残差。
  3. 画角調整の検出と座標の引き継ぎ  detect_view_changes / estimate_similarity
     前向きカルマンフィルタの予測から観測が thr σ 以上外れ、次の観測もその新しい位置に
     乗っていれば画角調整（次で戻れば外れ値）。調整日時の指定があればそれも使う。
     調整前後のフレームの果実領域で SIFT の対応点を取り、相似変換を estimateAffinePartial2D（RANSAC）で
     推定して、それより前の推定値をすべて最後の座標系に写す。
  4. 時系列の平滑化      kalman_rts / isotonic_increasing
     状態 (cx, cy, r, vx, vy, vr) の等速モデル。観測誤差は 1 / 見えている弧の割合² に比例。
     RTS スムーザで後ろ向きに修正し、半径には単調回帰（減らないように）をかける。
  5. 切り抜き            crop_matrix / warp_crop
     最後の座標系で中心 c・一辺 2r の正方形（= 仮想の BBox。U-Net の前処理がその中央 50%、
     一辺 r を使う）を、各フレームの座標系に写して切り抜く。画像の外は黒で埋め、
     見えている範囲のマスクを一緒に返す（位置はずらさない）。

座標系: 「フレームの座標系」= その画像の画素座標。「共通の座標系」= 最後の区間（最後の画角調整より後）の
画素座標。区間 k の点 x は T_k(x) = s R x + t で共通の座標系に写る（T_k は 3x3 の行列で持つ）。

モジュール:
  detect     1. 検出と見切れの判定
  circle     2. 円の当てはめ
  transform  相似変換（3x3 行列）・SIFT による推定
  kalman     3. 画角調整の検出 / 4. カルマンフィルタ + RTS スムーザ・単調回帰
  warp       5. 切り抜き
"""

from .circle import arc_fraction, circle_from_3, fit_circle_kasa, fit_circle_ransac, fit_circle_taubin
from .detect import detect_fruit, edge_flags, resample_contour
from .kalman import CVModel, detect_view_changes, isotonic_increasing, kalman_rts, transform_state
from .transform import (IDENTITY, apply_T, circle_similarity, estimate_similarity, fruit_mask, sim_angle,
                        sim_scale, to3)
from .warp import crop_matrix, square_corners, warp_crop

__all__ = ["arc_fraction", "circle_from_3", "fit_circle_kasa", "fit_circle_ransac", "fit_circle_taubin",
           "detect_fruit", "edge_flags", "resample_contour",
           "CVModel", "detect_view_changes", "isotonic_increasing", "kalman_rts", "transform_state",
           "IDENTITY", "apply_T", "circle_similarity", "estimate_similarity", "fruit_mask", "sim_angle",
           "sim_scale", "to3",
           "crop_matrix", "square_corners", "warp_crop"]
