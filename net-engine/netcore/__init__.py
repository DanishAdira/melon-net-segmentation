"""
網目解析の処理本体（gradio アプリ net-engine/app から使う）。UI（gradio）には依存しない
（netcore.ui だけが gradio を使う）。

  config      パス・モデルの既定値
  errors      独自の例外（入力の誤り・時点のスキップ）
  io          ファイル名の規約・保存・時系列の対象ファイルの選択
  inference   モデルの読み込み・果実の検出と切り抜き・U-Net の推論
  tracking    果実の円の追跡（検出・円の当てはめ・画角調整・平滑化・切り抜き）
  analysis    二値化・細線化・グラフ化・指標・分岐点の曖昧さ評価
  viz         描画（グラフ・オーバーレイ・ヒートマップ・動画のフレーム・推移のグラフ）
  ui          gradio との橋渡し

import するには net-engine をパスに入れる（net-engine/models・augmentations も同じ場所から読む）。
"""

from PIL import ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True   # 途中で切れた jpg も読む（元のスクリプトと同じ）
