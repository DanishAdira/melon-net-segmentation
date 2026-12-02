# _legacy

netcore へのリファクタリング（2026-11-30）以前のアプリ。**このままでは起動できない**（参照先の関数が netcore に移ったため）。
参照用に残している。今後使うのは 1 つ上の `net_app_gradio.py` と `net_timeseries_tracked_app_gradio.py`。

| ファイル | 内容 | 移った先 |
|---|---|---|
| `root_app_gradio.py` | 1枚版の旧版（サーバ上のファイルブラウザで画像を選ぶ） | `../net_app_gradio.py` |
| `net_timeseries_app_gradio.py` | 時系列版（YOLO の BBox で毎回切り抜く） | `../net_timeseries_app_gradio.py`（netcore で書き直したトラッキングなし版。比較用）、`../net_timeseries_tracked_app_gradio.py`（トラッキング版）。対象ファイルの選択・動画などは `netcore.io.selection`・`netcore.viz` |
| `fruit_tracking.py` | 果実のトラッキングの処理 | `netcore.tracking`（detect / circle / transform / kalman / warp に分割） |


#### 8.2.2 うまくいかない例

- TODO: トラッキング版で画角調整があった時系列の例
- TODO: うまくいかない例（照明・遮蔽・影など）とその傾向

### 8.3 定量評価

- TODO: 評価に使ったデータセット（個体数・期間・枚数）
- TODO: 分岐点数などの指標の精度（正解との比較）
- TODO: トラッキングの精度（中心・半径の誤差，画角調整の検出率）
- TODO: 処理時間

## 付録 A. 変更履歴

| 日付 | 内容 |
|---|---|
| 2026-11-30 | たたき台を作成 |
| 2026-12-01 | 8.1.1 に代表的な画像での出力例（たたき台）を追加．網目形成初期・中期・終期の 3 時点の比較に変更．トラッキング版のフレーム画像の名前に元のファイル名を入れ，zip の名前を `{1枚目のファイル名}_timeseries.zip` に変更．比較用のトラッキングなし版（net_timeseries_app_gradio.py）を追加．8.2.1 にトラッキングなし版とトラッキング版の比較（たたき台）を追加 |
