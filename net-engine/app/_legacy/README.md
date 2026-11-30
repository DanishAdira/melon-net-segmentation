# _legacy

netcore へのリファクタリング（2026-11-30）以前のアプリ。**このままでは起動できない**（参照先の関数が netcore に移ったため）。
参照用に残している。今後使うのは 1 つ上の `net_app_gradio.py` と `net_timeseries_tracked_app_gradio.py`。

| ファイル | 内容 | 移った先 |
|---|---|---|
| `root_app_gradio.py` | 1枚版の旧版（サーバ上のファイルブラウザで画像を選ぶ） | `../net_app_gradio.py` |
| `net_timeseries_app_gradio.py` | 時系列版（YOLO の BBox で毎回切り抜く） | `../net_timeseries_tracked_app_gradio.py`（追跡版）。対象ファイルの選択・動画などは `netcore.io.selection`・`netcore.viz` |
| `fruit_tracking.py` | 果実の追跡の処理 | `netcore.tracking`（detect / circle / transform / kalman / warp に分割） |
