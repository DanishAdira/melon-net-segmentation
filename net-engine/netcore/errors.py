"""独自の例外。netcore は gradio に依存しないので、UI 側（netcore.ui.gradio_errors）で gr.Error に変換する。"""


class InputError(Exception):
    """入力（パス・日付・パラメータなど）の誤り。メッセージはそのまま利用者に見せる。"""


class SkipFrame(Exception):
    """その時点を処理できなかった（理由を selection.csv に残して次へ進む）。"""
