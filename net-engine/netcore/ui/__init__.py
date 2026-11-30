"""gradio との橋渡し（netcore の中で gradio を使うのはここだけ）。"""

import functools

import gradio as gr

from ..errors import InputError


def gradio_errors(fn):
    """InputError を gr.Error に変えて、画面にメッセージを出す（イベントの関数に付ける）。
    functools.wraps で元の引数（progress=gr.Progress() など）を gradio に見せる。"""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except InputError as e:
            raise gr.Error(str(e)) from e
    return wrapper
