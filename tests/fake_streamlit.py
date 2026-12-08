"""Minimal Streamlit stand-in so UI modules can be smoke-tested without a browser.

It only checks that pages run end to end with plausible widget values and no exceptions. It does
NOT replace trying the real app with `streamlit run app.py`.
"""
from types import ModuleType
from unittest.mock import MagicMock


class _State(dict):
    __getattr__ = dict.get

    def __setattr__(self, k, v):
        self[k] = v


_WIDGETS = ("radio", "selectbox", "multiselect", "slider", "number_input", "text_input", "checkbox",
            "date_input", "button", "file_uploader")


class _Ctx(MagicMock):
    """Context manager / column stand-in. Widgets used inside columns behave like the top-level ones."""
    _st = None

    def __getattr__(self, name):
        if name in _WIDGETS and _Ctx._st is not None:
            return lambda *a, **kw: getattr(_Ctx._st, name)(*a, **kw)
        return super().__getattr__(name)


def build(clicked=()):
    st = ModuleType("streamlit")
    st.__version__ = "0.0-fake"
    st.session_state = _State()
    m = MagicMock

    def _cols(spec, **kw):
        n = spec if isinstance(spec, int) else len(spec)
        return [_Ctx() for _ in range(n)]

    def _first(label, options=(), index=0, **kw):
        options = list(options)
        return options[index] if options else None

    st.columns = _cols
    st.tabs = lambda labels: [_Ctx() for _ in labels]
    st.radio = lambda label, options, index=0, **kw: list(options)[index]
    st.selectbox = _first
    st.multiselect = lambda label, options=(), default=None, **kw: list(default if default is not None else [])
    st.slider = lambda label, mn=0, mx=1, value=None, *a, **kw: value if value is not None else mn
    st.number_input = lambda label, mn=0, mx=1, value=None, *a, **kw: value if value is not None else mn
    st.text_input = lambda label, value="", *a, **kw: value
    st.checkbox = lambda label, value=False, *a, **kw: value
    st.date_input = lambda label, value=None, *a, **kw: value
    st.button = lambda label, *a, **kw: label in clicked
    st.form_submit_button = lambda label, *a, **kw: False
    st.file_uploader = lambda *a, **kw: None
    st.data_editor = lambda df, *a, **kw: df
    st.dataframe = lambda df, *a, **kw: None
    st.empty = lambda: _Ctx()
    st.progress = lambda *a, **kw: _Ctx()
    st.sidebar = m()
    st.sidebar.radio = st.radio
    st.rerun = lambda: None
    for name in ("set_page_config", "markdown", "write", "info", "warning", "error", "success", "caption",
                 "subheader", "title", "divider", "image", "json", "plotly_chart", "download_button", "metric",
                 "expander", "form", "spinner", "text"):
        setattr(st, name, lambda *a, **kw: _Ctx())
    st.column_config = m()
    _Ctx._st = st
    return st
