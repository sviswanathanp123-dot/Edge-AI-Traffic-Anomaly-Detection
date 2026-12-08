"""Small helpers that keep the UI working across Streamlit versions and share app state."""
from __future__ import annotations

from typing import Any, Callable, Optional

import streamlit as st

from ..config import AppConfig, load_config
from ..constants import DATA_SOURCE_LABELS, SRC_DEMO, SRC_REAL
from ..db import EventDatabase

_STRETCH_MODE: dict = {}


def _stretch(name: str, fn: Callable, *args: Any, **kwargs: Any) -> Any:
    """Call fn with width='stretch' (new Streamlit) or use_container_width=True (older), whichever works."""
    mode = _STRETCH_MODE.get(name)
    if mode != "old":
        try:
            result = fn(*args, width="stretch", **kwargs)
            _STRETCH_MODE[name] = "new"
            return result
        except Exception:
            if mode == "new":
                raise
            _STRETCH_MODE[name] = "old"
    return fn(*args, use_container_width=True, **kwargs)


def show_plotly(fig: Any, key: Optional[str] = None) -> None:
    _stretch("plotly", st.plotly_chart, fig, key=key)


def show_df(df: Any, **kwargs: Any) -> Any:
    return _stretch("dataframe", st.dataframe, df, **kwargs)


def edit_df(df: Any, **kwargs: Any) -> Any:
    return _stretch("data_editor", st.data_editor, df, **kwargs)


# ---- shared state ---------------------------------------------------------------
def get_config() -> AppConfig:
    if "cfg" not in st.session_state:
        st.session_state["cfg"] = load_config()
    return st.session_state["cfg"]


def set_config(cfg: AppConfig) -> None:
    st.session_state["cfg"] = cfg


def get_db() -> EventDatabase:
    cfg = get_config()
    path = str(cfg.resolve(cfg.storage.db_path))
    if st.session_state.get("db_path") != path or "db" not in st.session_state:
        st.session_state["db"] = EventDatabase(path)
        st.session_state["db_path"] = path
    return st.session_state["db"]


def source_filter(label: str = "Data shown", key: str = "view_filter"):
    """Sidebar filter. Returns the list of data_source values to include."""
    choice = st.sidebar.radio(
        label, ["All data", "Real AI only", "Simulated demo only"], key=key,
        help="Real AI rows come from actual video + YOLO inference. Simulated rows come from the scripted demo.")
    return {"All data": [SRC_REAL, SRC_DEMO], "Real AI only": [SRC_REAL],
            "Simulated demo only": [SRC_DEMO]}[choice]


def source_badge(value: str) -> str:
    return DATA_SOURCE_LABELS.get(value, value)
