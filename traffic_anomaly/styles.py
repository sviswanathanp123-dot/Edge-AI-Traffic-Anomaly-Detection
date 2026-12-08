"""Custom CSS for a clean, project-review-ready look."""
import streamlit as st

CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1400px;}
.tad-hero {background: linear-gradient(120deg,#0f2742 0%,#1d4e89 100%); color:#fff; padding:18px 22px;
           border-radius:14px; margin-bottom:14px;}
.tad-hero h2 {margin:0; color:#fff; font-size:1.5rem;}
.tad-hero p {margin:4px 0 0 0; color:#cfe0f5; font-size:0.92rem;}
.tad-card {border:1px solid rgba(128,128,128,.25); border-radius:12px; padding:12px 16px; height:100%;}
.tad-card .lbl {font-size:.78rem; text-transform:uppercase; letter-spacing:.04em; opacity:.7;}
.tad-card .val {font-size:1.9rem; font-weight:700; line-height:1.2;}
.tad-card .sub {font-size:.78rem; opacity:.65;}
.tad-pill {display:inline-block; padding:2px 10px; border-radius:999px; font-size:.78rem; font-weight:600;}
.pill-real {background:#d9f2e3; color:#0b5d2a;}
.pill-demo {background:#ffe8c2; color:#8a4b00;}
.pill-high {background:#fde0e0; color:#9b1c1c;}
.pill-medium {background:#fff1c9; color:#7a5a00;}
.pill-low {background:#e1ecfb; color:#1d4e89;}
.tad-note {border-left:4px solid #d98a00; background:rgba(217,138,0,.10); padding:8px 12px; border-radius:6px;
           font-size:.88rem; margin:6px 0 12px 0;}
</style>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="tad-hero"><h2>{title}</h2><p>{subtitle}</p></div>', unsafe_allow_html=True)


def card(label: str, value: str, sub: str = "") -> str:
    return (f'<div class="tad-card"><div class="lbl">{label}</div><div class="val">{value}</div>'
            f'<div class="sub">{sub}</div></div>')


def note(text: str) -> None:
    st.markdown(f'<div class="tad-note">{text}</div>', unsafe_allow_html=True)
