"""Interface languages. The Turkish text in app.py is the key; a missing translation falls back to Turkish.

To add a language: add its name to LANGUAGES, its number and date style to FORMATS and its texts to locales/<code>.json.
Data values (conference, round, play style, archetype) stay Turkish in the files and are translated on display.
"""
import json
from pathlib import Path

import streamlit as st

LANGUAGES = {"tr": "Türkçe", "en": "English", "de": "Deutsch", "es": "Español", "it": "Italiano", "fr": "Français"}
DEFAULT = "tr"

FORMATS = {
    "tr": {"decimal": ",", "thousands": ".", "percent": "%{}", "day": "{}", "date_input": "DD.MM.YYYY",
           "months": ["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"]},
    "en": {"decimal": ".", "thousands": ",", "percent": "{}%", "day": "{}", "date_input": "DD/MM/YYYY",
           "months": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]},
    "de": {"decimal": ",", "thousands": ".", "percent": "{}\u00a0%", "day": "{}.", "date_input": "DD.MM.YYYY",
           "months": ["Jan", "Feb", "Mär", "Apr", "Mai", "Jun", "Jul", "Aug", "Sep", "Okt", "Nov", "Dez"]},
    "es": {"decimal": ",", "thousands": ".", "percent": "{}\u00a0%", "day": "{}", "date_input": "DD/MM/YYYY",
           "months": ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]},
    "it": {"decimal": ",", "thousands": ".", "percent": "{}%", "day": "{}", "date_input": "DD/MM/YYYY",
           "months": ["gen", "feb", "mar", "apr", "mag", "giu", "lug", "ago", "set", "ott", "nov", "dic"]},
    "fr": {"decimal": ",", "thousands": "\u202f", "percent": "{}\u00a0%", "day": "{}", "date_input": "DD/MM/YYYY",
           "months": ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."]},
}

TEXTS = {code: json.loads((Path(__file__).parent / "locales" / f"{code}.json").read_text(encoding="utf-8"))
         for code in LANGUAGES if code != DEFAULT}


def lang():
    return st.session_state.get("lang", DEFAULT)


def fmt(name):
    return FORMATS[lang()][name]


def T(text, **values):
    """Text in the current language; {name} placeholders are filled from values."""
    text = TEXTS.get(lang(), {}).get(text, text)
    return text.format(**values) if values else text


def percent(text):
    """'55' -> '%55' or '55%'. Also takes a Plotly placeholder such as '%{y:.1f}'."""
    return fmt("percent").format(text)


def init_language():
    """First run of a session: take the language from ?lang=.. in the address."""
    if st.session_state.get("lang") not in LANGUAGES:
        asked = st.query_params.get("lang")
        st.session_state.lang = asked if asked in LANGUAGES else DEFAULT


def language_picker():
    # The label must stay the same in every language: Streamlit resets a widget whose label changes.
    st.selectbox("🌐 Dil / Language", list(LANGUAGES), format_func=LANGUAGES.get, key="lang")
    if st.query_params.get("lang", DEFAULT) != lang():
        st.query_params["lang"] = lang()
