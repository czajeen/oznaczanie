"""Aplikacja: planer mocy na trasie, porównanie przejazdu z planem i analiza treningów.

Uruchomienie:
    streamlit run app.py
    streamlit run app.py -- --dane ścieżka/do/plików --oznaczenia ścieżka/do/oznaczeń
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

st.set_page_config(page_title="Analiza treningu kolarskiego", page_icon="🚴", layout="wide")

STRONY = Path(__file__).resolve().parent / "strony"
nav = st.navigation([
    st.Page(STRONY / "plan_trasy.py", title="Plan trasy", icon="🗺️", default=True),
    st.Page(STRONY / "porownanie.py", title="Porównanie z planem", icon="📏"),
    st.Page(STRONY / "analiza.py", title="Analiza treningu", icon="📊"),
    st.Page(STRONY / "plan_treningowy.py", title="Plan treningowy", icon="📅"),
])
nav.run()
