"""Dane treningowe wspólne dla stron: pliki w dane/ i ich podsumowania w pamięci podręcznej na dysku."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

import analiza
import profil
from data_io import is_activity_file, load_activity

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dane"


def ride_files() -> list[Path]:
    DATA_DIR.mkdir(exist_ok=True)
    return sorted(p for p in DATA_DIR.iterdir() if p.is_file() and is_activity_file(p.name))


@st.cache_data(persist="disk", show_spinner=False)
def ride_summary(path: str, mtime: float, ftp: float, hr_max: float, name: str, trainer_hint: str) -> dict | None:
    try:
        act = load_activity(path)
    except Exception:  # uszkodzony plik pomijamy, reszta działa
        return None
    hint = None if trainer_hint == "" else trainer_hint == "tak"
    return analiza.summarize(act, ftp, hr_max, name, hint).__dict__


@st.cache_data(persist="disk", show_spinner=False)
def terrain_ride(path: str, mtime: float) -> dict | None:
    try:
        return profil.analyse_ride(Path(path))
    except Exception:
        return None


@st.cache_data(persist="disk", show_spinner=False)
def max_hr_in(path: str, mtime: float) -> float:
    try:
        hr = load_activity(path).data["heart_rate"]
        return float(hr.quantile(0.999)) if hr.notna().any() else 0.0
    except Exception:
        return 0.0


def auto_hr_max(files: list[Path]) -> float:
    return max([max_hr_in(str(p), p.stat().st_mtime) for p in files] + [0]) or 190.0


def load_summaries(files: list[Path], ftp: float, hr_max: float, progress: bool = True) -> pd.DataFrame:
    names = analiza.load_names(DATA_DIR)
    rows = []
    bar = st.progress(0.0, text="Liczę podsumowania treningów…") if progress and len(files) > 5 else None
    for i, p in enumerate(files):
        meta = names.get(p.name, {})
        hint = "tak" if "virtual" in meta.get("typ", "").lower() else ("nie" if meta.get("typ") else "")
        s = ride_summary(str(p), p.stat().st_mtime, float(ftp), float(hr_max), meta.get("nazwa", ""), hint)
        if s:
            rows.append(s)
        if bar:
            bar.progress((i + 1) / len(files), text=f"Liczę podsumowania treningów… {i + 1}/{len(files)}")
    if bar:
        bar.empty()
    S = pd.DataFrame(rows)
    if S.empty:
        return S
    S["start"] = pd.to_datetime(S["start"], utc=True).dt.tz_convert(None)
    return S.sort_values("start", ascending=False).reset_index(drop=True)
