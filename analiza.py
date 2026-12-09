"""Analiza treningów: podsumowanie jazdy, strefy, wysiłki, obciążenie (CTL/ATL/TSB), FTP w czasie i profil kolarza.

Wzory wg Coggana (Allen, Coggan, McGregor, „Training and Racing with a Power Meter”):
  NP  – moc znormalizowana: średnia krocząca 30 s, czwarta potęga, średnia, pierwiastek czwartego stopnia,
  IF  – NP / FTP,
  TSS – czas [s] · NP · IF / (FTP · 3600) · 100,
  CTL / ATL – średnie wykładnicze dziennego TSS ze stałymi 42 i 7 dni, TSB = CTL − ATL z poprzedniego dnia.
"""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from data_io import Activity, is_activity_file, load_activity

# strefy mocy Coggana, % FTP: (nazwa, dolna granica, górna granica)
POWER_ZONES = [
    ("Z1 regeneracja", 0, 55), ("Z2 wytrzymałość", 55, 75), ("Z3 tempo", 75, 90), ("Z4 próg", 90, 105),
    ("Z5 VO2max", 105, 120), ("Z6 beztlenowa", 120, 150), ("Z7 sprint", 150, 10_000),
]
# strefy tętna, % tętna maksymalnego
HR_ZONES = [("T1", 0, 60), ("T2", 60, 70), ("T3", 70, 80), ("T4", 80, 90), ("T5", 90, 1000)]
MMP_DURATIONS = [5, 15, 30, 60, 120, 300, 600, 1200, 1800, 3600]
MIN_SPEED_KMH = 3.0
NAMES_FILE = "_nazwy.json"  # nazwy i typy jazd z archiwum Stravy


# ---------------------------------------------------------------- import plików

def import_files(raw: bytes, name: str, dest: Path) -> list[str]:
    """Zapisuje wgrany plik w folderze z treningami. Archiwum Stravy (ZIP z folderem activities/)
    jest rozpakowywane: zapisuje się każda jazda rowerowa, a nazwy jazd trafiają do _nazwy.json."""
    dest.mkdir(parents=True, exist_ok=True)
    if raw[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            members = [m for m in zf.namelist() if m.startswith("activities/") and is_activity_file(m)
                       and not m.lower().endswith(".csv")]
            if members:
                return _import_strava_archive(zf, members, dest)
    target = dest / Path(name).name
    target.write_bytes(raw)
    return [target.name]


def _import_strava_archive(zf: zipfile.ZipFile, members: list[str], dest: Path) -> list[str]:
    names = load_names(dest)
    meta = {}
    if "activities.csv" in zf.namelist():
        acts = pd.read_csv(zf.open("activities.csv"))
        for _, a in acts.iterrows():
            fn = str(a.get("Filename", ""))
            if fn.startswith("activities/"):
                meta[fn] = {"nazwa": str(a.get("Activity Name", "")), "typ": str(a.get("Activity Type", ""))}
    saved = []
    for m in members:
        info = meta.get(m, {})
        if info and "ride" not in info.get("typ", "").lower():  # biegi, spacery, siłownia – pomijamy
            continue
        fname = Path(m).name
        (dest / fname).write_bytes(zf.read(m))
        if info:
            names[fname] = info
        saved.append(fname)
    (dest / NAMES_FILE).write_text(json.dumps(names, ensure_ascii=False, indent=1), encoding="utf-8")
    return saved


def add_examples(src: Path, dest: Path) -> list[str]:
    """Kopiuje przykładowe treningi (przyklady/treningi) do folderu z treningami i dopisuje ich nazwy."""
    dest.mkdir(parents=True, exist_ok=True)
    names = load_names(dest)
    names.update(load_names(src))
    copied = []
    for f in sorted(src.glob("*.csv")):
        (dest / f.name).write_bytes(f.read_bytes())
        copied.append(f.name)
    (dest / NAMES_FILE).write_text(json.dumps(names, ensure_ascii=False, indent=1), encoding="utf-8")
    return copied


def load_names(folder: Path) -> dict:
    p = folder / NAMES_FILE
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            return {}
    return {}


# ---------------------------------------------------------------- pojedyncza jazda

def normalized_power(power: pd.Series) -> float:
    r = power.fillna(0).rolling(30, min_periods=30).mean().dropna()
    return float((r**4).mean() ** 0.25) if len(r) else float("nan")


def mmp_curve(power: pd.Series, durations=MMP_DURATIONS) -> dict[int, float]:
    p = power.fillna(0)
    return {d: float(p.rolling(d).mean().max()) for d in durations if len(p) >= d}


def zone_seconds(values: pd.Series, ref: float, zones) -> np.ndarray:
    """Liczba sekund w każdej strefie (wartości jako % wartości odniesienia)."""
    v = values.dropna().to_numpy() / ref * 100
    edges = [z[1] for z in zones] + [np.inf]
    counts, _ = np.histogram(v, bins=edges)
    return counts.astype(float)


@dataclass
class RideSummary:
    plik: str
    nazwa: str
    start: pd.Timestamp | None
    trenazer: bool
    czas_s: int  # w ruchu
    dystans_km: float
    przewyzszenie_m: float | None
    moc_sr: float | None
    np: float | None
    if_: float | None
    tss: float | None
    praca_kj: float | None
    tetno_sr: float | None
    tetno_max: float | None
    kadencja_sr: float | None
    ef: float | None  # NP / tętno średnie
    decoupling: float | None  # % spadku mocy na uderzenie serca w drugiej połowie
    strefy_mocy: np.ndarray | None = None
    strefy_tetna: np.ndarray | None = None
    mmp: dict = field(default_factory=dict)


def is_indoor(act: Activity) -> bool:
    """Trenażer: plik oznaczony jako jazda wirtualna lub w pomieszczeniu (Zwift, MyWhoosh, tryb trenażera
    w liczniku), a gdy brak takiej informacji (np. CSV) – brak pozycji GPS."""
    if act.sub_sport in ("virtual_activity", "indoor_cycling", "spin"):
        return True
    if act.sub_sport:
        return False
    return not (act.data["lat"].notna().mean() > 0.3)


def summarize(act: Activity, ftp: float, hr_max: float, nazwa: str = "", trenazer: bool | None = None) -> RideSummary:
    d = act.data
    moving = (~d["gap"]) & ((d["speed"].fillna(0) > MIN_SPEED_KMH) | (d["power"].fillna(0) > 0))
    m = d[moving]
    has_p = act.has("power") and d["power"].notna().mean() > 0.5
    has_hr = act.has("heart_rate")
    p = m["power"] if has_p else pd.Series(dtype=float)
    np_ = normalized_power(d.loc[moving, "power"]) if has_p else None
    t = int(moving.sum())
    if_ = np_ / ftp if np_ else None
    tss = t * np_ * if_ / (ftp * 3600) * 100 if np_ else None
    indoor = is_indoor(act) if trenazer is None else trenazer

    gain = None
    if not indoor and act.has("altitude"):
        alt = d["altitude"].dropna().rolling(30, center=True, min_periods=1).mean()
        gain = float(np.clip(alt.diff(), 0, None).sum())

    ef = dec = None
    if has_p and has_hr and t >= 20 * 60:
        hr = m["heart_rate"]
        ef = float(np_ / hr.mean()) if hr.mean() > 0 else None
        if t >= 45 * 60:
            half = len(m) // 2
            r1 = normalized_power(m["power"].iloc[:half]) / m["heart_rate"].iloc[:half].mean()
            r2 = normalized_power(m["power"].iloc[half:]) / m["heart_rate"].iloc[half:].mean()
            dec = float((r1 / r2 - 1) * 100)

    return RideSummary(
        plik=act.name, nazwa=nazwa or act.name, start=pd.Timestamp(act.start_time) if act.start_time else None,
        trenazer=indoor, czas_s=t, dystans_km=float(d["distance"].max()) if act.has("distance") else 0.0,
        przewyzszenie_m=gain, moc_sr=float(p.mean()) if has_p else None, np=np_, if_=if_, tss=tss,
        praca_kj=float(p.fillna(0).sum() / 1000) if has_p else None,
        tetno_sr=float(m["heart_rate"].mean()) if has_hr else None,
        tetno_max=float(d["heart_rate"].max()) if has_hr else None,
        kadencja_sr=float(m["cadence"][m["cadence"] > 0].mean()) if act.has("cadence") else None,
        ef=ef, decoupling=dec,
        strefy_mocy=zone_seconds(p, ftp, POWER_ZONES) if has_p else None,
        strefy_tetna=zone_seconds(m["heart_rate"], hr_max, HR_ZONES) if has_hr else None,
        mmp=mmp_curve(d["power"]) if has_p else {},
    )


def detect_efforts(power: pd.Series, ftp: float, heart_rate: pd.Series | None = None,
                   threshold_pct: float = 90, min_s: int = 30, max_gap_s: int = 15) -> pd.DataFrame:
    """Wysiłki: moc wygładzona 10 s co najmniej threshold_pct% FTP przez min_s sekund
    (przerwy krótsze niż max_gap_s nie dzielą wysiłku). Sprinty: średnia 5 s powyżej 150% FTP."""
    p = power.fillna(0)
    sm = p.rolling(10, center=True, min_periods=1).mean().to_numpy()
    above = sm >= ftp * threshold_pct / 100
    runs = _runs(above, max_gap_s)
    rows = []
    for a, b in runs:
        if b - a < min_s:
            continue
        part = p.iloc[a:b]
        rows.append(_effort_row("wysiłek", a, b, part, ftp, heart_rate))
    s5 = p.rolling(5, center=True, min_periods=1).mean().to_numpy()
    for a, b in _runs(s5 >= 1.5 * ftp, 3):
        if b - a >= 5 and not any(r["start_s"] <= a < r["start_s"] + r["czas_s"] for r in rows):
            rows.append(_effort_row("sprint", a, b, p.iloc[a:b], ftp, heart_rate))
    df = pd.DataFrame(rows)
    return df.sort_values("start_s").reset_index(drop=True) if len(df) else df


def _effort_row(kind, a, b, part, ftp, heart_rate):
    hr = heart_rate.iloc[a:b] if heart_rate is not None else None
    return {"rodzaj": kind, "start_s": int(a), "czas_s": int(b - a), "moc_sr": float(part.mean()),
            "moc_max": float(part.max()), "proc_ftp": float(part.mean() / ftp * 100),
            "tetno_sr": float(hr.mean()) if hr is not None and hr.notna().any() else None,
            "tetno_max": float(hr.max()) if hr is not None and hr.notna().any() else None}


def _runs(mask: np.ndarray, max_gap: int) -> list[tuple[int, int]]:
    """Ciągi True, sklejone gdy przerwa jest krótsza niż max_gap."""
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    runs, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > max_gap:
            runs.append((start, prev + 1))
            start = i
        prev = i
    runs.append((start, prev + 1))
    return runs


# ---------------------------------------------------------------- tendencje

def daily_load(summaries: pd.DataFrame) -> pd.DataFrame:
    """CTL (forma), ATL (zmęczenie), TSB (świeżość) dzień po dniu."""
    s = summaries.dropna(subset=["start"]).copy()
    if s.empty:
        return pd.DataFrame(columns=["data", "tss", "ctl", "atl", "tsb"])
    s["data"] = pd.to_datetime(s["start"]).dt.tz_localize(None).dt.normalize()
    daily = s.groupby("data")["tss"].sum()
    days = pd.date_range(daily.index.min(), max(daily.index.max(), pd.Timestamp.today().normalize()), freq="D")
    tss = daily.reindex(days, fill_value=0.0).fillna(0.0)
    # start od zera (dzień przed pierwszym treningiem), inaczej pierwszy trening od razu ustawiałby formę na swój TSS
    padded = pd.concat([pd.Series([0.0]), pd.Series(tss.to_numpy())], ignore_index=True)
    ctl = padded.ewm(alpha=1 - np.exp(-1 / 42), adjust=False).mean().iloc[1:]
    atl = padded.ewm(alpha=1 - np.exp(-1 / 7), adjust=False).mean().iloc[1:]
    tsb = (ctl - atl).shift(1).fillna(0)
    return pd.DataFrame({"data": days, "tss": tss.to_numpy(), "ctl": ctl.to_numpy(), "atl": atl.to_numpy(),
                         "tsb": tsb.to_numpy()})


def weekly(summaries: pd.DataFrame) -> pd.DataFrame:
    """Tydzień po tygodniu: godziny, TSS, km i godziny w strefach mocy."""
    s = summaries.dropna(subset=["start"]).copy()
    if s.empty:
        return pd.DataFrame()
    s["tydzien"] = pd.to_datetime(s["start"]).dt.tz_localize(None).dt.to_period("W-SUN").dt.start_time
    out = s.groupby("tydzien").agg(jazdy=("plik", "size"), godziny=("czas_s", lambda x: x.sum() / 3600),
                                   tss=("tss", "sum"), km=("dystans_km", "sum")).reset_index()
    zones = np.zeros((len(out), len(POWER_ZONES)))
    for i, w in enumerate(out["tydzien"]):
        for z in s.loc[s["tydzien"] == w, "strefy_mocy"]:
            if isinstance(z, np.ndarray):
                zones[i] += z / 3600
    for j, (name, _, _) in enumerate(POWER_ZONES):
        out[name] = zones[:, j]
    return out


def eftp_by_month(summaries: pd.DataFrame) -> pd.DataFrame:
    """FTP szacowane z najlepszych 20 min w miesiącu (× 0,95). To dolne oszacowanie: zależy od tego,
    czy w danym miesiącu był maksymalny wysiłek 20-minutowy."""
    s = summaries.dropna(subset=["start"]).copy()
    s["m20"] = s["mmp"].map(lambda d: d.get(1200) if isinstance(d, dict) else None)
    s = s.dropna(subset=["m20"])
    if s.empty:
        return pd.DataFrame(columns=["miesiac", "eftp", "trenazer"])
    s["miesiac"] = pd.to_datetime(s["start"]).dt.tz_localize(None).dt.to_period("M").dt.start_time
    idx = s.groupby("miesiac")["m20"].idxmax()
    out = s.loc[idx, ["miesiac", "m20", "trenazer", "nazwa"]].rename(columns={"m20": "najlepsze_20min"})
    out["eftp"] = out["najlepsze_20min"] * 0.95
    return out.reset_index(drop=True)


def best_curve(summaries: pd.DataFrame, since: pd.Timestamp | None = None) -> dict[int, float]:
    s = summaries
    if since is not None:
        s = s[pd.to_datetime(s["start"]).dt.tz_localize(None) >= since]
    best: dict[int, float] = {}
    for d in s["mmp"]:
        for k, v in (d or {}).items():
            best[k] = max(best.get(k, 0.0), v)
    return dict(sorted(best.items()))


def strengths(curve: dict[int, float], ftp: float) -> pd.DataFrame:
    """Najlepsza moc w kluczowych czasach względem FTP. Im wyższy stosunek, tym mocniejsza dana zdolność
    na tle wytrzymałości progowej (porównanie w obrębie jednego kolarza, a nie z innymi)."""
    rows = []
    for d, label in [(5, "sprint (5 s)"), (60, "beztlenowa (1 min)"), (300, "VO2max (5 min)"), (1200, "próg (20 min)")]:
        if d in curve:
            rows.append({"zdolność": label, "czas_s": d, "moc_W": curve[d], "proc_FTP": curve[d] / ftp * 100})
    return pd.DataFrame(rows)
