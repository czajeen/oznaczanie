"""Wczytywanie treningów (FIT / CSV) i ujednolicenie danych do siatki 1 Hz.

Wynikowa tabela (pandas.DataFrame) ma zawsze kolumny:
    t            – czas od początku treningu w sekundach (0, 1, 2, ...)
    power        – moc [W]
    cadence      – kadencja [obr/min]
    heart_rate   – tętno [ud/min]
    speed        – prędkość [km/h]
    distance     – dystans [km]
    altitude     – wysokość [m]
    lat, lon     – pozycja GPS [°] (pliki FIT z GPS; inaczej NaN)
    gap          – True, jeśli w tej sekundzie nie było pomiaru (pauza / zgubione próbki)
Brakująca wielkość (np. brak pulsometru) to kolumna wypełniona NaN.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

CHANNELS = ["power", "cadence", "heart_rate", "speed", "distance", "altitude", "lat", "lon"]

# Krótkie dziury (zgubione próbki) uzupełniamy interpolacją; dłuższe zostawiamy jako braki.
MAX_INTERPOLATED_GAP_S = 5

# Nazwy kolumn spotykane w eksportach CSV (GoldenCheetah, Strava streams, własne skrypty).
CSV_ALIASES = {
    "t": ["t", "secs", "sec", "seconds", "time", "elapsed", "elapsed_time", "timestamp", "datetime"],
    "power": ["power", "watts", "pwr", "w"],
    "cadence": ["cadence", "cad", "rpm"],
    "heart_rate": ["heart_rate", "heartrate", "hr", "bpm"],
    "speed": ["speed", "kph", "kmh", "speed_kmh", "velocity_smooth", "speed_ms"],
    "distance": ["distance", "km", "dist"],
    "altitude": ["altitude", "alt", "elevation", "ele"],
}


@dataclass
class Activity:
    """Jeden trening po wczytaniu."""

    name: str  # nazwa pliku
    data: pd.DataFrame  # siatka 1 Hz, opis kolumn w nagłówku modułu
    start_time: datetime | None = None
    laps_s: list[float] = field(default_factory=list)  # granice okrążeń z licznika (przycisk „lap”), bez zera
    laps: list[tuple[int, int]] = field(default_factory=list)  # okrążenia jako (początek, koniec) w sekundach
    sha1: str = ""
    source_format: str = ""
    sub_sport: str = ""  # z pliku FIT, np. "virtual_activity" (Zwift, MyWhoosh) albo "indoor_cycling"

    @property
    def duration_s(self) -> int:
        return int(self.data["t"].iloc[-1]) + 1 if len(self.data) else 0

    def has(self, channel: str) -> bool:
        return bool(channel in self.data and self.data[channel].notna().any())


# ---------------------------------------------------------------- wczytywanie

def load_activity(path_or_bytes: str | Path | bytes, name: str | None = None) -> Activity:
    """Wczytuje plik FIT lub CSV (po rozszerzeniu albo nagłówku pliku)."""
    if isinstance(path_or_bytes, (str, Path)):
        path = Path(path_or_bytes)
        raw = path.read_bytes()
        name = name or path.name
    else:
        raw = path_or_bytes
        name = name or "trening"

    sha1 = hashlib.sha1(raw).hexdigest()
    raw, inner, packed = _unpack(raw, name)
    is_fit = inner.lower().endswith(".fit") or raw[8:12] == b".FIT"
    act = _load_fit(raw, name) if is_fit else _load_csv(raw, name)
    act.sha1 = sha1
    if packed:
        act.source_format += f" ({packed})"
    return act


ACTIVITY_SUFFIXES = (".fit", ".csv", ".fit.gz", ".csv.gz", ".zip")


def is_activity_file(name: str) -> bool:
    return name.lower().endswith(ACTIVITY_SUFFIXES)


def base_name(name: str) -> str:
    """'16761298034.fit.gz' -> '16761298034' (nazwa bez rozszerzeń pliku i kompresji)."""
    low = name.lower()
    for suf in sorted(ACTIVITY_SUFFIXES, key=len, reverse=True):
        if low.endswith(suf):
            return name[: -len(suf)]
    return Path(name).stem


def _unpack(raw: bytes, name: str) -> tuple[bytes, str, str]:
    """Rozpakowuje .gz (eksport ze Stravy) i .zip (eksport z Garmin Connect).

    Zwraca (zawartość, nazwa pliku w środku, rodzaj kompresji lub '')."""
    if raw[:2] == b"\x1f\x8b":
        inner = name[:-3] if name.lower().endswith(".gz") else name
        return gzip.decompress(raw), inner, "gz"
    if raw[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            members = [m for m in zf.namelist() if m.lower().endswith((".fit", ".csv"))]
            if not members:
                raise ValueError(f"W archiwum {name} nie ma pliku .fit ani .csv.")
            return zf.read(members[0]), members[0], "zip"
    return raw, name, ""


def _load_fit(raw: bytes, name: str) -> Activity:
    from garmin_fit_sdk import Decoder, Stream

    decoder = Decoder(Stream.from_byte_array(bytearray(raw)))
    messages, errors = decoder.read(convert_datetimes_to_dates=True)
    records = messages.get("record_mesgs", [])
    if not records:
        detail = f" ({errors[0]})" if errors else ""
        raise ValueError(f"Plik {name} nie zawiera rekordów z danymi{detail}.")

    rows = []
    for r in records:
        ts = r.get("timestamp")
        if ts is None:
            continue
        speed = r.get("enhanced_speed", r.get("speed"))  # m/s
        alt = r.get("enhanced_altitude", r.get("altitude"))
        dist = r.get("distance")  # m
        rows.append(
            {
                "timestamp": pd.Timestamp(ts),
                "power": r.get("power"),
                "cadence": r.get("cadence"),
                "heart_rate": r.get("heart_rate"),
                "speed": speed * 3.6 if speed is not None else None,
                "distance": dist / 1000 if dist is not None else None,
                "altitude": alt,
                "lat": r["position_lat"] * 180 / 2**31 if r.get("position_lat") is not None else None,
                "lon": r["position_long"] * 180 / 2**31 if r.get("position_long") is not None else None,
            }
        )
    df = pd.DataFrame(rows)
    start = df["timestamp"].min()
    df["t"] = (df["timestamp"] - start).dt.total_seconds()

    end_s = int(df["t"].max()) + 1
    starts = sorted(
        int(round((pd.Timestamp(lap["start_time"]) - start).total_seconds()))
        for lap in messages.get("lap_mesgs", [])
        if lap.get("start_time") is not None
    )
    starts = [s for i, s in enumerate(starts) if 0 <= s < end_s and (i == 0 or s != starts[i - 1])]
    if starts and starts[0] > 0:
        starts = [0, *starts]  # czas przed pierwszym zapisanym okrążeniem to też okrążenie
    # okrążenie trwa do początku następnego; czas z pliku pomijamy, bo nie obejmuje pauz
    laps = [(a, b) for a, b in zip(starts, starts[1:] + [end_s]) if b > a]
    laps_s = [float(a) for a, _ in laps if a > 0]

    return Activity(
        name=name,
        data=to_1hz(df),
        start_time=start.to_pydatetime(),
        laps_s=laps_s,
        laps=laps if len(laps) > 1 else [],
        source_format="FIT",
        sub_sport=str(((messages.get("session_mesgs") or [{}])[0]).get("sub_sport") or ""),
    )


def _load_csv(raw: bytes, name: str) -> Activity:
    text = raw.decode("utf-8-sig", errors="replace")
    sep = ";" if text.splitlines()[0].count(";") > text.splitlines()[0].count(",") else ","
    df = pd.read_csv(io.StringIO(text), sep=sep, decimal="," if sep == ";" else ".")
    df.columns = [str(c).strip().lower() for c in df.columns]

    out = pd.DataFrame()
    for target, aliases in CSV_ALIASES.items():
        col = next((a for a in aliases if a in df.columns), None)
        if col is not None:
            out[target] = df[col]
            if target == "speed" and col in ("velocity_smooth", "speed_ms"):
                out[target] = pd.to_numeric(df[col], errors="coerce") * 3.6
            if target == "distance" and col == "distance" and pd.to_numeric(df[col], errors="coerce").max() > 1000:
                out[target] = pd.to_numeric(df[col], errors="coerce") / 1000  # metry -> km
    if "t" not in out:
        out["t"] = np.arange(len(df), dtype=float)  # brak czasu: zakładamy 1 próbka = 1 s

    start_time = None
    t_num = pd.to_numeric(out["t"], errors="coerce")
    if t_num.isna().mean() > 0.5:  # kolumna czasu to daty
        ts = pd.to_datetime(out["t"], errors="coerce", utc=True)
        start_time = ts.min().to_pydatetime()
        out["t"] = (ts - ts.min()).dt.total_seconds()
    else:
        out["t"] = t_num - t_num.min()

    if "power" not in out:
        raise ValueError(
            f"W pliku {name} nie znaleziono kolumny z mocą (oczekiwano jednej z: {', '.join(CSV_ALIASES['power'])})."
        )
    return Activity(name=name, data=to_1hz(out), start_time=start_time, source_format="CSV")


# ---------------------------------------------------------------- przygotowanie

def to_1hz(df: pd.DataFrame) -> pd.DataFrame:
    """Przenosi pomiary na siatkę co 1 s.

    Próbki z tej samej sekundy są uśredniane, krótkie dziury (≤ MAX_INTERPOLATED_GAP_S)
    interpolowane, dłuższe zostają jako NaN z flagą gap=True (pauza, utrata sygnału).
    """
    df = df.dropna(subset=["t"]).copy()
    df["t"] = np.floor(pd.to_numeric(df["t"], errors="coerce")).astype(int)
    for c in CHANNELS:
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df else np.nan
    # tętno 0 zapisuje licznik bez pulsometru – to brak pomiaru, a nie wartość
    df.loc[df["heart_rate"] <= 0, "heart_rate"] = np.nan

    per_s = df.groupby("t")[CHANNELS].mean()
    grid = pd.RangeIndex(0, int(per_s.index.max()) + 1, name="t")
    per_s = per_s.reindex(grid)
    gap = ~grid.isin(df["t"].unique())

    filled = per_s.interpolate(limit=MAX_INTERPOLATED_GAP_S, limit_area="inside")
    # interpolate z limitem częściowo wypełnia też długie dziury – cofamy to
    long_gap = _runs_longer_than(gap, MAX_INTERPOLATED_GAP_S)
    filled[long_gap] = np.nan
    filled["distance"] = per_s["distance"].ffill()  # dystans nie maleje w pauzie

    out = filled.reset_index()
    out["gap"] = gap
    return out


def _runs_longer_than(mask: np.ndarray, n: int) -> np.ndarray:
    """Zaznacza elementy należące do ciągów True dłuższych niż n."""
    mask = np.asarray(mask, dtype=bool)
    result = np.zeros_like(mask)
    i = 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j < len(mask) and mask[j]:
                j += 1
            if j - i > n:
                result[i:j] = True
            i = j
        else:
            i += 1
    return result


def smooth(series: pd.Series, window_s: int) -> pd.Series:
    """Średnia krocząca (wyśrodkowana) – tylko do wyświetlania, oznaczenia dotyczą surowych danych."""
    if window_s <= 1:
        return series
    return series.rolling(window_s, center=True, min_periods=1).mean()


def format_time(seconds: float) -> str:
    """5025 -> '1:23:45', 125 -> '2:05'."""
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def parse_time(text: str) -> int:
    """'1:23:45', '23:45', '125' -> sekundy. Rzuca ValueError przy złym formacie."""
    parts = text.strip().split(":")
    if not parts or not all(p.strip().isdigit() for p in parts) or len(parts) > 3:
        raise ValueError(f"Niepoprawny czas: „{text}”. Użyj formatu mm:ss lub g:mm:ss.")
    value = 0
    for p in parts:
        value = value * 60 + int(p)
    return value


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------- zapis CSV

def csv_bytes(df: pd.DataFrame) -> bytes:
    """CSV, który polski Excel otwiera poprawnie po dwukliku: średnik, przecinek dziesiętny, UTF-8 z BOM."""
    return df.to_csv(index=False, sep=";", decimal=",", float_format="%.2f").encode("utf-8-sig")


def save_csv(df: pd.DataFrame, path) -> None:
    Path(path).write_bytes(csv_bytes(df))


def read_csv_pl(path) -> pd.DataFrame:
    """Odczyt plików zapisanych przez save_csv."""
    return pd.read_csv(path, sep=";", decimal=",", encoding="utf-8-sig")
