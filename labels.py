"""Oznaczenia odcinków treningu: zapis, walidacja, statystyki i eksport.

Każdy trening ma własny plik JSON w folderze z oznaczeniami, np. oznaczenia/2026-10-12_rano.json.
Odcinek opisują sekundy [start_s, end_s) liczone od początku treningu – koniec nie wchodzi do odcinka,
więc dwa sąsiednie odcinki 0–600 i 600–900 się nie nakładają.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from data_io import Activity, base_name, format_time, load_activity, utc_now_iso

SCHEMA_VERSION = 1
DEFAULT_CLASSES = ["rozgrzewka", "jazda spokojna", "tempo", "wysiłek intensywny", "regeneracja"]
# odcinki tych klas to „interwały” w zadaniu 1 (instrukcja oznaczania, sekcja Klasy)
INTERVAL_CLASSES = ("tempo", "wysiłek intensywny")


@dataclass
class Segment:
    start_s: int
    end_s: int  # bez tej sekundy
    label: str
    uncertain: bool = False  # oznaczający nie jest pewny granic lub klasy
    note: str = ""
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    created_at: str = field(default_factory=utc_now_iso)

    @property
    def duration_s(self) -> int:
        return self.end_s - self.start_s


@dataclass
class LabelFile:
    activity_file: str
    file_sha1: str = ""
    start_time: str | None = None
    duration_s: int = 0
    ftp: int | None = None
    annotator: str = ""
    status: str = "w toku"  # „w toku” albo „gotowe”
    notes: str = ""
    classes: list[str] = field(default_factory=lambda: list(DEFAULT_CLASSES))
    segments: list[Segment] = field(default_factory=list)
    updated_at: str = field(default_factory=utc_now_iso)
    schema_version: int = SCHEMA_VERSION

    # ---------------------------------------------------------------- zapis

    def to_json(self) -> str:
        d = asdict(self)
        d["segments"] = sorted(d["segments"], key=lambda s: s["start_s"])
        return json.dumps(d, ensure_ascii=False, indent=2)

    def save(self, path: Path) -> None:
        self.updated_at = utc_now_iso()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(self.to_json(), encoding="utf-8")
        tmp.replace(path)  # atomowo: przerwany zapis nie psuje poprzedniej wersji

    @classmethod
    def load(cls, path: Path) -> "LabelFile":
        d = json.loads(path.read_text(encoding="utf-8"))
        d["segments"] = [Segment(**s) for s in d.get("segments", [])]
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})

    @classmethod
    def for_activity(cls, act: Activity, path: Path, **defaults) -> "LabelFile":
        """Wczytuje istniejące oznaczenia albo tworzy nowe dla treningu."""
        if path.exists():
            lf = cls.load(path)
            lf.duration_s = act.duration_s
            return lf
        return cls(
            activity_file=act.name,
            file_sha1=act.sha1,
            start_time=act.start_time.isoformat() if act.start_time else None,
            duration_s=act.duration_s,
            **defaults,
        )

    # ---------------------------------------------------------------- edycja

    def sorted_segments(self) -> list[Segment]:
        return sorted(self.segments, key=lambda s: s.start_s)

    def overlapping(self, start_s: int, end_s: int) -> list[Segment]:
        return [s for s in self.segments if s.start_s < end_s and start_s < s.end_s]

    def add(self, seg: Segment, overwrite: bool = False) -> None:
        """Dodaje odcinek. Przy overwrite=True przycina lub dzieli odcinki, na które nachodzi."""
        if seg.end_s <= seg.start_s:
            raise ValueError("Koniec odcinka musi być później niż początek.")
        if seg.start_s < 0 or (self.duration_s and seg.end_s > self.duration_s):
            raise ValueError("Odcinek wychodzi poza czas treningu.")
        clash = self.overlapping(seg.start_s, seg.end_s)
        if clash and not overwrite:
            raise OverlapError(clash)
        for old in clash:
            self.segments.remove(old)
            if old.start_s < seg.start_s:  # zostaje kawałek przed nowym
                self.segments.append(_piece(old, old.start_s, seg.start_s))
            if old.end_s > seg.end_s:  # zostaje kawałek po nowym
                self.segments.append(_piece(old, seg.end_s, old.end_s))
        self.segments.append(seg)

    def remove(self, ids: list[str]) -> None:
        self.segments = [s for s in self.segments if s.id not in ids]

    # ---------------------------------------------------------------- pokrycie

    def label_array(self, n: int | None = None) -> np.ndarray:
        """Etykieta dla każdej sekundy treningu ('' = nieoznaczone)."""
        n = n or self.duration_s
        arr = np.full(n, "", dtype=object)
        for s in self.segments:
            arr[s.start_s : min(s.end_s, n)] = s.label
        return arr

    def unlabeled_ranges(self, min_len_s: int = 1) -> list[tuple[int, int]]:
        arr = self.label_array()
        ranges, start = [], None
        for i, v in enumerate(list(arr) + ["#"]):
            if v == "" and start is None:
                start = i
            elif v != "" and start is not None:
                if i - start >= min_len_s:
                    ranges.append((start, i))
                start = None
        return ranges


class OverlapError(ValueError):
    def __init__(self, clash: list[Segment]):
        self.clash = clash
        names = ", ".join(f"{s.label} ({format_time(s.start_s)}–{format_time(s.end_s)})" for s in clash)
        super().__init__(f"Nowy odcinek nachodzi na: {names}.")


def _piece(old: Segment, start_s: int, end_s: int) -> Segment:
    return Segment(start_s=start_s, end_s=end_s, label=old.label, uncertain=old.uncertain, note=old.note)


# ---------------------------------------------------------------- statystyki

def segment_stats(data: pd.DataFrame, start_s: int, end_s: int, ftp: int | None = None) -> dict:
    """Statystyki fragmentu [start_s, end_s) liczone na surowych danych 1 Hz."""
    part = data.iloc[start_s:end_s]
    p = part["power"]
    stats = {
        "czas_s": end_s - start_s,
        "moc_sr_W": _r(p.mean()),
        "moc_max_W": _r(p.max()),
        "NP_W": _r(normalized_power(p)) if end_s - start_s >= 60 else None,
        "kadencja_sr": _r(part["cadence"].mean()),
        "tetno_sr": _r(part["heart_rate"].mean()),
        "tetno_max": _r(part["heart_rate"].max()),
        "predkosc_sr_kmh": _r(part["speed"].mean(), 1),
        "braki_s": int(part["gap"].sum()),
    }
    stats["proc_FTP"] = _r(100 * p.mean() / ftp) if ftp and pd.notna(p.mean()) else None
    return stats


def normalized_power(power: pd.Series) -> float:
    """NP wg Coggana: średnia 30-sekundowa, do czwartej potęgi, średnia, pierwiastek czwartego stopnia."""
    rolled = power.fillna(0).rolling(30, min_periods=30).mean().dropna()
    return float((rolled**4).mean() ** 0.25) if len(rolled) else float("nan")


def _r(x, nd: int = 0):
    if x is None or pd.isna(x):
        return None
    return round(float(x), nd) if nd else int(round(float(x)))


# ---------------------------------------------------------------- eksport

def label_path(labels_dir: Path, activity_name: str) -> Path:
    return labels_dir / (base_name(activity_name) + ".json")


def export_segments(data_dir: Path, labels_dir: Path) -> pd.DataFrame:
    """Jedna tabela: wszystkie odcinki ze wszystkich treningów, ze statystykami."""
    rows = []
    for lf_path in sorted(labels_dir.glob("*.json")):
        lf = LabelFile.load(lf_path)
        act_path = data_dir / lf.activity_file
        act = load_activity(act_path) if act_path.exists() else None
        for s in lf.sorted_segments():
            row = {
                "trening": lf.activity_file,
                "status": lf.status,
                "oznaczajacy": lf.annotator,
                "ftp": lf.ftp,
                "id": s.id,
                "start_s": s.start_s,
                "koniec_s": s.end_s,
                "klasa": s.label,
                "interwal": s.label in INTERVAL_CLASSES,
                "niepewne": s.uncertain,
                "notatka": s.note,
            }
            if act is not None:
                row.update(segment_stats(act.data, s.start_s, s.end_s, lf.ftp))
            rows.append(row)
    return pd.DataFrame(rows)


def export_per_second(data_dir: Path, labels_dir: Path, only_done: bool = True) -> pd.DataFrame:
    """Zbiór „sekunda po sekundzie” do uczenia modeli: dane 1 Hz + kolumna z klasą."""
    frames = []
    for lf_path in sorted(labels_dir.glob("*.json")):
        lf = LabelFile.load(lf_path)
        if only_done and lf.status != "gotowe":
            continue
        act_path = data_dir / lf.activity_file
        if not act_path.exists():
            continue
        act = load_activity(act_path)
        df = act.data.copy()
        df.insert(0, "trening", lf.activity_file)
        df["klasa"] = lf.label_array(len(df))
        df["ftp"] = lf.ftp
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
