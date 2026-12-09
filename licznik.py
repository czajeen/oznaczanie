"""Plan mocy jako plik treningu FIT dla licznika rowerowego.

Każdy fragment planu staje się krokiem treningu, który kończy się po przejechaniu danego dystansu
i ma docelowy przedział mocy. Licznik pokazuje moc docelową, pozostały dystans kroku i ostrzega przy
wyjściu z przedziału. Trening uruchamia się razem z trasą (nawigacją) na starcie trasy.

Format zgodny ze specyfikacją FIT (plik typu workout). Garmin Edge wczytuje go po skopiowaniu do folderu
Garmin/NewFiles. Wahoo przyjmuje treningi z połączonych serwisów (np. TrainingPeaks), a nie z pliku wgranego ręcznie.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd

import trasa

MAX_STEPS = 50  # bezpieczny limit kroków w treningu na licznikach


def workout_sections(plan_table: pd.DataFrame, max_steps: int = MAX_STEPS) -> pd.DataFrame:
    """Fragmenty planu, scalane coraz mocniej, aż zmieszczą się w limicie kroków."""
    min_len, step = 1000, 20
    while True:
        sec = trasa.sections(plan_table, min_len_m=min_len, power_step=step)
        if len(sec) <= max_steps:
            return sec
        min_len *= 1.5
        step += 5


def _step_name(row) -> str:
    return f"km {row.od_km:.1f}-{row.do_km:.1f}"[:15]


def workout_fit(sections: pd.DataFrame, name: str, tolerance_pct: float = 5, min_tolerance_w: float = 8) -> bytes:
    """Plik FIT (trening) z krokami po dystansie i przedziałami mocy w watach."""
    from fit_tool.fit_file_builder import FitFileBuilder
    from fit_tool.profile.messages.file_id_message import FileIdMessage
    from fit_tool.profile.messages.workout_message import WorkoutMessage
    from fit_tool.profile.messages.workout_step_message import WorkoutStepMessage
    from fit_tool.profile.profile_type import FileType, Intensity, Manufacturer, Sport, WorkoutStepDuration, WorkoutStepTarget

    b = FitFileBuilder(auto_define=True, min_string_size=50)
    fid = FileIdMessage()
    fid.type = FileType.WORKOUT
    fid.manufacturer = Manufacturer.DEVELOPMENT.value
    fid.product = 0
    fid.serial_number = 0x2026
    fid.time_created = round(dt.datetime.now(dt.timezone.utc).timestamp() * 1000)
    b.add(fid)

    w = WorkoutMessage()
    w.workout_name = name[:30]
    w.sport = Sport.CYCLING
    w.num_valid_steps = len(sections)
    b.add(w)

    for i, row in enumerate(sections.itertuples()):
        s = WorkoutStepMessage()
        s.message_index = i
        s.workout_step_name = _step_name(row)
        s.duration_type = WorkoutStepDuration.DISTANCE
        s.duration_distance = float((row.do_km - row.od_km) * 1000)
        s.target_type = WorkoutStepTarget.POWER
        s.target_value = 0  # 0 = własny przedział zamiast strefy
        tol = max(min_tolerance_w, row.moc_W * tolerance_pct / 100)
        # moc bezwzględna w watach jest w FIT zapisana z przesunięciem o 1000 (0–1000 to % FTP)
        s.custom_target_power_low = int(round(max(0, row.moc_W - tol))) + 1000
        s.custom_target_power_high = int(round(row.moc_W + tol)) + 1000
        s.intensity = Intensity.ACTIVE
        s.notes = f"nachylenie {row.nachylenie_sr:.1f}%, cel {row.moc_W:.0f} W"
        b.add(s)
    return b.build().to_bytes()


def read_workout(raw: bytes) -> pd.DataFrame:
    """Odczyt pliku treningu (do sprawdzenia, co zobaczy licznik)."""
    from garmin_fit_sdk import Decoder, Stream

    msgs, errors = Decoder(Stream.from_byte_array(bytearray(raw))).read()
    if errors:
        raise ValueError(f"Błąd w pliku FIT: {errors[0]}")
    rows = []
    for s in msgs.get("workout_step_mesgs", []):
        rows.append({
            "krok": s.get("message_index"), "nazwa": s.get("wkt_step_name"), "czas_trwania": s.get("duration_type"),
            "dystans_m": s.get("duration_distance"), "cel": s.get("target_type"),
            "moc_od_W": (s.get("custom_target_power_low") or 0) - 1000, "moc_do_W": (s.get("custom_target_power_high") or 0) - 1000,
            "uwagi": s.get("notes"),
        })
    return pd.DataFrame(rows)
