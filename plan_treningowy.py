"""Plan treningowy pod konkretną trasę i czas.

1. Wymagania: z modelu fizycznego trasy – jakie FTP pozwala przejechać trasę w zadanym czasie, jeśli moc
   rozkłada się optymalnie (plan zmienny) i intensywność (IF = NP / FTP) nie przekracza poziomu możliwego
   do utrzymania przez tyle godzin.
2. Prognoza: realny przyrost FTP w dostępnym czasie (zależny od obecnej formy) i czas, jaki da to na trasie.
3. Plan: fazy jak w planach periodyzowanych (baza, budowa, przygotowanie specjalne, odpoczynek przed startem),
   co czwarty tydzień lżejszy, konkretne treningi w % FTP dzień po dniu i prognoza formy (CTL/ATL/TSB).
4. Dopasowanie (adapt_plan): po każdym wgranym treningu plan jest przeliczany – ocena wykonania treningu
   (krzywa mocy wobec celu), nowe FTP z testu lub z mocnej jazdy, poziom trudności kolejnych treningów,
   przeniesienie pominiętych treningów, lżejsze dni przy dużym zmęczeniu i objętość dopasowana do
   faktycznie wykonywanej.

Reguły dopasowania są jawne (bez uczenia maszynowego); wartości przyrostu FTP to orientacyjne zakresy.
"""

from __future__ import annotations

import datetime as dt
import io
import zipfile
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import trasa
from model_fizyczny import Rider

# ---------------------------------------------------------------- intensywność możliwa do utrzymania

# orientacyjny najwyższy IF (NP / FTP) dla wysiłku o danej długości u wytrenowanego amatora
_IF_POINTS = [(1, 1.00), (2, 0.90), (3, 0.84), (4, 0.79), (5, 0.75), (6, 0.72), (8, 0.67), (10, 0.63), (12, 0.60)]


def sustainable_if(hours: float) -> float:
    h, v = zip(*_IF_POINTS)
    return float(np.interp(hours, h, v))


# ---------------------------------------------------------------- szybki solver trasy

class RouteSolver:
    """Plan zmienny dla dowolnego czasu i limitu mocy bez przeliczania fizyki za każdym razem:
    czasy odcinków liczone raz dla siatki mocy 0–1000 W, limit mocy to maska kolumn."""

    def __init__(self, route: trasa.Route, rider: Rider, k: float = 1.0, step_w: float = 4.0):
        self.seg = route.segments
        self.k = k
        self.grid = np.arange(0, 1000 + step_w, step_w)  # moc fizyczna
        self.T = np.stack([trasa.times_for_power(max(p, 1.0), self.seg, rider) for p in self.grid], axis=1)
        self.P4 = self.grid**4

    def _solve(self, lam: float, cap_phys: float):
        cols = self.grid <= cap_phys
        cost = self.T[:, cols] * (self.P4[cols] + lam)
        idx = np.argmin(cost, axis=1)
        t = self.T[:, cols][np.arange(len(self.seg)), idx]
        p = self.grid[cols][idx]
        return p, t

    def _np(self, p, t) -> float:
        return float((np.sum(t * (p / self.k) ** 4) / np.sum(t)) ** 0.25)  # w jednostkach licznika

    def min_time(self, cap_meter: float) -> float:
        return float(self.T[:, self.grid <= cap_meter * self.k][:, -1].sum())

    def plan_for_time(self, target_s: float, cap_meter: float):
        """(moc licznika na odcinkach, czasy, NP) dla zadanego czasu albo None, gdy czas nieosiągalny."""
        cap = cap_meter * self.k
        if self.min_time(cap_meter) > target_s:
            return None
        lo, hi = 0.0, 1.0
        while self._solve(hi, cap)[1].sum() > target_s and hi < 1e30:
            hi *= 4
        for _ in range(60):
            mid = (lo + hi) / 2
            if self._solve(mid, cap)[1].sum() > target_s:
                lo = mid
            else:
                hi = mid
        p, t = self._solve(hi, cap)
        return p / self.k, t, self._np(p, t)

    def required_ftp(self, target_s: float, pmax_pct: float = 1.0) -> float | None:
        """Najniższe FTP (licznika), przy którym czas jest osiągalny z IF ≤ sustainable_if i mocą ≤ pmax_pct·FTP."""
        need_if = sustainable_if(target_s / 3600)

        def ok(ftp):
            r = self.plan_for_time(target_s, ftp * pmax_pct)
            return r is not None and r[2] <= need_if * ftp

        lo, hi = 50.0, 900.0
        if not ok(hi):
            return None
        for _ in range(30):
            mid = (lo + hi) / 2
            if ok(mid):
                hi = mid
            else:
                lo = mid
        return hi

    def finish_time(self, ftp: float, pmax_pct: float = 1.0) -> float:
        """Czas przejazdu przy danym FTP: najkrótszy czas, w którym NP planu mieści się w IF możliwym dla tego czasu."""
        cap = ftp * pmax_pct

        def feasible(T):
            r = self.plan_for_time(T, cap)
            return r is not None and r[2] <= sustainable_if(T / 3600) * ftp

        lo, hi = self.min_time(cap) * 1.0001, self.min_time(cap) * 6
        while not feasible(hi) and hi < 72 * 3600:
            hi *= 1.5
        for _ in range(40):
            mid = (lo + hi) / 2
            if feasible(mid):
                hi = mid
            else:
                lo = mid
        return hi

    def climb_pct(self, target_s: float, ftp: float, pmax_pct: float = 1.0) -> float:
        """Typowa moc na podjazdach (nachylenie > 4%) w planie, jako % FTP – do treningów specjalnych."""
        r = self.plan_for_time(target_s, ftp * pmax_pct)
        if r is None:
            return 90.0
        p, t, _ = r
        m = self.seg["grade"].to_numpy() > 4
        return float(np.average(p[m], weights=t[m]) / ftp * 100) if m.any() else float(np.average(p, weights=t) / ftp * 100)


# ---------------------------------------------------------------- przyrost FTP

def ftp_gain_scenarios(weeks: int, ctl: float | None) -> dict[str, float]:
    """Orientacyjny przyrost FTP [%] po planie. Im wyższa obecna forma (CTL), tym mniejszy zapas.
    Wartości to typowe zakresy dla amatorów trenujących regularnie ze strukturą; pełny efekt po ok. 12 tygodniach."""
    if ctl is None or ctl < 30:
        base = (5.0, 10.0, 15.0)
    elif ctl < 60:
        base = (3.0, 6.0, 10.0)
    else:
        base = (1.0, 3.0, 6.0)
    f = min(weeks / 12, 1.25)
    return {"ostrożnie": base[0] * f, "typowo": base[1] * f, "optymistycznie": base[2] * f}


# ---------------------------------------------------------------- treningi

@dataclass
class Workout:
    name: str
    kind: str  # wytrzymałość, sweet spot, tempo, próg, VO2max, podjazdy, aktywacja, regeneracja, start
    steps: list[tuple[int, float, str]] = field(default_factory=list)  # (sekundy, % FTP, opis)
    note: str = ""
    outdoor: bool = False

    @property
    def duration_s(self) -> int:
        return int(sum(s[0] for s in self.steps))

    @property
    def tss(self) -> float:
        # przybliżenie NP odcinkami stałej mocy: TSS = Σ czas · IF² / 3600 · 100
        return float(sum(d * (p / 100) ** 2 for d, p, _ in self.steps) / 36)


def _warm(minutes=15):
    m = minutes * 60
    return [(m // 3, 50, "rozgrzewka"), (m // 3, 60, "rozgrzewka"), (m - 2 * (m // 3), 70, "rozgrzewka")]


def _cool(minutes=10):
    return [(minutes * 60, 50, "schłodzenie")]


def intervals(name, kind, reps, on_min, on_pct, off_min, off_pct=55, note="", warm=15, cool=10) -> Workout:
    steps = _warm(warm)
    for i in range(reps):
        steps.append((int(on_min * 60), on_pct, f"powtórzenie {i + 1}/{reps}"))
        if i < reps - 1:
            steps.append((int(off_min * 60), off_pct, "przerwa"))
    steps += _cool(cool)
    desc = f"{reps} × {_fmt_min(on_min)} na {on_pct:.0f}% FTP, przerwy {_fmt_min(off_min)}"
    return Workout(name, kind, steps, note=(desc + (f". {note}" if note else "")))


def endurance(minutes: float, pct: float = 65, name="Wytrzymałość", outdoor=False, note="") -> Workout:
    m = int(minutes * 60)
    steps = [(min(600, m // 6), 55, "rozgrzewka"), (m - min(600, m // 6) - min(300, m // 10), pct, "jazda równa"),
             (min(300, m // 10), 50, "schłodzenie")]
    return Workout(name, "wytrzymałość", steps, outdoor=outdoor,
                   note=note or f"{_fmt_min(minutes)} równo na {pct:.0f}% FTP (strefa 2), kadencja swobodna")


def long_ride_with_efforts(minutes: float, reps: int, on_min: float, on_pct: float, kind: str, label: str) -> Workout:
    total = int(minutes * 60)
    work = int(reps * on_min * 60)
    rest = max(total - work - 900, reps * 600)
    gap = rest // (reps + 1)
    steps = _warm(15)
    for i in range(reps):
        steps.append((gap, 65, "jazda równa"))
        steps.append((int(on_min * 60), on_pct, f"{label} {i + 1}/{reps}"))
    steps.append((gap, 65, "jazda równa"))
    steps += _cool(10)
    return Workout(f"Długa jazda: {reps} × {_fmt_min(on_min)} {label}", kind, steps, outdoor=True,
                   note=f"{_fmt_min(minutes)} w strefie 2, w tym {reps} × {_fmt_min(on_min)} na {on_pct:.0f}% FTP "
                        f"({'najlepiej na prawdziwych podjazdach' if kind == 'podjazdy' else 'równo, bez zrywów'}). "
                        "Ćwicz jedzenie i picie jak na starcie: ok. 60–90 g węglowodanów na godzinę.")


def _fmt_min(m: float) -> str:
    if m < 1:
        return f"{int(m * 60)} s"
    return f"{m:.0f} min" if m < 90 or m % 60 else f"{m / 60:.0f} h"


# progresje: kolejne tygodnie fazy biorą kolejne pozycje (trudniejsze)
def base_quality_a(i):
    opts = [(3, 10), (3, 12), (4, 10), (2, 20), (3, 15), (2, 25)]
    r, m = opts[min(i, len(opts) - 1)]
    return intervals(f"Sweet spot {r}×{m}", "sweet spot", r, m, 90, 5, note="Tuż poniżej progu: duży bodziec przy umiarkowanym zmęczeniu.")


def base_quality_b(i):
    opts = [(3, 15), (2, 20), (3, 20), (2, 30), (1, 60)]
    r, m = opts[min(i, len(opts) - 1)]
    return intervals(f"Tempo {r}×{m}", "tempo", r, m, 80, 5, note="Równo, kadencja 85–95.")


def build_quality_a(i):
    opts = [(4, 8), (3, 10), (3, 12), (2, 15), (2, 20)]
    r, m = opts[min(i, len(opts) - 1)]
    return intervals(f"Próg {r}×{m}", "próg", r, m, 100, m / 2, note="Na FTP: ma być ciężko, ale do utrzymania do końca.")


def build_quality_b(i):
    opts = [(5, 3, 115), (5, 4, 112), (6, 4, 112), (4, 5, 110), (6, 3, 118)]
    r, m, p = opts[min(i, len(opts) - 1)]
    return intervals(f"VO2max {r}×{m}", "VO2max", r, m, p, m, off_pct=50, note="Bardzo ciężko; przerwy równe pracy.")


def special_quality_a(i, climbing: bool, climb_pct: float):
    if climbing:
        opts = [(3, 15), (3, 18), (2, 25), (3, 20)]
        r, m = opts[min(i, len(opts) - 1)]
        p = float(np.clip(climb_pct + 3, 85, 95))
        return intervals(f"Podjazdy {r}×{m}", "podjazdy", r, m, p, 6,
                         note="Niska kadencja 65–75 obr/min, jak na długim podjeździe. Na zewnątrz: prawdziwe podjazdy.")
    opts = [(2, 30), (3, 20), (2, 40)]
    r, m = opts[min(i, len(opts) - 1)]
    return intervals(f"Sweet spot długi {r}×{m}", "sweet spot", r, m, 88, 5)


def special_quality_b(i):
    return intervals("VO2max podtrzymanie 4×4", "VO2max", 4, 4, 112, 4, off_pct=50,
                     note="Krótko i mocno, żeby nie stracić „góry” przed startem.")


def ftp_test():
    w = Workout("Test FTP 20 min", "test", _warm(15) + [
        (60, 110, "przyspieszenie"), (120, 55, "przerwa"), (60, 110, "przyspieszenie"), (300, 55, "przerwa"),
        (300, 120, "5 min mocno"), (600, 50, "przerwa"), (1200, 105, "20 min na maksa")] + _cool(10))
    w.note = ("20 min najmocniej, jak się da, równym tempem (pierwsze 5 min ostrożnie). "
              "Nowe FTP = 0,95 × średnia moc z 20 min – wpisz je w panelu, a plan i prognozy się przeliczą.")
    return w


def recovery_activation():
    return intervals("Aktywacja 3×5", "aktywacja", 3, 5, 90, 5, warm=10, cool=10, note="Lekki tydzień: tylko przypomnienie tempa.")


def openers():
    w = Workout("Rozruch przedstartowy", "aktywacja", _warm(15) + [
        (60, 110, "przyspieszenie 1/3"), (120, 55, "przerwa"), (60, 110, "przyspieszenie 2/3"), (120, 55, "przerwa"),
        (60, 110, "przyspieszenie 3/3"), (300, 60, "przerwa"), (30, 150, "sprint 1/2"), (150, 55, "przerwa"),
        (30, 150, "sprint 2/2")] + _cool(10))
    w.note = "Krótko: 3 × 1 min na 110% i 2 sprinty po 30 s. Nogi mają być „otwarte”, nie zmęczone."
    return w


# ---------------------------------------------------------------- plan

PHASE_NAMES = {"baza": "Baza", "budowa": "Budowa", "specjalny": "Przygotowanie specjalne", "odpoczynek": "Odpoczynek przed startem"}
PHASE_COLORS = {"baza": "#3A86FF", "budowa": "#E8622C", "specjalny": "#9B5DE5", "odpoczynek": "#2BA84A"}
DAY_PATTERNS = {3: [1, 3, 5], 4: [1, 3, 5, 6], 5: [1, 2, 3, 5, 6], 6: [1, 2, 3, 4, 5, 6]}
WEEKDAYS = ["pon", "wt", "śr", "czw", "pt", "sob", "nd"]


@dataclass
class PlanInput:
    start: dt.date  # poniedziałek pierwszego tygodnia
    event: dt.date
    ftp: float
    hours_now: float  # obecnie godzin tygodniowo
    hours_max: float  # dostępne godzin tygodniowo
    days: int  # dni treningowe w tygodniu
    event_hours: float  # przewidywany czas startu
    climbing: bool  # trasa górska
    climb_pct: float  # moc na podjazdach w planie startu, % FTP
    event_if: float  # IF startu
    intensity: float = 1.0  # mnożnik mocy w treningach jakościowych (dopasowanie po treningach)
    adapt_from: dt.date | None = None  # od tego dnia obowiązują intensity i hours_cap
    hours_cap: float | None = None  # górny limit godzin tygodniowo wynikający z realizacji planu


def phases(n_weeks: int) -> list[str]:
    if n_weeks <= 1:
        return ["odpoczynek"][:n_weeks]
    taper = 1
    special = int(np.clip(round(n_weeks * 0.25), 1, 4)) if n_weeks >= 4 else max(0, n_weeks - taper)
    rest = n_weeks - taper - special
    build = int(round(rest * 0.45))
    base = rest - build
    return ["baza"] * base + ["budowa"] * build + ["specjalny"] * special + ["odpoczynek"] * taper


def _fit_long(long_h: float, target_h: float, qa: Workout, qb: Workout) -> float:
    """Długa jazda mieści się w tygodniowym limicie godzin (gdy czasu mało, jest krótsza – min. 75 min)."""
    return min(long_h, max(1.25, target_h - (qa.duration_s + qb.duration_s) / 3600))


def build_plan(pi: PlanInput) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(tygodnie, treningi). Treningi: data, dzień, tydzień, faza, Workout."""
    start = pi.start - dt.timedelta(days=pi.start.weekday())
    n_weeks = max(1, (pi.event - start).days // 7 + 1)
    ph = phases(n_weeks)
    days = DAY_PATTERNS[int(np.clip(pi.days, 3, 6))]
    long_cap_special = min(5.0, max(2.5, 0.6 * pi.event_hours))
    weeks, rows = [], []
    load_idx = {"baza": 0, "budowa": 0, "specjalny": 0}
    hours = max(2.0, pi.hours_now)
    since_recovery = 0
    for w in range(n_weeks):
        phase = ph[w]
        wk_start = start + dt.timedelta(weeks=w)
        is_taper = phase == "odpoczynek"
        # co czwarty tydzień lżejszy; nie tuż przed odpoczynkiem przedstartowym
        recovery = (not is_taper and since_recovery == 3 and w < n_weeks - 2)
        if recovery:
            target_h, since_recovery = 0.6 * hours, 0
        elif is_taper:
            target_h = 0.45 * hours
        else:
            hours = min(pi.hours_max, hours * 1.07) if w > 0 else min(pi.hours_max, hours)
            target_h, since_recovery = hours, since_recovery + 1
        if pi.hours_cap and pi.adapt_from and wk_start + dt.timedelta(days=6) >= pi.adapt_from:
            hours = min(hours, pi.hours_cap)
            target_h = min(target_h, pi.hours_cap)

        plan_days = []
        if is_taper:
            ev_wd = pi.event.weekday()
            for d_, wo in [(1, openers()), (3, endurance(45, 62, "Wytrzymałość krótko")), (ev_wd - 1, openers())]:
                if 0 <= d_ < ev_wd:
                    plan_days.append((d_, wo))
            plan_days.append((ev_wd, Workout("START", "start", [(int(pi.event_hours * 3600), pi.event_if * 100, "start")],
                                             note="Jedź według planu z zakładki „Plan trasy”.", outdoor=True)))
        elif recovery:
            q = [recovery_activation(), endurance(60, 60, "Wytrzymałość lekka")]
            for j, d_ in enumerate(days):
                if j < 2:
                    plan_days.append((d_, q[j]))
                else:
                    plan_days.append((d_, endurance(max(45, target_h * 60 / len(days)), 62, "Wytrzymałość lekka")))
        else:
            i = load_idx[phase]
            load_idx[phase] += 1
            if phase == "baza":
                qa, qb = (ftp_test() if w == 0 else base_quality_a(i - 1)), base_quality_b(i)
                long_h = min(3.5, max(1.5, 0.38 * target_h))
                long_h = _fit_long(long_h, target_h, qa, qb)
                long_wo = endurance(long_h * 60, 65, "Długa jazda", outdoor=True)
            elif phase == "budowa":
                qa, qb = (ftp_test() if i == 0 else build_quality_a(i - 1)), build_quality_b(i)
                long_h = min(4.0, max(2.0, 0.38 * target_h))
                long_h = _fit_long(long_h, target_h, qa, qb)
                long_wo = long_ride_with_efforts(long_h * 60, 3, 15, 80, "tempo", "tempo")
            else:
                qa, qb = special_quality_a(i, pi.climbing, pi.climb_pct), special_quality_b(i)
                long_h = min(long_cap_special, max(2.5, 0.45 * target_h)) + 0.5 * i
                long_h = min(long_h, long_cap_special)
                long_h = _fit_long(long_h, target_h, qa, qb)
                if pi.climbing:
                    long_wo = long_ride_with_efforts(long_h * 60, 3 + min(i, 2), 20, float(np.clip(pi.climb_pct, 75, 92)),
                                                     "podjazdy", "podjazd w tempie startu")
                else:
                    long_wo = long_ride_with_efforts(long_h * 60, 2, 30, float(np.clip(pi.event_if * 100 + 5, 70, 88)),
                                                     "tempo", "tempo startowe")
            fixed = {1: qa, 3: qb, 5: long_wo}
            rest_days = [d_ for d_ in days if d_ not in fixed]
            used = sum(fixed[d_].duration_s for d_ in fixed if d_ in days) / 3600
            left = max(0.0, target_h - used)
            # pozostały czas na jazdy wytrzymałościowe, każda co najmniej 45 min (jeśli czasu mało – mniej jazd)
            n_end = min(len(rest_days), int(left // 0.75))
            per = left / n_end if n_end else 0
            for d_ in days:
                if d_ in fixed:
                    plan_days.append((d_, fixed[d_]))
                elif d_ in rest_days[:n_end]:
                    plan_days.append((d_, endurance(min(per, 2.5) * 60, 65)))

        for d_, wo in plan_days:
            date = wk_start + dt.timedelta(days=d_)
            if date < pi.start or date > pi.event:
                continue
            if pi.adapt_from and date >= pi.adapt_from:
                wo = scale_workout(wo, pi.intensity)
            rows.append({"data": date, "dzien": WEEKDAYS[d_], "tydzien": w + 1, "faza": phase, "trening": wo})
        wk = [r for r in rows if r["tydzien"] == w + 1]
        tr = [r for r in wk if r["trening"].kind != "start"]
        weeks.append({"tydzien": w + 1, "od": wk_start, "faza": phase, "lekki": recovery,
                      "godziny": sum(r["trening"].duration_s for r in tr) / 3600,
                      "tss": sum(r["trening"].tss for r in tr), "treningi": len(tr)})
    return pd.DataFrame(weeks), pd.DataFrame(rows)


def weeks_table(W: pd.DataFrame, R: pd.DataFrame) -> pd.DataFrame:
    """Godziny, TSS i liczba treningów w tygodniach po zmianach w planie."""
    W = W.copy()
    tr = R[R["trening"].map(lambda w: w.kind != "start")]
    g = tr.groupby("tydzien")
    W["godziny"] = W["tydzien"].map(g["trening"].apply(lambda x: sum(w.duration_s for w in x) / 3600)).fillna(0)
    W["tss"] = W["tydzien"].map(g["trening"].apply(lambda x: sum(w.tss for w in x))).fillna(0)
    W["treningi"] = W["tydzien"].map(g.size()).fillna(0).astype(int)
    return W


def project_load(workouts: pd.DataFrame, start: dt.date, ctl0: float, atl0: float) -> pd.DataFrame:
    """Prognoza CTL / ATL / TSB dzień po dniu, jeśli plan zostanie wykonany."""
    days = pd.date_range(start, workouts["data"].max(), freq="D")
    tss = pd.Series(0.0, index=days)
    for r in workouts.itertuples():
        tss[pd.Timestamp(r.data)] += r.trening.tss
    a42, a7 = 1 - np.exp(-1 / 42), 1 - np.exp(-1 / 7)
    ctl, atl, out = ctl0, atl0, []
    for d, v in tss.items():
        tsb = ctl - atl
        ctl += a42 * (v - ctl)
        atl += a7 * (v - atl)
        out.append((d, v, ctl, atl, tsb))
    return pd.DataFrame(out, columns=["data", "tss", "ctl", "atl", "tsb"])


# ---------------------------------------------------------------- eksport

def workout_fit(wo: Workout) -> bytes:
    """Trening jako plik FIT: kroki czasowe z przedziałem mocy w % FTP (licznik przelicza na waty według swojego FTP)."""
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
    fid.serial_number = 0x2027
    fid.time_created = round(dt.datetime.now(dt.timezone.utc).timestamp() * 1000)
    b.add(fid)
    w = WorkoutMessage()
    w.workout_name = wo.name[:30]
    w.sport = Sport.CYCLING
    w.num_valid_steps = len(wo.steps)
    b.add(w)
    for i, (sec, pct, label) in enumerate(wo.steps):
        s = WorkoutStepMessage()
        s.message_index = i
        s.workout_step_name = label[:15]
        s.duration_type = WorkoutStepDuration.TIME
        s.duration_time = float(sec)
        s.target_type = WorkoutStepTarget.POWER
        s.target_value = 0
        tol = 3 if pct < 100 else 4
        s.custom_target_power_low = int(round(max(1, pct - tol)))  # 0–1000 = % FTP
        s.custom_target_power_high = int(round(pct + tol))
        s.intensity = Intensity.WARMUP if label == "rozgrzewka" else (
            Intensity.COOLDOWN if label == "schłodzenie" else (Intensity.REST if label == "przerwa" else Intensity.ACTIVE))
        b.add(s)
    return b.build().to_bytes()


def plan_zip(workouts: pd.DataFrame, plan_csv: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("plan.csv", plan_csv)
        for r in workouts.itertuples():
            if r.trening.kind == "start":
                continue
            safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in r.trening.name)[:40]
            zf.writestr(f"{r.data:%Y-%m-%d}_{r.dzien}_{safe}.fit", workout_fit(r.trening))
    return buf.getvalue()


# ---------------------------------------------------------------- dopasowanie po treningach

MAIN_SKIP = {"rozgrzewka", "schłodzenie", "przerwa", "przyspieszenie", "5 min mocno"}
FIXED_KINDS = {"wytrzymałość", "test", "start", "aktywacja", "regeneracja"}
STATUS_ICON = {"łatwo": "🟢", "zaliczony": "✅", "z trudem": "🟡", "niezaliczony": "🔴", "częściowo": "🟠",
               "pominięty": "⚪", "wykonany": "✅", "test": "🎯", "nieplanowany": "➕", "zaplanowany": "",
               "przeniesiony": "↪️", "zmieniony": "🔧"}
INTENSITY_RANGE = (0.92, 1.05)


def scale_workout(wo: Workout, f: float) -> Workout:
    """Ta sama struktura treningu, mocniejsze lub słabsze odcinki główne (poziom trudności)."""
    if abs(f - 1) < 1e-3 or wo.kind in FIXED_KINDS:
        return wo
    steps = [(d, round(p * f, 1) if lab not in MAIN_SKIP and p >= 76 else p, lab) for d, p, lab in wo.steps]
    note = f"{wo.note} Odcinki główne: {f:.0%} wersji wyjściowej (dopasowanie do wykonanych treningów)."
    return Workout(wo.name, wo.kind, steps, note.strip(), wo.outdoor)


def key_effort(wo: Workout) -> tuple[int, float] | None:
    """Najważniejszy odcinek treningu: najmocniejszy krok główny (≥ 76% FTP) – (sekundy, % FTP)."""
    main = [(d, p) for d, p, lab in wo.steps if lab not in MAIN_SKIP and p >= 76 and d >= 60]
    return max(main, key=lambda x: (x[1], x[0])) if main else None


def mmp_at(mmp: dict, seconds: float) -> float | None:
    """Najlepsza moc z danej długości – interpolacja krzywej mocy w skali logarytmicznej czasu."""
    if not isinstance(mmp, dict) or not mmp:
        return None
    pts = sorted((int(k), float(v)) for k, v in mmp.items() if v and v == v)
    if not pts or seconds > pts[-1][0]:
        return None
    if seconds <= pts[0][0]:
        return pts[0][1]
    for (d0, p0), (d1, p1) in zip(pts, pts[1:]):
        if d0 <= seconds <= d1:
            a = (np.log(seconds) - np.log(d0)) / (np.log(d1) - np.log(d0))
            return p0 + a * (p1 - p0)
    return None


def evaluate(wo: Workout, ride: dict | None, ftp: float) -> tuple[str, str, float | None]:
    """(status, opis, stosunek wykonania do celu) dla zaplanowanego treningu i dopasowanej jazdy."""
    if ride is None:
        return "pominięty", "brak jazdy tego dnia", None
    t_ratio = (ride.get("czas_s") or 0) / max(wo.duration_s, 1)
    if wo.kind == "test":
        m20 = mmp_at(ride.get("mmp"), 1200)
        if m20:
            return "test", f"20 min: {m20:.0f} W → FTP = 0,95 × {m20:.0f} = {0.95 * m20:.0f} W", None
        return "częściowo", "test bez pomiaru mocy z 20 min", None
    ke = key_effort(wo)
    if ke and ride.get("mmp"):
        dur, pct = ke
        need = pct / 100 * ftp
        got = mmp_at(ride["mmp"], dur)
        if got is None:
            return "niezaliczony", f"brak {dur // 60} min wysiłku w jeździe", 0.0
        r = got / need
        txt = f"najlepsze {dur // 60} min: {got:.0f} W wobec celu {need:.0f} W ({r:.0%})"
        if t_ratio < 0.6:
            return "częściowo", f"{txt}, ale jazda krótsza niż plan ({t_ratio:.0%})", r
        if r >= 1.05:
            return "łatwo", txt, r
        if r >= 0.97:
            return "zaliczony", txt, r
        if r >= 0.92:
            return "z trudem", txt, r
        return "niezaliczony", txt, r
    if t_ratio >= 0.8:
        return ("zaliczony" if ride.get("mmp") else "wykonany"), f"czas {t_ratio:.0%} planu", t_ratio
    return "częściowo", f"czas {t_ratio:.0%} planu", t_ratio


def ftp_from_ride(ride: dict) -> tuple[float | None, str]:
    """Szacunek FTP z jazdy niebędącej testem: 0,95 × 20 min lub 0,90 × 10 min (ostrożnie, tylko w górę)."""
    m20, m10 = mmp_at(ride.get("mmp"), 1200), mmp_at(ride.get("mmp"), 600)
    cands = [(0.95 * m20, f"0,95 × najlepsze 20 min ({m20:.0f} W)")] if m20 else []
    if m10:
        cands.append((0.90 * m10, f"0,90 × najlepsze 10 min ({m10:.0f} W)"))
    return max(cands) if cands else (None, "")


@dataclass
class Adaptation:
    ftp: float  # aktualne FTP po testach i mocnych jazdach
    ftp_history: list  # [(data, FTP, źródło)]
    intensity: float  # poziom trudności kolejnych treningów
    ctl: float  # forma na dziś (z faktycznych jazd)
    atl: float
    compliance: float | None  # wykonany / zaplanowany TSS z ostatnich 14 dni
    hours_cap: float | None
    adapt_from: dt.date  # pierwszy dzień przeliczonej części planu
    log: list  # [(data, opis zmiany)]
    history: pd.DataFrame  # faktyczne CTL/ATL/TSB od początku planu do dziś
    extra: pd.DataFrame  # jazdy spoza planu


def _ride_day(r) -> dt.date:
    return pd.Timestamp(r["start"]).date()


def _slot_for_moved(fut: list[dict], first: dt.date, last: dt.date):
    """Miejsce na pominięty trening jakościowy w bieżącym tygodniu: zwykła jazda wytrzymałościowa, która nie sąsiaduje
    z innym treningiem jakościowym; potem wolny dzień bez takiego sąsiedztwa; na końcu dowolna jazda wytrzymałościowa
    (długa sobotnia jazda tylko w ostateczności). Zwraca wpis planu, datę wolnego dnia albo None."""
    hard = {x["data"] for x in fut if x["trening"].kind not in FIXED_KINDS or x["status"] == "przeniesiony"}
    busy = {x["data"] for x in fut}

    def calm(d):
        return (d - dt.timedelta(days=1)) not in hard and (d + dt.timedelta(days=1)) not in hard

    endu = [x for x in fut if first <= x["data"] <= last and x["trening"].kind == "wytrzymałość"
            and x["status"] == "zaplanowany"]
    short = [x for x in endu if not x["trening"].outdoor]
    days_free = [first + dt.timedelta(days=i) for i in range((last - first).days + 1)]
    days_free = [d for d in days_free if d not in busy]
    for cand in ([x for x in short if calm(x["data"])], [d for d in days_free if calm(d)]):
        if cand:
            return cand[0]
    return (short or days_free or endu or [None])[0]


def adapt_plan(pi: PlanInput, rides: pd.DataFrame, today: dt.date) -> tuple[pd.DataFrame, pd.DataFrame, Adaptation]:
    """Plan przeliczony po wykonanych treningach.

    Przeszłe dni: zaplanowany trening (w wersji obowiązującej wtedy), dopasowana jazda i ocena wykonania.
    Przyszłe dni: plan zbudowany od nowa z aktualnym FTP, poziomem trudności, limitem godzin
    i formą, z przeniesionymi pominiętymi treningami i lżejszymi dniami przy dużym zmęczeniu."""
    W0, R0 = build_plan(pi)
    rides = rides.copy()
    rides = rides[rides["start"].notna()]
    rides["dzien"] = rides.apply(_ride_day, axis=1)
    window = rides[(rides["dzien"] >= pi.start) & (rides["dzien"] <= min(today, pi.event))]
    rides_by_day: dict[dt.date, list[dict]] = {}
    for r in window.sort_values("start").to_dict("records"):
        rides_by_day.setdefault(r["dzien"], []).append(r)
    done_today = today in rides_by_day
    adapt_from = today + dt.timedelta(days=1) if done_today else today

    past = R0[R0["data"] < adapt_from].sort_values("data").to_dict("records")
    planned_days = {r["data"] for r in past}
    used: set[int] = set()

    def take(day):
        cand = [r for r in rides_by_day.get(day, []) if id(r) not in used]
        if not cand:
            return None
        best = max(cand, key=lambda r: (r.get("tss") or 0, r.get("czas_s") or 0))
        used.add(id(best))
        return best

    # dopasowanie: najpierw ten sam dzień, potem dzień obok, jeśli tamtego dnia nic nie było w planie
    match = {}
    for i, r in enumerate(past):
        match[i] = take(r["data"])
    for i, r in enumerate(past):
        if match[i] is None:
            for dd in (1, -1):
                day = r["data"] + dt.timedelta(days=dd)
                if day not in planned_days and day < adapt_from:
                    match[i] = take(day)
                    if match[i]:
                        break

    ftp, f = float(pi.ftp), 1.0
    ftp_hist = [(pi.start, ftp, "wartość początkowa")]
    log: list[tuple[dt.date, str]] = []
    rows = []
    by_day = {}
    for i, r in enumerate(past):
        by_day.setdefault(r["data"], []).append(i)
    days_sorted = sorted(set(list(by_day) + list(rides_by_day)))
    for day in days_sorted:
        if day >= adapt_from and day not in rides_by_day:
            continue
        for i in by_day.get(day, []):
            r = past[i]
            wo = scale_workout(r["trening"], f)
            ride = match[i]
            status, txt, ratio = evaluate(wo, ride, ftp)
            rows.append({**r, "trening": wo, "status": status, "wynik": txt,
                         "jazda": (ride or {}).get("nazwa") or (ride or {}).get("plik", ""),
                         "tss_wyk": (ride or {}).get("tss")})
            if status == "test":
                new = 0.95 * mmp_at(ride["mmp"], 1200)
                if abs(new - ftp) >= 1:
                    log.append((day, f"Test FTP: {ftp:.0f} → {new:.0f} W. Poziom trudności wraca do 100%."))
                ftp, f = new, 1.0
                ftp_hist.append((day, ftp, "test 20 min"))
            elif ratio is not None and key_effort(wo) and status != "częściowo" and wo.kind not in FIXED_KINDS:
                old = f
                f += {"łatwo": 0.015, "zaliczony": 0.005, "z trudem": -0.01, "niezaliczony": -0.03}.get(status, 0)
                f = float(np.clip(f, *INTENSITY_RANGE))
                if status in ("łatwo", "z trudem", "niezaliczony") and abs(f - old) > 1e-3:
                    log.append((day, f"{wo.name}: {status} ({ratio:.0%} celu) – trudność kolejnych treningów "
                                     f"{old:.0%} → {f:.0%}."))
        # mocna jazda (także spoza planu) może podnieść FTP
        for ride in rides_by_day.get(day, []):
            if any(match.get(i) is ride and past[i]["trening"].kind == "test" for i in by_day.get(day, [])):
                continue
            est, src = ftp_from_ride(ride)
            if est and est > ftp * 1.02:
                log.append((day, f"Mocna jazda „{ride.get('nazwa') or ride.get('plik', '')}”: {src} → "
                                 f"FTP {ftp:.0f} → {est:.0f} W."))
                ftp, f = est, 1.0
                ftp_hist.append((day, ftp, src))

    extra = [r for d in rides_by_day.values() for r in d if id(r) not in used]

    # forma z faktycznych jazd
    tss = rides[rides["dzien"] <= today].groupby("dzien")["tss"].sum(min_count=1).fillna(0)
    a42, a7 = 1 - np.exp(-1 / 42), 1 - np.exp(-1 / 7)
    ctl = atl = 0.0
    hist = []
    if len(tss):
        d0 = min(tss.index.min(), pi.start)
        for d in pd.date_range(d0, today, freq="D"):
            v = float(tss.get(d.date(), 0.0))
            tsb = ctl - atl
            ctl += a42 * (v - ctl)
            atl += a7 * (v - atl)
            if d.date() >= pi.start:
                hist.append((d, v, ctl, atl, tsb))
    history = pd.DataFrame(hist, columns=["data", "tss", "ctl", "atl", "tsb"])

    # realizacja z ostatnich 14 dni → limit godzin
    compliance, cap = None, None
    lo = today - dt.timedelta(days=13)
    recent = [r for r in rows if r["data"] >= lo]
    if (today - pi.start).days >= 13 and recent:
        plan_tss = sum(r["trening"].tss for r in recent)
        done_tss = sum((r.get("tss") or 0) for d, rs in rides_by_day.items() if d >= lo for r in rs)
        compliance = done_tss / max(plan_tss, 1)
        if compliance < 0.75:
            done_h = sum((r.get("czas_s") or 0) for d, rs in rides_by_day.items() if d >= lo for r in rs) / 3600 / 2
            cap = max(3.0, round(done_h * 1.2, 1))
            log.append((today, f"Wykonano {compliance:.0%} zaplanowanego obciążenia z 2 tygodni – objętość kolejnych "
                               f"tygodni ograniczona do ok. {cap:.1f} h (zamiast {pi.hours_max:.1f} h)."))

    from dataclasses import replace
    pi2 = replace(pi, intensity=f, adapt_from=adapt_from, hours_cap=cap)
    W1, R1 = build_plan(pi2)
    fut = R1[R1["data"] >= adapt_from].to_dict("records")
    for r in fut:
        r.update(status="zaplanowany", wynik="", jazda="", tss_wyk=None)

    # pominięte treningi jakościowe z bieżącego tygodnia → najbliższy wolny dzień wytrzymałościowy w tym tygodniu
    week_end = today + dt.timedelta(days=6 - today.weekday())
    for r in rows:
        if r["status"] == "pominięty" and r["trening"].kind not in ("wytrzymałość", "aktywacja", "regeneracja", "start") and \
                r["data"] >= today - dt.timedelta(days=today.weekday()) and r["data"] >= today - dt.timedelta(days=3):
            slot = _slot_for_moved(fut, adapt_from, week_end)
            if slot is None:
                continue
            if isinstance(slot, dt.date):  # wolny dzień – nowy wpis w planie
                new = {**{k: v for k, v in r.items()}, "data": slot, "dzien": WEEKDAYS[slot.weekday()],
                       "status": "przeniesiony", "wynik": f"z {r['data']:%d.%m}", "jazda": "", "tss_wyk": None}
                fut.append(new)
                where = "na wolny dzień"
            else:
                slot["trening"] = r["trening"]
                slot["status"], slot["wynik"] = "przeniesiony", f"z {r['data']:%d.%m}"
                slot = slot["data"]
                where = "w miejsce jazdy wytrzymałościowej"
            log.append((today, f"Pominięty trening „{r['trening'].name}” ({r['data']:%d.%m}) przeniesiony na "
                               f"{slot:%d.%m} {where}."))
    fut.sort(key=lambda x: x["data"])

    # duże zmęczenie → dwa najbliższe treningi jakościowe zamienione na lekkie
    tsb_now = ctl - atl
    if tsb_now < -25:
        n = 0
        for x in fut:
            if n == 2 or x["trening"].kind in ("start",):
                break
            if x["trening"].kind not in FIXED_KINDS:
                old = x["trening"].name
                x["trening"] = endurance(min(60, x["trening"].duration_s / 60), 60, "Wytrzymałość lekka",
                                         note="Lżej z powodu zmęczenia (TSB poniżej −25).")
                x["status"], x["wynik"] = "zmieniony", f"zamiast: {old}"
                n += 1
        if n:
            log.append((today, f"Duże zmęczenie (TSB {tsb_now:.0f}) – {n} najbliższe trening(i) jakościowe "
                               "zamienione na lekką jazdę."))

    R = pd.DataFrame(rows + fut).sort_values("data", kind="stable").reset_index(drop=True)
    W = weeks_table(W1, R)
    extra_df = pd.DataFrame([{"data": r["dzien"], "jazda": r.get("nazwa") or r.get("plik", ""),
                              "czas_s": r.get("czas_s"), "tss": r.get("tss")} for r in extra])
    return W, R, Adaptation(ftp=ftp, ftp_history=ftp_hist, intensity=f, ctl=ctl, atl=atl, compliance=compliance,
                            hours_cap=cap, adapt_from=adapt_from, log=sorted(log, key=lambda x: x[0]),
                            history=history, extra=extra_df)
