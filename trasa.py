"""Trasa z pliku GPX: profil wysokości, nachylenie i plan mocy na zadany czas.

Plan zmienny minimalizuje „koszt” wysiłku przy zadanym czasie. Koszt to NP⁴ · czas (moc znormalizowana
w czwartej potędze karze skoki mocy tak jak NP Coggana). Dla mnożnika Lagrange'a λ każdy odcinek osobno
wybiera moc minimalizującą t(P) · (P⁴ + λ); λ dobiera się bisekcją tak, żeby suma czasów dała czas docelowy.
Wynik: mocniej pod górę i pod opór, lżej z górki – przy tym samym NP szybciej niż jazda stałą mocą.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np
import pandas as pd

from model_fizyczny import Rider, speed_from_power

EARTH_R = 6371000.0
STEP_M = 20  # siatka do wygładzania wysokości
SMOOTH_M = 100
SEGMENT_M = 100  # odcinek planu
MAX_SPEED_KMH = 65  # na zjazdach kolarz hamuje przed zakrętami

# trasy wbudowane w aplikację (folder przyklady/): nazwa w menu → (plik, wyświetlana nazwa)
EXAMPLES = {
    "Przykład: Przełęcz Prababka (45 km, 260 m)": ("przelecz_prababka.gpx", "Przełęcz Prababka"),
    "Przykład: Etap 20 – Alpy, meta Alpe d'Huez (172 km, 5450 m)": ("etap_20_alpy.gpx", "Etap 20 – Alpy"),
}


# ---------------------------------------------------------------- GPX

def read_gpx(raw: bytes | str) -> pd.DataFrame:
    """Punkty trasy (trkpt albo rtept): lat, lon, ele."""
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
    root = ET.fromstring(text.encode("utf-8"))
    for el in root.iter():  # bez przestrzeni nazw łatwiej szukać (GPX 1.0 i 1.1, różne programy)
        if isinstance(el.tag, str) and "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]
    pts = root.findall(".//trkpt") or root.findall(".//rtept")
    rows = []
    for p in pts:
        ele = p.find("ele")
        rows.append({"lat": float(p.get("lat")), "lon": float(p.get("lon")),
                     "ele": float(ele.text) if ele is not None and ele.text else np.nan})
    if len(rows) < 2:
        raise ValueError("W pliku GPX nie ma punktów trasy.")
    df = pd.DataFrame(rows)
    if df["ele"].isna().all():
        raise ValueError("Plik GPX nie ma wysokości (<ele>), więc nie da się policzyć nachylenia.")
    df["ele"] = df["ele"].interpolate().bfill().ffill()
    return df


def gpx_name(raw: bytes | str) -> str:
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
    m = re.search(r"<trk>\s*<name>(.*?)</name>", text, re.S) or re.search(r"<name>(.*?)</name>", text, re.S)
    return m.group(1).strip() if m else "trasa"


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(a))


@dataclass
class Route:
    name: str
    points: pd.DataFrame  # lat, lon, ele, dist_m
    segments: pd.DataFrame  # start_m, length_m, grade, ele, lat, lon

    @property
    def length_km(self) -> float:
        return float(self.segments["length_m"].sum() / 1000)

    @property
    def gain_m(self) -> float:
        d = np.diff(self.segments["ele"].to_numpy(), prepend=self.segments["ele"].iloc[0])
        return float(np.clip(d, 0, None).sum())


def build_route(points: pd.DataFrame, name: str = "trasa") -> Route:
    pts = points.copy()
    step = haversine(pts["lat"].shift(), pts["lon"].shift(), pts["lat"], pts["lon"]).fillna(0)
    pts["dist_m"] = step.cumsum()
    pts = pts.drop_duplicates("dist_m")
    total = pts["dist_m"].iloc[-1]
    grid = np.arange(0, total, STEP_M)
    ele = np.interp(grid, pts["dist_m"], pts["ele"])
    k = SMOOTH_M // STEP_M
    ele_s = pd.Series(ele).rolling(k + 1, center=True, min_periods=1).mean().to_numpy()
    edges = np.append(np.arange(0, total, SEGMENT_M), total)
    e_edges = np.interp(edges, grid, ele_s)
    lengths = np.diff(edges)
    keep = lengths > 1
    seg = pd.DataFrame({
        "start_m": edges[:-1], "length_m": lengths,
        "grade": np.clip((e_edges[1:] - e_edges[:-1]) / np.maximum(lengths, 1) * 100, -25, 25),
        "ele": (e_edges[1:] + e_edges[:-1]) / 2,
        "lat": np.interp(edges[:-1], pts["dist_m"], pts["lat"]),
        "lon": np.interp(edges[:-1], pts["dist_m"], pts["lon"]),
    })[keep].reset_index(drop=True)
    return Route(name=name, points=pts, segments=seg)


def load_route(raw: bytes | str) -> Route:
    return build_route(read_gpx(raw), gpx_name(raw))


# ---------------------------------------------------------------- czas i plan

def _speed(power, seg: pd.DataFrame, rider: Rider) -> np.ndarray:
    v = speed_from_power(power, seg["grade"].to_numpy(), rider, seg["ele"].to_numpy())
    return np.minimum(v, MAX_SPEED_KMH / 3.6)


def times_for_power(power, seg: pd.DataFrame, rider: Rider) -> np.ndarray:
    """Czas [s] na każdym odcinku przy mocy (skalar albo wektor)."""
    return seg["length_m"].to_numpy() / _speed(power, seg, rider)


def normalized_power(power: np.ndarray, times: np.ndarray) -> float:
    """NP planu: czwarta potęga ważona czasem (bez okna 30 s – odcinki trwają od kilku do kilkudziesięciu sekund)."""
    return float((np.sum(times * power**4) / np.sum(times)) ** 0.25)


def constant_power_plan(seg: pd.DataFrame, rider: Rider, target_s: float, p_max: float = 1500) -> np.ndarray:
    lo, hi = 1.0, p_max
    for _ in range(60):
        mid = (lo + hi) / 2
        if times_for_power(mid, seg, rider).sum() > target_s:
            lo = mid
        else:
            hi = mid
    return np.full(len(seg), hi)


def variable_power_plan(seg: pd.DataFrame, rider: Rider, target_s: float, p_min: float, p_max: float,
                        n_grid: int = 160) -> np.ndarray:
    """Moc na każdym odcinku minimalizująca NP przy zadanym czasie, z ograniczeniami [p_min, p_max]."""
    grid = np.linspace(p_min, p_max, n_grid)
    # czasy dla każdej mocy z siatki: macierz (odcinki × moce)
    T = np.stack([times_for_power(p, seg, rider) for p in grid], axis=1)
    P4 = grid**4

    def plan(lam):
        idx = np.argmin(T * (P4 + lam), axis=1)
        return grid[idx], T[np.arange(len(seg)), idx]

    if T[:, -1].sum() > target_s:
        raise ValueError("Czasu docelowego nie da się osiągnąć nawet przy maksymalnej mocy.")
    lo, hi = 0.0, 1.0
    while plan(hi)[1].sum() > target_s:  # większe λ = ważniejszy czas = więcej mocy
        hi *= 4
        if hi > 1e30:
            break
    for _ in range(80):
        mid = (lo + hi) / 2
        if plan(mid)[1].sum() > target_s:
            lo = mid
        else:
            hi = mid
    return plan(hi)[0]


def plan_table(route: Route, rider: Rider, power: np.ndarray, k: float = 1.0) -> pd.DataFrame:
    """Plan do wyświetlenia. k: współczynnik kalibracji miernika (moc fizyczna = moc z licznika × k)."""
    seg = route.segments
    t = times_for_power(power, seg, rider)
    df = seg[["start_m", "length_m", "grade", "ele"]].copy()
    df["moc_licznik_W"] = power / k
    df["predkosc_kmh"] = seg["length_m"].to_numpy() / t * 3.6
    df["czas_s"] = t
    df["czas_od_startu_s"] = np.cumsum(t)
    return df


def sections(table: pd.DataFrame, min_len_m: float = 1000, power_step: float = 20) -> pd.DataFrame:
    """Łączy odcinki planu w czytelne fragmenty („od km 12,3 do 15,1: 250 W”).

    Zaczyna od odcinków 100 m i scala parę sąsiadów o najbardziej podobnej mocy, dopóki różnią się o mniej
    niż power_step watów; potem dołącza fragmenty krótsze niż min_len_m do bardziej podobnego sąsiada.
    Dzięki temu pojedynczy 100-metrowy odcinek nie rozbija długiego, równego fragmentu.
    """
    km0 = (table["start_m"] / 1000).tolist()
    L = table["length_m"].astype(float).tolist()
    T = table["czas_s"].astype(float).tolist()
    PT = (table["moc_licznik_W"] * table["czas_s"]).astype(float).tolist()  # moc × czas, do średniej ważonej
    UP = (np.clip(table["grade"], 0, None) / 100 * table["length_m"]).tolist()
    DN = (np.clip(-table["grade"], 0, None) / 100 * table["length_m"]).tolist()

    def power(i):
        return PT[i] / T[i]

    while len(L) > 1:
        diffs = [abs(power(i) - power(i + 1)) for i in range(len(L) - 1)]
        j = int(np.argmin(diffs))
        if diffs[j] >= power_step:
            # różnice mocy są już wyraźne; zostaje dołączyć za krótkie fragmenty (najkrótszy najpierw)
            i = int(np.argmin(L))
            if L[i] >= min_len_m:
                break
            if i == 0:
                j = 0
            elif i == len(L) - 1:
                j = i - 1
            else:
                j = i - 1 if diffs[i - 1] <= diffs[i] else i
        L[j] += L.pop(j + 1)
        T[j] += T.pop(j + 1)
        PT[j] += PT.pop(j + 1)
        UP[j] += UP.pop(j + 1)
        DN[j] += DN.pop(j + 1)
        km0.pop(j + 1)

    out = pd.DataFrame({"od_km": km0, "length_m": L, "czas_s": T})
    out["moc_W"] = np.array(PT) / np.array(T)
    out["do_km"] = out["od_km"] + out["length_m"] / 1000
    out["nachylenie_sr"] = (np.array(UP) - np.array(DN)) / out["length_m"] * 100
    out["predkosc_kmh"] = out["length_m"] / out["czas_s"] * 3.6
    return out[["od_km", "do_km", "nachylenie_sr", "moc_W", "predkosc_kmh", "czas_s"]]


# ---------------------------------------------------------------- dopasowanie przejazdu do trasy

def reversed_route(route: Route) -> Route:
    return build_route(route.points[["lat", "lon", "ele"]].iloc[::-1].reset_index(drop=True), route.name + " (odwrotnie)")


def match_positions(route: Route, lat: np.ndarray, lon: np.ndarray, max_dist_m: float = 80) -> tuple[np.ndarray, bool]:
    """Dla każdego punktu przejazdu: odległość wzdłuż trasy [m] albo NaN (poza trasą).

    Drugi wynik: True, jeśli przejazd szedł w przeciwnym kierunku niż trasa (wtedy dopasuj do reversed_route).
    Uwzględnia start w środku pętli i odcinki tam i z powrotem (szukamy tylko „do przodu” od ostatniej pozycji).
    """
    from scipy.spatial import cKDTree

    lat0 = float(route.points["lat"].mean())

    def xy(la, lo):
        return np.c_[np.radians(lo) * EARTH_R * np.cos(np.radians(lat0)), np.radians(la) * EARTH_R]

    rd = route.points["dist_m"].to_numpy()
    total = rd[-1]
    loop = haversine(route.points["lat"].iloc[0], route.points["lon"].iloc[0],
                     route.points["lat"].iloc[-1], route.points["lon"].iloc[-1]) < 300
    dd, ii = cKDTree(xy(route.points["lat"].to_numpy(), route.points["lon"].to_numpy())).query(xy(lat, lon), k=30)

    near = np.where(dd[:, 0] < max_dist_m, rd[ii[:, 0]], np.nan)
    steps = np.diff(near[~np.isnan(near)])
    steps = steps[np.abs(steps) < 500]
    reverse = bool(steps.sum() < 0)
    if reverse:
        return near, True

    pos = np.full(len(lat), np.nan)
    first = np.flatnonzero(~np.isnan(near))
    if not len(first):
        return pos, False
    last = near[first[0]]
    stuck = 0
    for j in range(first[0], len(lat)):
        ok = dd[j] < max_dist_m
        if not ok.any():
            continue
        c = rd[ii[j]][ok]
        if loop:  # po przejściu przez metę pętli liczymy dalej od startu
            c = np.where(c < last - total / 2, c + total, c)
        ahead = c[(c >= last - 200) & (c <= last + 3000)]
        if len(ahead):
            last = ahead[np.argmin(np.abs(ahead - last))]
            pos[j] = last
            stuck = 0
        else:
            # jesteśmy na trasie, ale nie tam, gdzie oczekiwano (zły punkt startu, skrót, objazd):
            # po 30 s takiej sytuacji przyjmujemy najbliższe dopasowanie i jedziemy dalej od niego
            stuck += 1
            if stuck > 30:
                last = c[np.argmin(dd[j][ok])]
                pos[j] = last
                stuck = 0
    if loop:
        pos = np.mod(pos, total)
    return pos, False


# ---------------------------------------------------------------- przejazd a plan

def compare_ride(route: Route, ride: pd.DataFrame, plan_power: np.ndarray, rider: Rider, k: float = 1.0,
                 min_speed_kmh: float = 3.0) -> tuple[pd.DataFrame, dict]:
    """Porównuje przejazd (dane 1 Hz z lat/lon, power, speed) z planem mocy na trasie.

    plan_power – moc z planu na każdym odcinku trasy, w jednostkach licznika (jak pokazuje planer).
    Zwraca tabelę odcinków i podsumowanie. Rozdziela dwa źródła różnicy czasu:
      * błąd modelu: czas przewidziany z FAKTYCZNEJ mocy na każdym odcinku a czas rzeczywisty,
      * błąd wykonania: czas planu a czas przewidziany z faktycznej mocy (kolarz jechał inaczej niż plan).
    """
    seg = route.segments
    ok = ride["lat"].notna() & ride["lon"].notna() & (ride["speed"] > min_speed_kmh) & ~ride["gap"]
    r = ride[ok]
    if len(r) < 60:
        raise ValueError("W przejeździe brakuje pozycji GPS albo jazdy w ruchu.")
    pos, reverse = match_positions(route, r["lat"].to_numpy(), r["lon"].to_numpy())
    if reverse:
        raise ValueError("Przejazd szedł w przeciwnym kierunku niż trasa. Odwróć trasę albo wgraj właściwy plik GPX.")
    on = ~np.isnan(pos)
    idx = np.clip(np.searchsorted(seg["start_m"].to_numpy(), pos[on], side="right") - 1, 0, len(seg) - 1)
    power = r["power"].fillna(0).to_numpy()[on]
    n = len(seg)
    t_real = np.bincount(idx, minlength=n).astype(float)  # 1 próbka = 1 s
    p_real = np.divide(np.bincount(idx, weights=power, minlength=n), t_real, out=np.full(n, np.nan), where=t_real > 0)
    covered = t_real > 0
    p_fill = pd.Series(p_real).interpolate().bfill().ffill().to_numpy()

    t_plan = times_for_power(np.asarray(plan_power) * k, seg, rider)
    t_model = times_for_power(p_fill * k, seg, rider)  # model przy mocy, którą kolarz faktycznie jechał

    table = seg[["start_m", "length_m", "grade", "ele"]].copy()
    table["moc_plan_W"] = plan_power
    table["moc_rzecz_W"] = p_real
    table["czas_plan_s"] = t_plan
    table["czas_model_s"] = t_model
    table["czas_rzecz_s"] = np.where(covered, t_real, np.nan)

    c = covered
    tr, tp, tm = t_real[c].sum(), t_plan[c].sum(), t_model[c].sum()
    summary = {
        "pokrycie_trasy": float(c.mean()),
        "poza_trasa_s": int((~on).sum()),
        "czas_rzecz_s": float(tr),
        "czas_plan_s": float(tp),
        "czas_model_s": float(tm),
        "roznica_plan_proc": float((tp / tr - 1) * 100),  # >0: plan zakładał dłuższą jazdę niż wyszła
        "blad_modelu_proc": float((tm / tr - 1) * 100),
        "blad_wykonania_proc": float((tp / tm - 1) * 100),
        "moc_plan_sr": float(np.average(np.asarray(plan_power)[c], weights=t_plan[c])),
        "moc_rzecz_sr": float(np.average(p_fill[c], weights=t_real[c])),
        "np_plan": normalized_power(np.asarray(plan_power)[c], t_plan[c]),
        "np_rzecz": normalized_power(p_fill[c], t_real[c]),
    }
    return table, summary


def compare_sections(table: pd.DataFrame, plan_sections: pd.DataFrame) -> pd.DataFrame:
    """Zbiera porównanie odcinków do fragmentów planu (tych samych, które pokazuje planer)."""
    km = (table["start_m"] / 1000).to_numpy()
    rows = []
    for s in plan_sections.itertuples():
        m = (km >= s.od_km - 1e-9) & (km < s.do_km - 1e-9)
        part = table[m]
        if part.empty:
            continue
        real = part["czas_rzecz_s"]
        rows.append({
            "od_km": s.od_km, "do_km": s.do_km, "nachylenie_sr": s.nachylenie_sr,
            "moc_plan_W": float(np.average(part["moc_plan_W"], weights=part["czas_plan_s"])),
            "moc_rzecz_W": float(np.average(part["moc_rzecz_W"].fillna(part["moc_plan_W"]), weights=real.fillna(0) + 1e-9))
            if real.notna().any() else np.nan,
            "czas_plan_s": float(part["czas_plan_s"].sum()),
            "czas_rzecz_s": float(real.sum()) if real.notna().all() else np.nan,
            "czas_model_s": float(part["czas_model_s"].sum()),
        })
    return pd.DataFrame(rows)
