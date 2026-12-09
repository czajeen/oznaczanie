"""Wstępny profil kolarza: jak moc zależy od terenu.

Dla każdej jazdy z miernikiem mocy:
  1. nachylenie z wysokości i dystansu (wygładzone po dystansie, nie po czasie),
  2. podjazdy (≥ 3% przez co najmniej 400 m i 20 m przewyższenia) oraz płaskie (|nachylenie| < 1,5%),
  3. krzywa mocy (najlepsza średnia moc z okna o danej długości) osobno dla podjazdów i płaskiego,
  4. moc i kadencja w funkcji nachylenia oraz moc przy tym samym tętnie.

Użycie:
    python profil.py <folder z plikami FIT> [--wyjscie wyniki/] [--lista activities.csv]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_io import is_activity_file, load_activity, save_csv

DURATIONS_S = [5, 15, 30, 60, 120, 300, 600, 1200, 1800, 3600]
GRID_M = 10  # krok siatki dystansu przy liczeniu nachylenia
GRADE_WINDOW_M = 100  # nachylenie liczone na odcinku ±50 m
CLIMB_MIN_GRADE = 3.0  # %
CLIMB_MIN_LEN_M = 400
CLIMB_MIN_GAIN_M = 20
CLIMB_MAX_DIP_M = 150  # krótsze wypłaszczenie nie przerywa podjazdu
CLIMB_MIN_MOVING = 0.9  # odsetek sekund w ruchu; podjazdy z dłuższym postojem są odrzucane
FLAT_MAX_ABS_GRADE = 1.5  # %
MIN_SPEED_KMH = 3.0
GRADE_BINS = [-np.inf, -4, -2, 0, 2, 4, 6, 8, 10, np.inf]
GRADE_LABELS = ["< −4", "−4…−2", "−2…0", "0…2", "2…4", "4…6", "6…8", "8…10", "≥ 10"]
HR_BINS = [120, 130, 140, 150, 160, 170, 180]


# ---------------------------------------------------------------- nachylenie i teren

def add_grade(df: pd.DataFrame) -> pd.DataFrame:
    """Dodaje kolumnę grade [%] liczoną po dystansie (wysokość z licznika ma rozdzielczość 1 m)."""
    df = df.copy()
    ok = df["distance"].notna() & df["altitude"].notna()
    df["grade"] = np.nan
    if ok.sum() < 60:
        return df
    dist_m = (df.loc[ok, "distance"] * 1000).to_numpy()
    alt = df.loc[ok, "altitude"].to_numpy()
    dist_m = np.maximum.accumulate(dist_m)  # dystans nie maleje
    uniq, idx = np.unique(dist_m, return_index=True)
    grid = np.arange(uniq[0], uniq[-1], GRID_M)
    if len(grid) < 20:
        return df
    alt_grid = np.interp(grid, uniq, alt[idx])
    k = GRADE_WINDOW_M // GRID_M
    alt_s = pd.Series(alt_grid).rolling(k + 1, center=True, min_periods=1).mean().to_numpy()
    grade_grid = np.full_like(alt_s, np.nan)
    h = k // 2
    grade_grid[h:-h] = (alt_s[2 * h:] - alt_s[:-2 * h]) / (2 * h * GRID_M) * 100
    grade_grid = pd.Series(grade_grid).bfill().ffill().clip(-25, 25).to_numpy()
    df.loc[ok, "grade"] = np.interp(dist_m, grid, grade_grid)
    df.attrs["grid"] = (grid, alt_s, grade_grid)
    return df


def find_climbs(df: pd.DataFrame) -> list[dict]:
    """Podjazdy na siatce dystansu → przedziały czasu [start_s, end_s)."""
    if "grid" not in df.attrs:
        return []
    grid, alt_s, grade = df.attrs["grid"]
    up = grade >= CLIMB_MIN_GRADE
    # krótkie wypłaszczenia (nadal pod górę lub płasko) nie przerywają podjazdu
    max_dip = CLIMB_MAX_DIP_M // GRID_M
    i, n = 0, len(up)
    while i < n:
        if not up[i]:
            j = i
            while j < n and not up[j]:
                j += 1
            if 0 < i and j < n and j - i <= max_dip and (grade[i:j] >= 0).all():
                up[i:j] = True
            i = j
        else:
            i += 1
    climbs = []
    i = 0
    while i < n:
        if up[i]:
            j = i
            while j < n and up[j]:
                j += 1
            length = (j - i) * GRID_M
            gain = alt_s[j - 1] - alt_s[i]
            if length >= CLIMB_MIN_LEN_M and gain >= CLIMB_MIN_GAIN_M:
                climbs.append({"d0": grid[i], "d1": grid[j - 1], "length_m": length, "gain_m": gain})
            i = j
        else:
            i += 1
    dist_m = (df["distance"] * 1000).to_numpy()
    moving = ((df["speed"] > MIN_SPEED_KMH) & ~df["gap"]).to_numpy()
    kept = []
    for c in climbs:
        secs = np.where((dist_m >= c["d0"]) & (dist_m <= c["d1"]))[0]
        c["start_s"], c["end_s"] = int(secs[0]), int(secs[-1]) + 1
        # podjazd z postojem w środku (kawiarnia, światła) zawyżyłby czas i zaniżył średnią moc
        if moving[c["start_s"] : c["end_s"]].mean() >= CLIMB_MIN_MOVING:
            kept.append(c)
    return kept


def terrain(df: pd.DataFrame, climbs: list[dict]) -> np.ndarray:
    """Dla każdej sekundy: 'podjazd', 'płasko', 'zjazd', 'inne' albo '' (postój, brak danych)."""
    t = np.full(len(df), "inne", dtype=object)
    g = df["grade"].to_numpy()
    t[np.abs(g) < FLAT_MAX_ABS_GRADE] = "płasko"
    t[g <= -2] = "zjazd"
    for c in climbs:
        t[c["start_s"] : c["end_s"]] = "podjazd"
    moving = (df["speed"] > MIN_SPEED_KMH) & ~df["gap"] & df["power"].notna()
    t[~moving.to_numpy() | np.isnan(g)] = ""
    return t


# ---------------------------------------------------------------- krzywe mocy

def mmp(power: np.ndarray, mask: np.ndarray, durations=DURATIONS_S) -> dict[int, float]:
    """Najlepsza średnia moc z okna o długości d, w którym WSZYSTKIE sekundy spełniają maskę."""
    p = pd.Series(np.nan_to_num(power, nan=0.0))
    m = pd.Series(mask.astype(float))
    out = {}
    for d in durations:
        if len(p) < d:
            continue
        avg = p.rolling(d).mean()
        full = m.rolling(d).sum() == d
        vals = avg[full]
        if len(vals):
            out[d] = float(vals.max())
    return out


def mmp_all(power: np.ndarray, durations=DURATIONS_S) -> dict[int, float]:
    p = pd.Series(np.nan_to_num(power, nan=0.0))
    return {d: float(p.rolling(d).mean().max()) for d in durations if len(p) >= d}


# ---------------------------------------------------------------- jedna jazda

def analyse_ride(path: Path) -> dict | None:
    act = load_activity(path)
    df = act.data
    if not act.has("power") or df["power"].notna().mean() < 0.5:
        return None
    df = add_grade(df)
    climbs = find_climbs(df)
    df["teren"] = terrain(df, climbs)
    p = df["power"].to_numpy()

    for c in climbs:
        part = df.iloc[c["start_s"] : c["end_s"]]
        c.update(
            czas_s=c["end_s"] - c["start_s"],
            nachylenie_sr=round(c["gain_m"] / c["length_m"] * 100, 1),
            moc_sr=round(float(part["power"].mean()), 0),
            tetno_sr=round(float(part["heart_rate"].mean()), 0) if part["heart_rate"].notna().any() else None,
            kadencja_sr=round(float(part["cadence"][part["cadence"] > 0].mean()), 0),
        )
    return {
        "plik": path.name,
        "start": act.start_time.isoformat() if act.start_time else None,
        "czas_s": act.duration_s,
        "dystans_km": round(float(df["distance"].max()), 1),
        "przewyzszenie_m": round(float(np.clip(np.diff(df.attrs["grid"][1]), 0, None).sum()), 0)
        if "grid" in df.attrs else None,
        "podjazdy": climbs,
        "mmp": {
            "wszystko": mmp_all(p),
            "podjazd": mmp(p, df["teren"].to_numpy() == "podjazd"),
            "płasko": mmp(p, df["teren"].to_numpy() == "płasko"),
        },
        "sekundy": df[["power", "heart_rate", "cadence", "grade", "teren"]].assign(plik=path.name),
    }


# ---------------------------------------------------------------- cały zbiór

def build_profile(rides: list[dict]) -> dict:
    sec = pd.concat([r["sekundy"] for r in rides], ignore_index=True)
    sec = sec[sec["teren"] != ""]
    pedal = sec[(sec["cadence"] > 0) & (sec["power"] > 0)]

    # moc i kadencja w funkcji nachylenia (tylko gdy kolarz pedałuje)
    pedal = pedal.assign(przedzial=pd.cut(pedal["grade"], GRADE_BINS, labels=GRADE_LABELS))
    by_grade = (
        pedal.groupby("przedzial", observed=False)
        .agg(sekundy=("power", "size"), moc_mediana=("power", "median"), moc_srednia=("power", "mean"),
             kadencja_mediana=("cadence", "median"), tetno_mediana=("heart_rate", "median"))
        .round(1)
        .reset_index()
    )

    # moc przy tym samym tętnie: okna 60 s w całości na podjeździe albo na płaskim
    hr_rows = []
    for r in rides:
        s = r["sekundy"]
        for ter in ["podjazd", "płasko"]:
            m = pd.Series((s["teren"] == ter).astype(float))
            full = m.rolling(60).sum() == 60
            pw = s["power"].fillna(0).rolling(60).mean()[full]
            hr = s["heart_rate"].rolling(60).mean()[full]
            hr_rows.append(pd.DataFrame({"teren": ter, "moc": pw.to_numpy(), "tetno": hr.to_numpy()}))
    hr_df = pd.concat(hr_rows).dropna()
    hr_df = hr_df.iloc[::30]  # co 30 s, żeby sąsiednie okna nie liczyły się wielokrotnie
    hr_df["przedzial_tetna"] = pd.cut(hr_df["tetno"], HR_BINS, labels=[f"{a}–{b}" for a, b in zip(HR_BINS, HR_BINS[1:])])
    at_hr = (
        hr_df.groupby(["przedzial_tetna", "teren"], observed=False)["moc"]
        .agg(moc_mediana_W="median", okna_60s="size").round(0).reset_index()
    )

    # krzywe mocy: najlepszy wynik ze wszystkich jazd
    def envelope(key):
        vals = {}
        for r in rides:
            for d, v in r["mmp"][key].items():
                vals.setdefault(d, []).append(v)
        return {d: {"max": round(max(v)), "jazdy": len(v)} for d, v in sorted(vals.items())}

    # porównanie w obrębie tych samych jazd (ten sam dzień, podobne zmęczenie)
    paired = []
    for r in rides:
        for d in [60, 300, 600, 1200]:
            a, b = r["mmp"]["podjazd"].get(d), r["mmp"]["płasko"].get(d)
            if a and b:
                paired.append({"plik": r["plik"], "okno_s": d, "podjazd": a, "płasko": b, "roznica_proc": (a / b - 1) * 100})
    paired = pd.DataFrame(paired)
    paired_sum = (
        paired.groupby("okno_s")
        .agg(jazdy=("plik", "size"), roznica_mediana_proc=("roznica_proc", "median"),
             podjazd_lepszy=("roznica_proc", lambda x: int((x > 0).sum())))
        .round(1).reset_index()
        if len(paired) else pd.DataFrame()
    )

    climbs = pd.DataFrame([{**c, "plik": r["plik"]} for r in rides for c in r["podjazdy"]])
    time_share = sec["teren"].value_counts().to_dict()
    best20 = max(r["mmp"]["wszystko"].get(1200, 0) for r in rides)

    return {
        "jazdy": len(rides),
        "godziny": round(sum(r["czas_s"] for r in rides) / 3600, 1),
        "czas_w_terenie_h": {k: round(v / 3600, 1) for k, v in time_share.items()},
        "ftp_szacowane": round(0.95 * best20),
        "mmp_wszystko": envelope("wszystko"),
        "mmp_podjazd": envelope("podjazd"),
        "mmp_plasko": envelope("płasko"),
        "moc_vs_nachylenie": by_grade,
        "moc_przy_tetnie": at_hr,
        "porownanie_w_jezdzie": paired_sum,
        "porownanie_w_jezdzie_szczegoly": paired,
        "podjazdy": climbs,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--wyjscie", default="wyniki_profil")
    ap.add_argument("--pliki", nargs="*", help="tylko te pliki (nazwy)")
    args = ap.parse_args()
    folder, out = Path(args.folder), Path(args.wyjscie)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in folder.iterdir() if is_activity_file(p.name))
    if args.pliki:
        files = [p for p in files if p.name in set(args.pliki)]
    rides = [r for r in (analyse_ride(p) for p in files) if r]
    prof = build_profile(rides)
    for k in ["moc_vs_nachylenie", "moc_przy_tetnie", "porownanie_w_jezdzie", "porownanie_w_jezdzie_szczegoly", "podjazdy"]:
        save_csv(prof[k], out / f"{k}.csv")
    summary = {k: v for k, v in prof.items() if not isinstance(v, pd.DataFrame)}
    (out / "profil.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
