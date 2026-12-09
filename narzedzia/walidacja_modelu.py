"""Walidacja modelu fizycznego na podjazdach kolegi: przewidywany czas z jego średniej mocy vs czas faktyczny."""
from pathlib import Path
import sys, json
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np, pandas as pd
import profil
from model_fizyczny import Rider, segment_time, speed_from_power
from data_io import load_activity, save_csv

# użycie: python walidacja_modelu.py <folder z jazdami na zewnątrz> <folder wyników> [waga_kg] [ftp_W]
RIDES = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(exist_ok=True)
MASS = float(sys.argv[3]) if len(sys.argv) > 3 else 60.0
FTP = float(sys.argv[4]) if len(sys.argv) > 4 else 259
rows = []
for p in sorted(RIDES.iterdir()):
    act = load_activity(p)
    df = act.data
    if df["power"].notna().mean() < 0.5:
        continue
    df = profil.add_grade(df)
    climbs = profil.find_climbs(df)
    if not climbs:
        continue
    grid, alt_s, grade_g = df.attrs["grid"]
    for c in climbs:
        dur = c["end_s"] - c["start_s"]
        if dur < 180:
            continue
        part = df.iloc[c["start_s"]:c["end_s"]]
        mov = part["speed"] > 3.0
        stop_s = int((~mov).sum())
        sel = (grid >= c["d0"]) & (grid <= c["d1"])
        rows.append(dict(plik=p.name, start=str(act.start_time.date()), czas_s=int(mov.sum()), czas_calk_s=dur, postoj_s=stop_s, dlugosc_m=c["length_m"], przewyzszenie_m=c["gain_m"],
                         nachylenie=c["gain_m"] / c["length_m"] * 100, moc=float(part.loc[mov, "power"].fillna(0).mean()),
                         tetno=float(part["heart_rate"].mean()), wys_sr=float(np.mean(alt_s[sel])),
                         kawalki_grade=grade_g[sel].tolist()))
cl = pd.DataFrame(rows)
cl["vam"] = cl.przewyzszenie_m / (cl.czas_s / 3600)
cl["wkg"] = cl.moc / MASS
print("podjazdy >=3 min:", len(cl), "w jazdach:", cl.plik.nunique())

def predict(df, cda, crr):
    r = Rider(mass_kg=MASS, cda=cda, crr=crr)
    out = []
    for _, c in df.iterrows():
        g = np.array(c.kawalki_grade); L = np.full(len(g), c.dlugosc_m / len(g))
        out.append(segment_time(L, g, c.moc, r, c.wys_sr))
    return np.array(out)

# 1) parametry typowe (bez dopasowania)
cl["pred_typowe"] = predict(cl, 0.32, 0.004)
err = (cl.pred_typowe / cl.czas_s - 1) * 100
print("typowe CdA .32 Crr .004: MAPE %.1f%%, bias %.1f%%, mediana |b| %.1f%%" % (err.abs().mean(), err.mean(), err.abs().median()))

# 2) dopasowanie CdA, Crr z walidacją krzyżową „zostaw jedną jazdę”
grid_cda = np.arange(0.24, 0.46, 0.02); grid_crr = np.arange(0.003, 0.0085, 0.0005)
cache = {(a, b): predict(cl, a, b) for a in grid_cda for b in grid_crr}
pred_cv = np.zeros(len(cl)); chosen = []
for ride in cl.plik.unique():
    tr = (cl.plik != ride).to_numpy(); te = ~tr
    best = min(cache, key=lambda k: np.mean(np.abs(cache[k][tr] / cl.czas_s.to_numpy()[tr] - 1)))
    chosen.append(best); pred_cv[te] = cache[best][te]
cl["pred_cv"] = pred_cv
err2 = (cl.pred_cv / cl.czas_s - 1) * 100
full_best = min(cache, key=lambda k: np.mean(np.abs(cache[k] / cl.czas_s.to_numpy() - 1)))
print("dopasowane (CV): MAPE %.1f%%, bias %.1f%%, mediana |b| %.1f%%" % (err2.abs().mean(), err2.mean(), err2.abs().median()))
print("parametry na całości:", np.round(full_best, 4), "wybory w CV:", pd.Series([tuple(np.round(c, 4)) for c in chosen]).value_counts().head(3).to_dict())
# błąd wg długości podjazdu
cl["dl_kat"] = pd.cut(cl.czas_s, [180, 300, 600, 1200, 4000], labels=["3–5 min", "5–10 min", "10–20 min", "> 20 min"])
cl["err_cv"] = err2; cl["err_typ"] = err
print(cl.groupby("dl_kat", observed=False).agg(n=("czas_s", "size"), mape_cv=("err_cv", lambda x: x.abs().mean()), mape_typ=("err_typ", lambda x: x.abs().mean())).round(1))
# VAM i W/kg
print("VAM vs W/kg corr:", round(cl[["vam", "wkg"]].corr().iloc[0, 1], 3))
print(cl[cl.czas_s >= 600][["start", "czas_s", "dlugosc_m", "przewyzszenie_m", "nachylenie", "moc", "wkg", "vam", "tetno", "pred_cv"]].round(1).sort_values("czas_s", ascending=False).to_string())
# model: ile czasu na typowym podjeździe przy różnych % FTP
r = Rider(mass_kg=MASS, cda=full_best[0], crr=full_best[1])
demo = {}
for g in [4, 6, 8]:
    demo[g] = {pct: round(1000 / speed_from_power(FTP * pct / 100, np.array([g]), r, 500)[0] / 60 * 5, 1) for pct in [70, 80, 90, 100]}
print("czas [min] na 5 km podjazdu przy % FTP:", demo)
save_csv(cl.drop(columns=["kawalki_grade"]), OUT / "podjazdy_model.csv")
json.dump(dict(n=len(cl), rides=int(cl.plik.nunique()), mape_typ=float(err.abs().mean()), bias_typ=float(err.mean()),
               mape_cv=float(err2.abs().mean()), bias_cv=float(err2.mean()), med_cv=float(err2.abs().median()),
               best=[float(x) for x in full_best], demo=demo), open(OUT / "model.json", "w"), ensure_ascii=False, indent=1)

# 3) kalibracja jednego współczynnika mocy (k), CdA i Crr typowe; walidacja „zostaw jedną jazdę”
ks = np.arange(0.75, 1.01, 0.01)
base = {}
for k in ks:
    tmp = cl.copy(); tmp["moc"] = cl.moc * k
    base[round(k, 2)] = predict(tmp, 0.32, 0.004)
pred_k = np.zeros(len(cl)); kk = []
for ride in cl.plik.unique():
    tr = (cl.plik != ride).to_numpy(); te = ~tr
    best = min(base, key=lambda k: np.mean(np.abs(base[k][tr] / cl.czas_s.to_numpy()[tr] - 1)))
    kk.append(best); pred_k[te] = base[best][te]
e3 = (pred_k / cl.czas_s - 1) * 100
k_all = min(base, key=lambda k: np.mean(np.abs(base[k] / cl.czas_s.to_numpy() - 1)))
print("kalibracja k (CV): MAPE %.1f%%, bias %.1f%%, mediana |b| %.1f%%, k na całości %.2f, k w CV %s" % (e3.abs().mean(), e3.mean(), e3.abs().median(), k_all, sorted(set(kk))))
cl["pred_k"] = pred_k; cl["err_k"] = e3
print(cl.groupby("dl_kat", observed=False).agg(n=("czas_s", "size"), mape_k=("err_k", lambda x: x.abs().mean()), mape_typ=("err_typ", lambda x: x.abs().mean())).round(1))
r = Rider(mass_kg=MASS)
demo_k = {g: {pct: round(5000 / speed_from_power(FTP * pct / 100 * k_all, np.array([g]), r, 500)[0] / 60, 1) for pct in [70, 80, 90, 100]} for g in [4, 6, 8]}
print("czas [min] na 5 km podjazdu przy % FTP (skalibrowane):", demo_k)
m = json.load(open(OUT / "model.json")); m.update(mape_k=float(e3.abs().mean()), bias_k=float(e3.mean()), med_k=float(e3.abs().median()), k=float(k_all), demo_k=demo_k,
    by_len={str(i): dict(n=int(g.shape[0]), typ=float(g.err_typ.abs().mean()), k=float(g.err_k.abs().mean())) for i, g in cl.groupby("dl_kat", observed=False)})
json.dump(m, open(OUT / "model.json", "w"), ensure_ascii=False, indent=1)
save_csv(cl.drop(columns=["kawalki_grade"]), OUT / "podjazdy_model.csv")
