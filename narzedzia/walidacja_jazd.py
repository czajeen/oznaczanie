"""Model na całych jazdach: ślad GPS jazdy jako trasa, jego faktyczna moc na każdym odcinku → przewidywany czas jazdy."""
import sys, gzip, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pathlib import Path
import numpy as np, pandas as pd
from garmin_fit_sdk import Decoder, Stream
import trasa
from model_fizyczny import Rider
# użycie: python narzedzia/walidacja_jazd.py <folder z jazdami na zewnątrz> [waga_kg] [k]
RIDES = Path(sys.argv[1]); MASS = float(sys.argv[2]) if len(sys.argv) > 2 else 60.0; K = float(sys.argv[3]) if len(sys.argv) > 3 else 0.88
rider = Rider(mass_kg=MASS)
rows = []
for f in sorted(RIDES.iterdir()):
    m, _ = Decoder(Stream.from_byte_array(bytearray(gzip.decompress(f.read_bytes())))).read()
    rec = [x for x in m["record_mesgs"] if x.get("position_lat") is not None and x.get("timestamp")]
    r = pd.DataFrame({"lat": [x["position_lat"] * 180 / 2**31 for x in rec], "lon": [x["position_long"] * 180 / 2**31 for x in rec],
                      "ele": [x.get("enhanced_altitude", x.get("altitude")) for x in rec],
                      "speed": [(x.get("enhanced_speed", x.get("speed")) or 0) * 3.6 for x in rec],
                      "power": [x.get("power") for x in rec],
                      "dt": pd.Series(pd.to_datetime([x["timestamp"] for x in rec], utc=True, errors="coerce")).diff().dt.total_seconds().fillna(1).clip(lower=0, upper=10)})
    if r.power.notna().mean() < 0.5 or r.ele.isna().all():
        continue
    r["ele"] = r.ele.interpolate().bfill().ffill()
    mov = r.speed > 3
    rt = mov.copy()
    route = trasa.build_route(r[["lat", "lon", "ele"]], f.name)
    seg = route.segments
    dist = route.points["dist_m"].reindex(r.index).ffill().fillna(0).to_numpy()
    idx = np.clip(np.searchsorted(seg.start_m.to_numpy(), dist, side="right") - 1, 0, len(seg) - 1)
    w = r.dt.where(mov, 0).to_numpy()
    p = r.power.fillna(0).to_numpy()
    num = pd.Series(p * w).groupby(idx).sum().reindex(range(len(seg))).fillna(0)
    den = pd.Series(w).groupby(idx).sum().reindex(range(len(seg))).fillna(0)
    seg_p = (num / den.replace(0, np.nan)).interpolate().bfill().ffill().to_numpy()
    t_real = float(w.sum())
    t_pred = trasa.times_for_power(seg_p * K, seg, rider).sum()
    avg_p = float((p * w).sum() / w.sum())
    t_const = trasa.times_for_power(avg_p * K, seg, rider).sum()
    rows.append(dict(plik=f.name, km=route.length_km, wznios=route.gain_m, t_real_min=t_real / 60, t_pred_min=t_pred / 60,
                     t_stala_min=t_const / 60, moc_sr=avg_p, v_sr=route.length_km / (t_real / 3600)))
df = pd.DataFrame(rows)
df["blad"] = (df.t_pred_min / df.t_real_min - 1) * 100
df["blad_stala"] = (df.t_stala_min / df.t_real_min - 1) * 100
df["teren"] = pd.cut(df.wznios / df.km, [0, 5, 12, 100], labels=["płaska (< 5 m/km)", "pagórkowata (5–12 m/km)", "górska (> 12 m/km)"])
print(len(df), "jazd")
print(df.groupby("teren", observed=False).agg(jazdy=("plik", "size"), km_sr=("km", "mean"), blad_bezwzgl=("blad", lambda x: x.abs().mean()),
      blad_sredni=("blad", "mean"), blad_stala_bezwzgl=("blad_stala", lambda x: x.abs().mean()), blad_stala_sredni=("blad_stala", "mean")).round(1))
print("całość: |błąd| %.1f%%, mediana %.1f%%, średni %.1f%%; stała moc |błąd| %.1f%%, średni %.1f%%" % (
    df.blad.abs().mean(), df.blad.abs().median(), df.blad.mean(), df.blad_stala.abs().mean(), df.blad_stala.mean()))
print(df.sort_values("blad").iloc[[0, 1, 2, -3, -2, -1]][["plik", "km", "wznios", "v_sr", "moc_sr", "t_real_min", "t_pred_min", "blad"]].round(1).to_string())
from data_io import save_csv
save_csv(df, RIDES.parent / "walidacja_jazd.csv")
