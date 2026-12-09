"""Porównanie przejazdu z planem: test planera „w przód”.

Wgrywasz trasę GPX, plik przejazdu i ustawienia zapisane w planerze przed jazdą. Strona odtwarza ten sam plan
i rozdziela różnicę czasu na dwie części: błąd modelu i odstępstwo od planu.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import licznik  # noqa: E402
import trasa  # noqa: E402
import wykresy  # noqa: E402
from data_io import csv_bytes, format_time, load_activity, parse_time  # noqa: E402
from model_fizyczny import Rider  # noqa: E402


POSITIONS = {"wyprostowana (rower turystyczny)": 0.40, "ręce na klamkach": 0.32, "dolny chwyt": 0.28, "lemondka (jazda na czas)": 0.24}
SURFACES = {"dobry asfalt": 0.004, "słaby asfalt": 0.006, "szuter": 0.008}

with st.sidebar:
    st.header("Porównanie z planem")
    gpx = st.file_uploader("1. Trasa GPX (ta sama co w planerze; dla trasy przykładowej niepotrzebna)", type=["gpx"])
    plan_file = st.file_uploader("2. Ustawienia planu (JSON z planera)", type=["json"])
    ride_file = st.file_uploader("3. Przejazd (FIT, .fit.gz ze Stravy, .zip z Garmina)", type=["fit", "gz", "zip"])
    st.subheader("Warunki (do opisu testu)")
    wind = st.selectbox("Wiatr", ["słaby (do ok. 10 km/h)", "umiarkowany (10–25 km/h)", "silny (powyżej 25 km/h)"])
    solo = st.checkbox("Jazda solo, bez jazdy na kole", value=True)
    notes = st.text_area("Uwagi", placeholder="np. objazd w km 34, mokro na zjazdach, skurcz na ostatnim podjeździe")

st.title("Porównanie przejazdu z planem")
if not (plan_file and ride_file):
    st.markdown(
        "Ta strona służy do testu planera „w przód”. Przed jazdą zrób plan na stronie **Plan trasy** i zapisz jego "
        "ustawienia przyciskiem *Zapisz ustawienia planu*. Po jeździe wgraj tu trasę, ten plik ustawień i plik przejazdu.\n\n"
        "Wynik rozdziela różnicę czasu na dwie części:\n"
        "- **błąd modelu**: o ile model pomylił się przy mocy, którą naprawdę jechałeś,\n"
        "- **odstępstwo od planu**: o ile Twoja jazda różniła się od planu (moc wyższa albo niższa niż zalecana).")
    st.stop()

settings = json.loads(plan_file.getvalue().decode("utf-8"))
EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "przyklady"
example = EXAMPLES_DIR / Path(settings.get("trasa_plik", "")).name
if gpx is not None:
    raw_gpx, gpx_name = gpx.getvalue(), gpx.name
elif settings.get("trasa_plik") and example.is_file():  # plan zrobiony na trasie przykładowej
    raw_gpx, gpx_name = example.read_bytes(), example.name
else:
    st.info("Wgraj plik GPX trasy, dla której zrobiono plan (pole 1 w panelu po lewej).")
    st.stop()
if settings.get("trasa_sha1") and settings["trasa_sha1"] != hashlib.sha1(raw_gpx).hexdigest():
    st.error("Plik GPX różni się od tego, dla którego zrobiono plan. Wgraj dokładnie ten sam plik trasy.")
    st.stop()

route = trasa.load_route(raw_gpx)
route.name = settings.get("trasa_nazwa") or route.name
rider = Rider(mass_kg=settings["waga_kg"], bike_kg=settings["rower_kg"], extra_kg=0,
              cda=POSITIONS[settings["pozycja"]], crr=SURFACES[settings["nawierzchnia"]])
k = float(settings["kalibracja_k"])
ftp = float(settings["ftp_W"])
p_max = ftp * settings["moc_max_proc_ftp"] / 100
txt = settings["czas_docelowy"]
target_s = parse_time(txt + (":00" if len(txt.split(":")) == 2 else ""))

with st.spinner("Odtwarzam plan i dopasowuję przejazd do trasy…"):
    plan_phys = trasa.variable_power_plan(route.segments, rider, target_s, p_min=0, p_max=p_max * k)
    plan_meter = plan_phys / k
    ride = load_activity(ride_file.getvalue(), ride_file.name)
    try:
        table, s = trasa.compare_ride(route, ride.data, plan_meter, rider, k)
    except ValueError as e:
        st.error(str(e))
        st.stop()

st.markdown(f"**{route.name}** · {route.length_km:.1f} km · przewyższenie {route.gain_m:.0f} m · "
            f"przejazd {ride.start_time:%d.%m.%Y}" if ride.start_time else f"**{route.name}**")
if s["pokrycie_trasy"] < 0.95:
    st.warning(f"Przejazd pokrywa {s['pokrycie_trasy']:.0%} trasy (objazdy, inny start albo zgubiony GPS). "
               "Porównanie obejmuje tylko pokryte odcinki.")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Czas jazdy (w ruchu)", format_time(s["czas_rzecz_s"]),
          f"{-s['roznica_plan_proc']:+.1f}% wobec planu ({format_time(s['czas_plan_s'])})", delta_color="off")
m2.metric("Błąd modelu", f"{s['blad_modelu_proc']:+.1f}%",
          help="Czas przewidziany z mocy, którą naprawdę jechałeś, wobec czasu rzeczywistego. "
               "Plus: model zakładał wolniejszą jazdę.")
m3.metric("Odstępstwo od planu", f"{s['blad_wykonania_proc']:+.1f}%",
          help="Czas planu wobec czasu, jaki model daje dla Twojej faktycznej mocy. "
               "Plus: jechałeś mocniej niż plan, więc szybciej.")
m4.metric("NP: plan / przejazd", f"{s['np_plan']:.0f} / {s['np_rzecz']:.0f} W",
          f"średnio {s['moc_plan_sr']:.0f} / {s['moc_rzecz_sr']:.0f} W", delta_color="off")

if abs(s["blad_modelu_proc"]) <= 5:
    st.success(f"Model przy Twojej faktycznej mocy pomylił się o {abs(s['blad_modelu_proc']):.1f}%, "
               "czyli w granicach błędu z walidacji na wcześniejszych jazdach (ok. 5%).")
else:
    st.warning(f"Błąd modelu {s['blad_modelu_proc']:+.1f}% jest większy niż w walidacji (ok. 5%). "
               "Sprawdź wiatr, postoje, jazdę na kole i kalibrację miernika.")

# ---------------------------------------------------------------- wykres
km = (table["start_m"] + table["length_m"] / 2) / 1000
gap = (table["czas_rzecz_s"].fillna(table["czas_model_s"]) - table["czas_plan_s"]).cumsum() / 60
fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.3, 0.4, 0.3], vertical_spacing=0.05)
fig.add_trace(wykresy.profile_trace(km, table["ele"], table["moc_plan_W"]), row=1, col=1)
fig.add_trace(wykresy.colorbar_trace(table["moc_plan_W"]), row=1, col=1)
fig.add_trace(go.Scatter(x=km, y=table["moc_plan_W"].rolling(5, center=True, min_periods=1).mean(), mode="lines",
                         name="Moc z planu", line=dict(color="#D4602A", width=2)), row=2, col=1)
fig.add_trace(go.Scatter(x=km, y=table["moc_rzecz_W"].rolling(5, center=True, min_periods=1).mean(), mode="lines",
                         name="Moc faktyczna", line=dict(color="#2D6DB3", width=1.5)), row=2, col=1)
fig.add_trace(go.Scatter(x=km, y=gap, mode="lines", name="Strata (+) / zysk (−) wobec planu [min]",
                         line=dict(color="#18212B", width=2)), row=3, col=1)
fig.add_hline(y=0, line=dict(color="#999", width=1), row=3, col=1)
fig.update_layout(height=640, margin=dict(l=10, r=10, t=20, b=10), hovermode="x unified",
                  legend=dict(orientation="h", y=1.05, x=0), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
fig.update_xaxes(gridcolor=wykresy.GRID)
fig.update_yaxes(gridcolor=wykresy.GRID)
fig.update_yaxes(title_text="m n.p.m.", row=1, col=1, range=wykresy.elevation_range(table["ele"]))
fig.update_yaxes(title_text="W (licznik)", row=2, col=1, rangemode="tozero")
fig.update_yaxes(title_text="min", row=3, col=1)
fig.update_xaxes(title_text="km", row=3, col=1)
st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
st.caption("Dolny wykres: ile minut kolarz był za planem (powyżej zera) albo przed planem (poniżej) w danym miejscu trasy.")

# ---------------------------------------------------------------- tabela fragmentów
st.subheader("Fragmenty planu")
plan_tab = trasa.plan_table(route, rider, plan_phys, k)
secs = trasa.compare_sections(table, licznik.workout_sections(plan_tab))
show = pd.DataFrame({
    "od km": secs["od_km"].round(1), "do km": secs["do_km"].round(1), "nachylenie [%]": secs["nachylenie_sr"].round(1),
    "moc plan [W]": secs["moc_plan_W"].round(0), "moc faktyczna [W]": secs["moc_rzecz_W"].round(0),
    "czas plan": secs["czas_plan_s"].map(format_time),
    "czas faktyczny": secs["czas_rzecz_s"].map(lambda v: format_time(v) if pd.notna(v) else "–"),
    "różnica": (secs["czas_rzecz_s"] - secs["czas_plan_s"]).map(lambda v: f"{v:+.0f} s" if pd.notna(v) else "–"),
})
st.dataframe(show, hide_index=True, width="stretch", height=min(380, 36 * (len(show) + 1) + 4))

result = {**settings, **{k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in s.items()},
          "przejazd_plik": ride_file.name, "przejazd_data": ride.start_time.isoformat() if ride.start_time else None,
          "wiatr": wind, "solo": solo, "uwagi": notes}
c1, c2 = st.columns(2)
c1.download_button("Pobierz wynik testu (JSON)", json.dumps(result, ensure_ascii=False, indent=2).encode("utf-8"),
                   f"test_{Path(gpx_name).stem}.json", "application/json", width="stretch",
                   help="Zbierz pliki ze wszystkich testów w jednym folderze; skrypt narzedzia/zbierz_testy.py zrobi z nich tabelę.")
c2.download_button("Pobierz porównanie fragmentów (CSV)", csv_bytes(show), f"porownanie_{Path(gpx_name).stem}.csv",
                   "text/csv", width="stretch")
