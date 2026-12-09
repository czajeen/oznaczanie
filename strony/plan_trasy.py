"""Plan mocy na trasie z pliku GPX: jaką moc trzymać na każdym fragmencie, żeby dojechać w zadanym czasie."""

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
from data_io import csv_bytes, format_time, parse_time  # noqa: E402
from model_fizyczny import Rider  # noqa: E402


EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "przyklady"
EXAMPLES = trasa.EXAMPLES

POSITIONS = {"wyprostowana (rower turystyczny)": 0.40, "ręce na klamkach": 0.32, "dolny chwyt": 0.28, "lemondka (jazda na czas)": 0.24}
SURFACES = {"dobry asfalt": 0.004, "słaby asfalt": 0.006, "szuter": 0.008}


@st.cache_data(show_spinner="Wczytuję trasę…")
def cached_route(raw: bytes) -> trasa.Route:
    return trasa.load_route(raw)


@st.cache_data(show_spinner="Liczę plan…")
def cached_plans(raw: bytes, rider_tuple: tuple, target_s: float, p_max: float, k: float):
    route = cached_route(raw)
    rider = Rider(*rider_tuple)
    seg = route.segments
    t_min = trasa.times_for_power(p_max * k, seg, rider).sum()
    if target_s <= t_min * 1.002:
        return None, None, t_min
    pc = trasa.constant_power_plan(seg, rider, target_s)
    pv = trasa.variable_power_plan(seg, rider, target_s, p_min=0, p_max=p_max * k)
    return pc, pv, t_min


# ---------------------------------------------------------------- dane wejściowe

with st.sidebar:
    st.header("Plan trasy")
    source = st.radio("Trasa", [*EXAMPLES, "Własny plik GPX"], key="route_source",
                      help="Przykładowe trasy są wbudowane w aplikację, więc działają bez wgrywania plików.")
    up = None
    if source == "Własny plik GPX":
        up = st.file_uploader("Plik GPX", type=["gpx"], help="Np. trasa zapisana w Stravie, Komoot lub RideWithGPS – musi mieć wysokość.")
    st.subheader("Kolarz")
    mass = st.number_input("Waga kolarza [kg]", 35.0, 150.0, 60.0, 0.5)
    bike = st.number_input("Rower z wyposażeniem [kg]", 5.0, 40.0, 11.0, 0.5, help="Rower, bidony, licznik, narzędzia, strój.")
    ftp = st.number_input("FTP [W]", 80, 500, 259, 1)
    k = st.number_input("Kalibracja miernika mocy", 0.70, 1.20, 1.00, 0.01,
                        help="Moc rzeczywista = moc z licznika × ten współczynnik. Wyznacza go skrypt walidacja_modelu.py "
                             "na podjazdach kolarza (dla kolegi wyszło 0,88). Bez kalibracji zostaw 1,00.")
    st.subheader("Sprzęt i warunki")
    pos = st.selectbox("Pozycja na rowerze", list(POSITIONS), index=1)
    surf = st.selectbox("Nawierzchnia", list(SURFACES), index=0)
    st.subheader("Cel")
    st.session_state.setdefault("target_txt", "2:00:00")
    if "target_pending" in st.session_state:  # propozycja dla nowej trasy, ustawiona przed utworzeniem pola
        st.session_state["target_txt"] = st.session_state.pop("target_pending")
    target_txt = st.text_input("Czas docelowy (g:mm:ss lub g:mm)", key="target_txt",
                               help="Po wybraniu trasy wpisuje się tu czas jazdy na 60–75% FTP (im dłuższa trasa, tym mniej) – zmień go na swój cel.")
    pmax_pct = st.slider("Najwyższa moc na podjazdach [% FTP]", 80, 130, 100, 5,
                         help="Na długich trasach podjazdów powyżej FTP zwykle nie da się powtarzać bez kosztów na końcu.")

if source in EXAMPLES:
    file_name, display_name = EXAMPLES[source]
    raw = (EXAMPLES_DIR / file_name).read_bytes()
elif up is not None:
    file_name, display_name = up.name, None
    raw = up.getvalue()
else:
    st.title("Plan mocy na trasie")
    st.markdown(
        "Wgraj trasę w formacie GPX w panelu po lewej, wpisz wagę, FTP i czas, w jakim chcesz ją przejechać. "
        "Narzędzie policzy moc na każdym fragmencie trasy: mocniej pod górę, lżej z górki, tak żeby przy najmniejszym "
        "wysiłku zmieścić się w czasie.")
    st.stop()

try:
    route = cached_route(raw)
    if display_name:
        route.name = display_name
except Exception as e:  # zły plik nie może wywrócić aplikacji
    st.error(f"Nie udało się wczytać trasy: {e}")
    st.stop()

# nowa trasa: zaproponuj realny czas (stała moc 75% FTP), zamiast zostawiać czas z poprzedniej trasy
route_id = hashlib.sha1(raw).hexdigest()
if st.session_state.get("route_id") != route_id:
    st.session_state["route_id"] = route_id
    _r = Rider(mass_kg=mass, bike_kg=bike, extra_kg=0, cda=POSITIONS[pos], crr=SURFACES[surf])
    # intensywność możliwa do utrzymania zależy od długości jazdy: krótsza trasa 75% FTP, dłuższe mniej
    _t = trasa.times_for_power(0.75 * ftp * k, route.segments, _r).sum()
    for _pct in (0.70, 0.65, 0.60):
        if _t / 3600 <= 3:
            break
        _t = trasa.times_for_power(_pct * ftp * k, route.segments, _r).sum()
    st.session_state["target_pending"] = format_time(round(_t / 300) * 300)  # zaokrąglone do 5 min
    st.rerun()

try:
    parts = target_txt.strip().split(":")
    target_s = parse_time(target_txt + (":00" if len(parts) == 2 else ""))
except ValueError as e:
    st.error(str(e))
    st.stop()

rider = Rider(mass_kg=mass, bike_kg=bike, extra_kg=0, cda=POSITIONS[pos], crr=SURFACES[surf])
rider_tuple = (rider.mass_kg, rider.bike_kg, rider.extra_kg, rider.cda, rider.crr, rider.efficiency)
p_max = ftp * pmax_pct / 100
pc, pv, t_min = cached_plans(raw, rider_tuple, float(target_s), p_max, k)

st.title(route.name)
st.markdown(f"**{route.length_km:.1f} km** · przewyższenie **{route.gain_m:.0f} m** · "
            f"czas docelowy **{format_time(target_s)}**")

if pv is None:
    st.error(f"Tego czasu nie da się osiągnąć przy mocy do {pmax_pct}% FTP ({p_max:.0f} W) na całej trasie. "
             f"Najkrótszy możliwy czas przy tych ustawieniach to ok. {format_time(t_min)}.")
    st.stop()

seg = route.segments
tab_v = trasa.plan_table(route, rider, pv, k)
tab_c = trasa.plan_table(route, rider, pc, k)
np_v = trasa.normalized_power(tab_v["moc_licznik_W"].to_numpy(), tab_v["czas_s"].to_numpy())
np_c = trasa.normalized_power(tab_c["moc_licznik_W"].to_numpy(), tab_c["czas_s"].to_numpy())
avg_v = float(np.average(tab_v["moc_licznik_W"], weights=tab_v["czas_s"]))
if_v = np_v / ftp
hours = target_s / 3600

# orientacyjne granice intensywności (IF = NP / FTP) dla jazd o danej długości, wg typowych zaleceń treningowych
if hours <= 1.5:
    if_limit = 0.95
elif hours <= 3:
    if_limit = 0.85
elif hours <= 5:
    if_limit = 0.78
else:
    if_limit = 0.70

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Średnia moc", f"{avg_v:.0f} W")
m2.metric("NP planu", f"{np_v:.0f} W", f"{np_v - np_c:+.0f} W wobec stałej mocy", delta_color="inverse")
m3.metric("Intensywność (IF)", f"{if_v:.2f}", help="NP / FTP")
m4.metric("Średnia prędkość", f"{route.length_km / hours:.1f} km/h")
m5.metric("W/kg (średnio)", f"{avg_v / mass:.2f}")

if if_v > if_limit:
    st.warning(f"IF {if_v:.2f} to dużo jak na {hours:.1f} h jazdy (orientacyjnie do ok. {if_limit:.2f}). "
               "Plan może być trudny do utrzymania do końca – rozważ dłuższy czas docelowy.")
else:
    st.success(f"IF {if_v:.2f} mieści się w typowym zakresie dla {hours:.1f} h jazdy (orientacyjnie do ok. {if_limit:.2f}).")
st.caption(f"Ten sam czas jazdą stałą mocą wymagałby {pc[0] / k:.0f} W na całej trasie (NP {np_c:.0f} W).")

# ---------------------------------------------------------------- wykres

km = (seg["start_m"] + seg["length_m"] / 2) / 1000
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.45, 0.55], vertical_spacing=0.05)
fig.add_trace(wykresy.profile_trace(km, seg["ele"], tab_v["moc_licznik_W"]), row=1, col=1)
fig.add_trace(go.Scatter(x=km, y=seg["ele"], mode="lines", line=dict(width=0), showlegend=False,
                         customdata=np.c_[tab_v["moc_licznik_W"], seg["grade"]],
                         hovertemplate="nachylenie %{customdata[1]:.1f}%<br>moc %{customdata[0]:.0f} W<extra></extra>"),
              row=1, col=1)
fig.add_trace(wykresy.colorbar_trace(tab_v["moc_licznik_W"]), row=1, col=1)
fig.add_trace(go.Scatter(x=km, y=tab_v["moc_licznik_W"].rolling(5, center=True, min_periods=1).mean(), mode="lines",
                         name="Plan zmienny", line=dict(color="#D4602A", width=2)), row=2, col=1)
fig.add_trace(go.Scatter(x=km, y=tab_c["moc_licznik_W"], mode="lines", name="Stała moc",
                         line=dict(color="#2D6DB3", width=1.5, dash="dash")), row=2, col=1)
fig.add_hline(y=ftp, line=dict(color="#999", dash="dot", width=1), row=2, col=1, annotation_text=f"FTP {ftp} W")
fig.update_layout(height=560, margin=dict(l=10, r=10, t=20, b=10), hovermode="x unified",
                  legend=dict(orientation="h", y=1.06, x=0), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
fig.update_xaxes(gridcolor=wykresy.GRID)
fig.update_xaxes(title_text="km", row=2, col=1)
fig.update_yaxes(title_text="m n.p.m.", row=1, col=1, gridcolor=wykresy.GRID, range=wykresy.elevation_range(seg["ele"]))
fig.update_yaxes(title_text="W (licznik)", row=2, col=1, gridcolor=wykresy.GRID, rangemode="tozero")
st.plotly_chart(fig, width="stretch", config={"displaylogo": False})

# ---------------------------------------------------------------- tabela fragmentów

st.subheader("Plan fragment po fragmencie")
sec = licznik.workout_sections(tab_v)
sec["czas_od_startu"] = sec["czas_s"].cumsum()
show = pd.DataFrame({
    "od km": sec["od_km"].round(1), "do km": sec["do_km"].round(1),
    "nachylenie śr. [%]": sec["nachylenie_sr"].round(1), "moc [W]": sec["moc_W"].round(0).astype(int),
    "% FTP": (100 * sec["moc_W"] / ftp).round(0).astype(int), "prędkość [km/h]": sec["predkosc_kmh"].round(1),
    "czas fragmentu": sec["czas_s"].map(format_time), "na mecie po": sec["czas_od_startu"].map(format_time),
})
st.dataframe(show, hide_index=True, width="stretch", height=min(420, 36 * (len(show) + 1) + 4))
settings = {
    "wersja": 1, "trasa_plik": file_name, "trasa_sha1": hashlib.sha1(raw).hexdigest(), "trasa_nazwa": route.name,
    "waga_kg": mass, "rower_kg": bike, "ftp_W": ftp, "kalibracja_k": k, "pozycja": pos, "nawierzchnia": surf,
    "czas_docelowy": target_txt, "moc_max_proc_ftp": pmax_pct,
    "plan_czas_s": round(float(tab_v["czas_s"].sum())), "plan_np_W": round(np_v), "plan_moc_sr_W": round(avg_v),
}
workout = licznik.workout_fit(sec, f"{route.name[:20]} {target_txt}")
d1, d2, d3 = st.columns(3)
d3.download_button("Trening na licznik (FIT)", workout, f"plan_{Path(file_name).stem}_trening.fit", "application/octet-stream",
                   width="stretch", help="Każdy fragment planu to krok treningu po dystansie z przedziałem mocy ±5%. "
                   "Garmin Edge: skopiuj plik do folderu Garmin/NewFiles i uruchom trening razem z trasą na starcie.")
d1.download_button("Pobierz plan (CSV)", csv_bytes(show), f"plan_{Path(file_name).stem}.csv", "text/csv", width="stretch")
d2.download_button("Zapisz ustawienia planu (do testu)", json.dumps(settings, ensure_ascii=False, indent=2).encode("utf-8"),
                   f"plan_{Path(file_name).stem}.json", "application/json", width="stretch",
                   help="Plik potrzebny na stronie „Porównanie z planem”: odtwarza dokładnie ten plan po jeździe.")

with st.expander("Jak to jest liczone"):
    st.markdown(f"""
- Trasa jest dzielona na odcinki po {trasa.SEGMENT_M} m. Nachylenie wynika z wysokości w pliku GPX, wygładzonej na {trasa.SMOOTH_M} m.
- Prędkość na odcinku wynika z bilansu mocy: grawitacja, opór toczenia (Crr {rider.crr}) i opór powietrza (CdA {rider.cda} m²),
  przy masie {rider.system_kg:.1f} kg i sprawności napędu {rider.efficiency}. Wiatr nie jest uwzględniony.
  Na zjazdach prędkość jest ograniczona do {trasa.MAX_SPEED_KMH} km/h (hamowanie przed zakrętami).
- Plan zmienny wybiera moc na każdym odcinku tak, żeby zmieścić się w czasie przy najniższym NP: tam, gdzie wat daje
  najwięcej czasu (podjazdy, wolne fragmenty), moc rośnie, a na zjazdach spada. Moc nie przekracza {pmax_pct}% FTP.
- Na jazdach kolegi model przewidywał czas całej jazdy z błędem średnio ok. 5%, a czas podjazdów po kalibracji ok. 4%.
- Granica IF dla danej długości jazdy jest orientacyjna i nie uwzględnia zmęczenia narastającego w trakcie jazdy.
""")
