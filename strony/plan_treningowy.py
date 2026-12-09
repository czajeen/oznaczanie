"""Plan treningowy pod trasę i czas: czy cel jest realny i jak do niego dojść."""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import analiza  # noqa: E402
import plan_treningowy as pt  # noqa: E402
import trasa  # noqa: E402
import wykresy  # noqa: E402
from data_io import csv_bytes, format_time, parse_time  # noqa: E402
from model_fizyczny import Rider  # noqa: E402
from wspolne import auto_hr_max, load_summaries, ride_files  # noqa: E402

POSITIONS = {"wyprostowana (rower turystyczny)": 0.40, "ręce na klamkach": 0.32, "dolny chwyt": 0.28, "lemondka (jazda na czas)": 0.24}
SURFACES = {"dobry asfalt": 0.004, "słaby asfalt": 0.006, "szuter": 0.008}
EX_DIR = ROOT / "przyklady"
LAYOUT = dict(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=30, b=10),
              legend=dict(orientation="h", y=1.1, x=0))
KIND_COLORS = {"wytrzymałość": "#3A86FF", "sweet spot": "#F2B134", "tempo": "#2BA84A", "próg": "#E8622C",
               "VO2max": "#C0392B", "podjazdy": "#9B5DE5", "aktywacja": "#00B8A9", "test": "#18212B", "start": "#7D3C98"}


def zone_color(pct: float) -> str:
    for (_, lo, hi), c in zip(analiza.POWER_ZONES, ["#9AA5B1", "#3A86FF", "#2BA84A", "#F2B134", "#E8622C", "#C0392B", "#7D3C98"]):
        if lo <= pct < hi:
            return c
    return "#7D3C98"


@st.cache_resource(show_spinner="Przygotowuję model trasy…")
def solver_for(raw: bytes, rider_tuple: tuple, k: float) -> tuple[pt.RouteSolver, trasa.Route]:
    route = trasa.load_route(raw)
    return pt.RouteSolver(route, Rider(*rider_tuple), k), route


@st.cache_data(show_spinner="Liczę, jakie FTP jest potrzebne i jaki czas jest realny…")
def feasibility(raw: bytes, rider_tuple: tuple, k: float, target_s: float, ftps: tuple) -> tuple:
    solver, _ = solver_for(raw, rider_tuple, k)
    req = solver.required_ftp(target_s)
    times = tuple(solver.finish_time(f) for f in ftps)
    return req, times


def next_monday(d: dt.date) -> dt.date:
    return d + dt.timedelta(days=(7 - d.weekday()) % 7 or 7) if d.weekday() else d


# ---------------------------------------------------------------- panel boczny

files = ride_files()
with st.sidebar:
    st.header("Plan treningowy")
    st.subheader("Cel")
    source = st.radio("Trasa", [*trasa.EXAMPLES, "Własny plik GPX"], index=1, key="plan_route")
    up = st.file_uploader("Plik GPX", type=["gpx"]) if source == "Własny plik GPX" else None
    target_txt = st.text_input("Czas docelowy (g:mm)", "6:00")
    today = dt.date.today()
    event = st.date_input("Data startu", today + dt.timedelta(weeks=13) + dt.timedelta(days=(5 - today.weekday()) % 7),
                          min_value=today + dt.timedelta(days=7), format="DD.MM.YYYY")
    start = st.date_input("Początek planu", next_monday(today), format="DD.MM.YYYY", key="plan_start")

    st.subheader("Kolarz")
    ftp = st.number_input("FTP na początku planu [W]", 80, 600, 259, 1,
                          help="Najlepiej z testu. Gdy wgrywasz treningi, dalsze FTP plan wylicza sam: z testów w planie "
                               "i z mocnych jazd.")
    mass = st.number_input("Waga [kg]", 35.0, 150.0, 60.0, 0.5)
    bike = st.number_input("Rower z wyposażeniem [kg]", 5.0, 40.0, 11.0, 0.5)
    k = st.number_input("Kalibracja miernika mocy", 0.70, 1.20, 1.00, 0.01,
                        help="Jak w planerze trasy: moc rzeczywista = moc z licznika × współczynnik.")
    pos = st.selectbox("Pozycja na rowerze", list(POSITIONS), index=1)
    surf = st.selectbox("Nawierzchnia", list(SURFACES), index=0)

    st.subheader("Czas na trening")
    use_data = st.checkbox("Uwzględnij moje treningi z „Analizy treningu”", value=bool(files), disabled=not files,
                           help="Obecna forma (CTL) i średnia liczba godzin z ostatnich 6 tygodni. "
                                "Bez wgranych treningów wpisz je ręcznie.")
    hours_now_in = st.number_input("Obecnie trenuję [h/tydzień]", 1.0, 30.0, 6.0, 0.5, disabled=use_data)
    hours_max = st.number_input("Mogę trenować najwyżej [h/tydzień]", 2.0, 30.0, 10.0, 0.5)
    days = st.select_slider("Dni treningowe w tygodniu", [3, 4, 5, 6], value=5)
    adapt_chk = st.checkbox("Dopasowuj plan po każdym treningu", value=True, disabled=not use_data,
                            help="Wymaga wgranych treningów (zakładka „Analiza treningu”). Ocena wykonania, nowe FTP, "
                                 "poziom trudności, przeniesione treningi, objętość i zmęczenie.")
    with st.expander("Zaawansowane"):
        as_of = st.date_input("Licz plan na dzień", today, format="DD.MM.YYYY",
                              help="Do sprawdzania dopasowania wstecz: plan liczony tak, jakby dziś był ten dzień "
                                   "(treningi późniejsze są pomijane).")

# ---------------------------------------------------------------- trasa i dane

if source in trasa.EXAMPLES:
    fname, disp = trasa.EXAMPLES[source]
    raw = (EX_DIR / fname).read_bytes()
elif up is not None:
    raw, disp = up.getvalue(), None
else:
    st.title("Plan treningowy")
    st.info("Wgraj plik GPX trasy albo wybierz trasę przykładową w panelu po lewej.")
    st.stop()

try:
    target_s = parse_time(target_txt + (":00" if len(target_txt.split(":")) == 2 else ""))
except ValueError as e:
    st.error(str(e))
    st.stop()

rider = Rider(mass_kg=mass, bike_kg=bike, extra_kg=0, cda=POSITIONS[pos], crr=SURFACES[surf])
rt = (rider.mass_kg, rider.bike_kg, rider.extra_kg, rider.cda, rider.crr, rider.efficiency)
solver, route = solver_for(raw, rt, k)
name = disp or route.name

today = as_of
ctl0 = atl0 = None
hours_now = hours_now_in
S = pd.DataFrame()
if use_data and files:
    S = load_summaries(files, ftp, auto_hr_max(files))
    if not S.empty:
        S = S[S["start"].dt.date <= today]  # „Licz plan na dzień”: późniejsze jazdy pomijamy
    if not S.empty:
        load = analiza.daily_load(S[S["tss"].notna()])
        load = load[load["data"] <= pd.Timestamp(today)]
        if len(load):
            ctl0, atl0 = float(load.iloc[-1]["ctl"]), float(load.iloc[-1]["atl"])
        before = S[S["start"].dt.date < min(start, today)]  # godziny sprzed planu: punkt wyjścia objętości
        before = before[before["start"] >= pd.Timestamp(min(start, today)) - pd.Timedelta(weeks=6)]
        hours_now = max(1.0, before["czas_s"].sum() / 3600 / 6) if len(before) else hours_now_in
if ctl0 is None:  # bez danych: forma z deklarowanych godzin (ok. 50 TSS na godzinę jazdy w strefie 2)
    ctl0 = atl0 = hours_now * 50 / 7

adapt_on = bool(adapt_chk and use_data and not S.empty and today >= start)
ftp_now, A = float(ftp), None
if adapt_on:  # pierwsze przejście: aktualne FTP z testów i jazd (nie zależy od prognozy czasu startu)
    _pre = pt.PlanInput(start=start, event=event, ftp=float(ftp), hours_now=hours_now, hours_max=hours_max, days=days,
                        event_hours=target_s / 3600, climbing=True, climb_pct=85, event_if=0.7)
    ftp_now = pt.adapt_plan(_pre, S, today)[2].ftp

weeks_total = max(1, (event - start).days // 7)
weeks = max(1, (event - max(start, today)).days // 7)  # tygodnie, które jeszcze zostały
gains = pt.ftp_gain_scenarios(weeks, ctl0)
ftps = (ftp_now,) + tuple(ftp_now * (1 + g / 100) for g in gains.values())
req, times = feasibility(raw, rt, k, float(target_s), ftps)
t_now, t_cons, t_typ, t_opt = times
f_cons, f_typ, f_opt = ftps[1:]

# ---------------------------------------------------------------- werdykt

st.title(f"Plan treningowy: {name} w {format_time(target_s)}")
st.markdown(f"**{route.length_km:.0f} km** · przewyższenie **{route.gain_m:.0f} m** · start **{event:%d.%m.%Y}** "
            f"(za {weeks} tyg.) · obecna forma CTL **{ctl0:.0f}** · FTP **{ftp_now:.0f} W**"
            + (" (z wykonanych treningów)" if adapt_on and abs(ftp_now - ftp) >= 1 else ""))

if req is None or req > f_opt:
    verdict, box = "Raczej niemożliwe w tym terminie", st.error
elif req <= ftp_now:
    verdict, box = "W zasięgu już teraz", st.success
elif req <= f_typ:
    verdict, box = "Realne przy wykonaniu planu", st.success
else:
    verdict, box = "Ambitne – tylko w optymistycznym scenariuszu", st.warning

need_if = pt.sustainable_if(target_s / 3600)
req_txt = (f"wymaga FTP ok. **{req:.0f} W ({req / mass:.1f} W/kg)**, czyli {req / ftp_now * 100 - 100:+.0f}% względem obecnego"
           if req else "wymaga mocy poza zakresem modelu")
box(f"**{verdict}.** Przejazd w {format_time(target_s)} {req_txt}. W {weeks} tygodni realny przyrost FTP to ok. "
    f"{gains['ostrożnie']:.0f}–{gains['optymistycznie']:.0f}% (typowo {gains['typowo']:.0f}%), czyli do ok. {f_typ:.0f} W.")

c = st.columns(4)
c[0].metric("FTP potrzebne na cel", f"{req:.0f} W" if req else "> 900 W", f"{req / mass:.1f} W/kg" if req else None, delta_color="off")
c[1].metric("FTP po planie (typowo)", f"{f_typ:.0f} W", f"{f_typ / mass:.1f} W/kg", delta_color="off")
c[2].metric("Czas dziś", format_time(round(t_now / 60) * 60))
c[3].metric("Czas po planie (typowo)", format_time(round(t_typ / 60) * 60),
            f"{(t_typ - target_s) / 60:+.0f} min wobec celu", delta_color="inverse")

sc = pd.DataFrame({
    "scenariusz": ["dziś", "ostrożnie", "typowo", "optymistycznie"],
    "przyrost FTP": ["–"] + [f"+{g:.0f}%" for g in gains.values()],
    "FTP [W]": [round(f) for f in ftps], "W/kg": [round(f / mass, 2) for f in ftps],
    "przewidywany czas": [format_time(round(t / 60) * 60) for t in times],
})
st.dataframe(sc, hide_index=True, width="content")
st.caption(f"Model zakłada optymalny rozkład mocy (jak w „Planie trasy”), moc nie wyższą niż FTP na podjazdach i intensywność "
           f"możliwą do utrzymania przez tyle godzin (dla {target_s / 3600:.1f} h: IF ok. {need_if:.2f}). Bez wiatru, postojów i "
           "jazdy w grupie. Przyrost FTP zależy od obecnej formy: im wyższe CTL, tym mniejszy zapas.")

plan_target = max(target_s, t_typ)
if plan_target > target_s:
    st.info(f"Plan poniżej jest ułożony pod realny cel: **ok. {format_time(round(t_typ / 300) * 300)}** "
            f"(typowy scenariusz). Treningi są w % FTP, więc pasują do każdego wyniku testu.")
climb_pct = solver.climb_pct(plan_target, f_typ)
event_if = pt.sustainable_if(plan_target / 3600)
climbing = route.gain_m / max(route.length_km, 1) > 12

# ---------------------------------------------------------------- plan

pi = pt.PlanInput(start=start, event=event, ftp=float(ftp), hours_now=hours_now, hours_max=hours_max, days=days,
                  event_hours=plan_target / 3600, climbing=climbing, climb_pct=climb_pct, event_if=event_if)
if adapt_on:
    W, R, A = pt.adapt_plan(pi, S, today)
    fut = R[R["data"] >= A.adapt_from]
    L = A.history
    if len(fut):
        L = pd.concat([L, pt.project_load(fut, A.adapt_from, A.ctl, A.atl)], ignore_index=True)
else:
    W, R = pt.build_plan(pi)
    R = R.assign(status="zaplanowany", wynik="", jazda="", tss_wyk=None)
    L = pt.project_load(R, start, ctl0, atl0)

# ---------------------------------------------------------------- dopasowanie

if A is not None:
    st.header("Dopasowanie po wykonanych treningach")
    done = R[R["data"] < A.adapt_from]
    ev = done[done["status"] != "pominięty"]
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("FTP aktualne", f"{A.ftp:.0f} W", f"{A.ftp - ftp:+.0f} W od początku planu", delta_color="normal")
    a2.metric("Poziom trudności treningów", f"{A.intensity:.0%}",
              help="Mnożnik mocy w odcinkach głównych kolejnych treningów jakościowych. Rośnie, gdy treningi "
                   "przychodzą łatwo, spada po nieudanych. Po nowym FTP wraca do 100%.")
    a3.metric("Wykonane treningi", f"{len(ev)} z {len(done)}",
              f"realizacja {A.compliance:.0%} (14 dni)" if A.compliance is not None else None, delta_color="off")
    a4.metric("Świeżość (TSB) dziś", f"{A.ctl - A.atl:+.0f}", f"forma CTL {A.ctl:.0f}", delta_color="off")
    if A.log:
        st.markdown("**Zmiany w planie wynikające z treningów**")
        st.markdown("\n".join(f"- **{d:%d.%m}** – {t}" for d, t in A.log[-12:]))
        if len(A.log) > 12:
            st.caption(f"…oraz {len(A.log) - 12} wcześniejszych zmian.")
    else:
        st.caption("Na razie bez zmian – treningi wykonywane zgodnie z planem.")
    last = done.tail(8).iloc[::-1]
    if len(last):
        st.markdown("**Ostatnie treningi z planu**")
        st.dataframe(pd.DataFrame({
            "dzień": [f"{r.dzien} {r.data:%d.%m}" for r in last.itertuples()],
            "plan": [r.trening.name for r in last.itertuples()],
            "ocena": [f"{pt.STATUS_ICON.get(r.status, '')} {r.status}" for r in last.itertuples()],
            "szczegóły": [r.wynik for r in last.itertuples()],
            "jazda": [r.jazda for r in last.itertuples()],
        }), hide_index=True, width="stretch")
    if len(A.extra):
        st.caption(f"Jazdy spoza planu w tym okresie: {len(A.extra)} (wliczone do formy i do szacowania FTP).")

st.header("Plan tydzień po tygodniu")
f1, f2, f3 = st.columns(3)
f1.metric("Treningi do końca planu", len(R[R["trening"].map(lambda w: w.kind != "start") & (R["data"] >= today)]))
f2.metric("Forma (CTL) w dniu startu", f"{L.iloc[-1]['ctl']:.0f}", f"{L.iloc[-1]['ctl'] - (A.ctl if A else ctl0):+.0f} od dziś",
          delta_color="off")
f3.metric("Świeżość (TSB) w dniu startu", f"{L.iloc[-1]['tsb']:+.0f}",
          help="Dodatnie TSB = wypoczęty. Na ważny start celuje się zwykle w ok. +5 do +15.")

fig = make_subplots(specs=[[{"secondary_y": True}]])
for ph, color in pt.PHASE_COLORS.items():
    part = W[W["faza"] == ph]
    if len(part):
        fig.add_trace(go.Bar(x=part["od"], y=part["godziny"], name=pt.PHASE_NAMES[ph], marker_color=color,
                             marker_pattern_shape=["/" if l else "" for l in part["lekki"]],
                             customdata=np.c_[part["tydzien"], part["tss"]],
                             hovertemplate="tydzień %{customdata[0]}<br>%{y:.1f} h · TSS %{customdata[1]:.0f}<extra></extra>"))
Lp, Lh = L[L["data"] >= pd.Timestamp(today)], L[L["data"] <= pd.Timestamp(today)]
if A is not None and len(Lh):
    fig.add_trace(go.Scatter(x=Lh["data"], y=Lh["ctl"], name="forma wykonana (CTL)", line=dict(color="#18212B", width=3)),
                  secondary_y=True)
fig.add_trace(go.Scatter(x=Lp["data"], y=Lp["ctl"], name="prognoza formy (CTL)", line=dict(color="#18212B", width=2, dash="dash")),
              secondary_y=True)
fig.add_trace(go.Scatter(x=L["data"], y=L["tsb"], name="świeżość (TSB)", line=dict(color="#2BA84A", width=1, dash="dot")),
              secondary_y=True)
fig.add_vline(x=pd.Timestamp(event), line=dict(color="#C0392B", width=2))
fig.add_vline(x=pd.Timestamp(today), line=dict(color="#888", width=1, dash="dot"))
fig.update_layout(height=380, barmode="stack", **LAYOUT)
fig.update_xaxes(gridcolor=wykresy.GRID)
fig.update_yaxes(title_text="godziny w tygodniu", gridcolor=wykresy.GRID, secondary_y=False)
fig.update_yaxes(title_text="CTL / TSB", showgrid=False, tickformat=".0f", secondary_y=True)
st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
st.caption("Kreskowane słupki: tygodnie lżejsze (regeneracja co czwarty tydzień). Czerwona linia: dzień startu. "
           "Baza buduje wytrzymałość (sweet spot, tempo, długie jazdy), budowa podnosi FTP i VO2max, przygotowanie "
           "specjalne odtwarza wysiłek startowy" + (" – długie podjazdy w tempie startu" if climbing else "") +
           ", ostatni tydzień to odpoczynek z krótkim rozruchem.")

this_week = int(np.clip((today - (start - dt.timedelta(days=start.weekday()))).days // 7 + 1, 1, len(W)))
for wk in W.itertuples():
    part = R[R["tydzien"] == wk.tydzien]
    end = wk.od + dt.timedelta(days=6)
    title = (f"Tydzień {wk.tydzien} · {wk.od:%d.%m}–{end:%d.%m} · {pt.PHASE_NAMES[wk.faza]}"
             f"{' (lżejszy)' if wk.lekki else ''} · {wk.godziny:.1f} h · TSS {wk.tss:.0f}")
    with st.expander(title, expanded=(wk.tydzien == this_week)):
        st.dataframe(pd.DataFrame({
            "dzień": [f"{r.dzien} {r.data:%d.%m}" for r in part.itertuples()],
            "trening": [r.trening.name for r in part.itertuples()],
            "czas": [format_time(r.trening.duration_s) for r in part.itertuples()],
            "TSS": [round(r.trening.tss) for r in part.itertuples()],
            "status": [f"{pt.STATUS_ICON.get(r.status, '')} {r.status}" + (f" ({r.wynik})" if r.wynik and r.status in
                       ("przeniesiony", "zmieniony") else "") for r in part.itertuples()],
            "gdzie": ["na zewnątrz" if r.trening.outdoor else "trenażer lub na zewnątrz" for r in part.itertuples()],
            "opis": [r.trening.note for r in part.itertuples()],
        }), hide_index=True, width="stretch")

# ---------------------------------------------------------------- treningi do pobrania

st.header("Treningi na licznik i trenażer")
opts = {i: f"{r.data:%d.%m} {r.dzien} · {r.trening.name} · {format_time(r.trening.duration_s)}"
        for i, r in R.iterrows() if r.trening.kind != "start" and (A is None or r.data >= A.adapt_from)}
default = next(iter(opts))
sel = st.selectbox("Trening", list(opts), index=list(opts).index(default), format_func=opts.get)
wo = R.loc[sel, "trening"]
x0 = np.cumsum([0] + [s[0] for s in wo.steps])[:-1] / 60
wf = go.Figure(go.Bar(x=x0 + np.array([s[0] for s in wo.steps]) / 120, y=[s[1] for s in wo.steps],
                      width=[s[0] / 60 for s in wo.steps], marker_color=[zone_color(s[1]) for s in wo.steps],
                      customdata=[[s[2], round(s[1] / 100 * ftp_now), format_time(s[0])] for s in wo.steps],
                      hovertemplate="%{customdata[0]}<br>%{y:.0f}% FTP (%{customdata[1]} W) · %{customdata[2]}<extra></extra>"))
wf.add_hline(y=100, line=dict(color="#999", dash="dot", width=1), annotation_text="FTP")
wf.update_layout(height=260, bargap=0, **LAYOUT, showlegend=False)
wf.update_xaxes(title_text="minuty", gridcolor=wykresy.GRID)
wf.update_yaxes(title_text="% FTP", gridcolor=wykresy.GRID, rangemode="tozero")
st.plotly_chart(wf, width="stretch", config={"displaylogo": False})
st.caption(f"{wo.note} · TSS {wo.tss:.0f}")

plan_rows = pd.DataFrame({
    "data": [r.data for r in R.itertuples()], "dzień": [r.dzien for r in R.itertuples()],
    "tydzień": [r.tydzien for r in R.itertuples()], "faza": [pt.PHASE_NAMES[r.faza] for r in R.itertuples()],
    "trening": [r.trening.name for r in R.itertuples()], "czas": [format_time(r.trening.duration_s) for r in R.itertuples()],
    "TSS": [round(r.trening.tss) for r in R.itertuples()], "status": [r.status for r in R.itertuples()],
    "ocena": [r.wynik for r in R.itertuples()], "opis": [r.trening.note for r in R.itertuples()],
})
d1, d2, d3 = st.columns(3)
safe = "".join(ch if ch.isalnum() else "_" for ch in wo.name)[:40]
d1.download_button("Ten trening (FIT)", pt.workout_fit(wo), f"{safe}.fit", "application/octet-stream", width="stretch",
                   help="Kroki czasowe z przedziałem mocy w % FTP – licznik przeliczy je na waty według FTP ustawionego w nim.")
d2.download_button("Pozostałe treningi (ZIP: FIT + CSV)", pt.plan_zip(R[R["data"] >= (A.adapt_from if A else start)], csv_bytes(plan_rows)), "plan_treningowy.zip",
                   "application/zip", width="stretch")
d3.download_button("Plan w Excelu (CSV)", csv_bytes(plan_rows), "plan_treningowy.csv", "text/csv", width="stretch")
st.caption("Garmin: pliki FIT do folderu Garmin/NewFiles. Wahoo, Zwift, MyWhoosh: najprościej przez Intervals.icu lub "
           "TrainingPeaks (import pliku FIT, synchronizacja z urządzeniem).")

# ---------------------------------------------------------------- realizacja

if not S.empty:
    done = S[(S["start"].dt.date >= start) & (S["start"].dt.date <= min(today, event)) & S["tss"].notna()]
    past = W[W["od"] <= today]
    if len(past):
        st.header("Realizacja planu")
        done_w = done.assign(tydzien=((done["start"].dt.date - (start - dt.timedelta(days=start.weekday())))
                                      .map(lambda d: d.days // 7 + 1))).groupby("tydzien")["tss"].sum()
        cmp_ = past.assign(wykonane=past["tydzien"].map(done_w).fillna(0))
        rf = go.Figure()
        rf.add_trace(go.Bar(x=cmp_["tydzien"], y=cmp_["tss"], name="plan", marker_color="#9AA5B1"))
        rf.add_trace(go.Bar(x=cmp_["tydzien"], y=cmp_["wykonane"], name="wykonane", marker_color="#3A86FF"))
        rf.update_layout(height=300, barmode="group", **LAYOUT)
        rf.update_xaxes(title_text="tydzień planu", dtick=1)
        rf.update_yaxes(title_text="TSS", gridcolor=wykresy.GRID)
        st.plotly_chart(rf, width="stretch", config={"displaylogo": False})
        full = cmp_[cmp_["od"].map(lambda d: d + dt.timedelta(days=6) < today)]
        if len(full):
            ratio = full["wykonane"].sum() / max(full["tss"].sum(), 1)
            if ratio < 0.8:
                st.warning(f"Wykonujesz ok. {ratio:.0%} zaplanowanego obciążenia. Zmniejsz „Mogę trenować najwyżej” "
                           "do realnej liczby godzin – plan i prognoza czasu przeliczą się.")
            else:
                st.success(f"Wykonujesz ok. {ratio:.0%} zaplanowanego obciążenia.")
    else:
        st.caption("Realizacja planu pojawi się tutaj, gdy wgrasz treningi z okresu planu w „Analizie treningu”.")
