"""Analiza treningu: pojedyncza jazda, tendencje w czasie i profil kolarza."""

from __future__ import annotations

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
import profil  # noqa: E402
import wykresy  # noqa: E402
from data_io import csv_bytes, format_time, load_activity  # noqa: E402
from wspolne import DATA_DIR, auto_hr_max, load_summaries, ride_files, terrain_ride  # noqa: E402

ZONE_COLORS = ["#9AA5B1", "#3A86FF", "#2BA84A", "#F2B134", "#E8622C", "#C0392B", "#7D3C98"]
HR_COLORS = ["#9AA5B1", "#3A86FF", "#2BA84A", "#F2B134", "#C0392B"]
LAYOUT = dict(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=30, b=10),
              legend=dict(orientation="h", y=1.08, x=0))


def style(fig, height=360):
    fig.update_layout(height=height, **LAYOUT)
    fig.update_xaxes(gridcolor=wykresy.GRID)
    fig.update_yaxes(gridcolor=wykresy.GRID)
    return fig


def dur_label(s: int) -> str:
    return f"{s} s" if s < 60 else (f"{s // 60} min" if s < 3600 else f"{s // 3600} h")


# ---------------------------------------------------------------- panel boczny

with st.sidebar:
    st.header("Analiza treningu")
    ups = st.file_uploader("Dodaj treningi", type=["fit", "gz", "zip", "csv"], accept_multiple_files=True,
                           help="Pliki FIT, .fit.gz ze Stravy, .zip z Garmin Connect albo całe archiwum konta Strava "
                                "(Ustawienia → Moje konto → Pobierz archiwum) – z archiwum zapisują się wszystkie jazdy rowerowe.")
    for up in ups or []:
        key = f"imported_{up.name}_{up.size}"
        if not st.session_state.get(key):
            with st.spinner(f"Zapisuję {up.name}…"):
                saved = analiza.import_files(up.getvalue(), up.name, DATA_DIR)
            st.session_state[key] = True
            st.toast(f"Dodano {len(saved)} plik(ów) z {up.name}")

    if st.button("Wczytaj przykładowe treningi", width="stretch",
                 help="Dwa treningi na trenażerze: mój (FTP ok. 200 W) i kolegi (FTP 259 W, zanonimizowany – "
                      "bez GPS i godziny). Pliki CSV z folderu przyklady/treningi."):
        added = analiza.add_examples(ROOT / "przyklady" / "treningi", DATA_DIR)
        st.toast(f"Dodano przykładowe treningi: {len(added)}")

    st.subheader("Kolarz")
    ftp = st.number_input("FTP [W]", 80, 500, 259, 1)
    mass = st.number_input("Waga [kg]", 35.0, 150.0, 60.0, 0.5)
    hr_in = st.number_input("Tętno maksymalne [ud/min]", 0, 230, 0, 1,
                            help="0 = przyjmij najwyższe tętno zarejestrowane w treningach.")

files = ride_files()
if not files:
    st.title("Analiza treningu")
    st.info("Dodaj treningi w panelu po lewej: pojedyncze pliki albo całe archiwum ze Stravy – albo kliknij "
            "„Wczytaj przykładowe treningi”. "
            f"Pliki zapisują się w folderze `{DATA_DIR}`.")
    st.stop()

hr_max = float(hr_in) if hr_in else auto_hr_max(files)
S = load_summaries(files, ftp, hr_max)
if S.empty:
    st.warning("Nie udało się odczytać żadnego treningu.")
    st.stop()
with_power = S[S["np"].notna()]

st.title("Analiza treningu")
st.caption(f"{len(S)} treningów ({int(S['trenazer'].sum())} na trenażerze), "
           f"{S['start'].min():%d.%m.%Y} – {S['start'].max():%d.%m.%Y} · FTP {ftp} W · tętno maks. {hr_max:.0f}")

tab1, tab2, tab3 = st.tabs(["Pojedynczy trening", "Tendencje", "Profil kolarza"])

# ================================================================ 1. pojedynczy trening
with tab1:
    labels = {i: f"{r.start:%Y-%m-%d} · {r.nazwa} · {r.dystans_km:.0f} km" + (" · trenażer" if r.trenazer else "")
              for i, r in S.iterrows()}
    i = st.selectbox("Trening", list(labels), format_func=labels.get)
    r = S.loc[i]
    act = load_activity(DATA_DIR / r.plik)
    d = act.data

    c = st.columns(6)
    c[0].metric("Czas jazdy", format_time(r.czas_s))
    c[1].metric("Dystans", f"{r.dystans_km:.1f} km")
    c[2].metric("Przewyższenie", f"{r.przewyzszenie_m:.0f} m" if pd.notna(r.przewyzszenie_m) else "–")
    c[3].metric("NP", f"{r.np:.0f} W" if pd.notna(r.np) else "–",
                f"średnio {r.moc_sr:.0f} W" if pd.notna(r.np) else None, delta_color="off")
    c[4].metric("IF · TSS", f"{r.if_:.2f} · {r.tss:.0f}" if pd.notna(r.np) else "–",
                help="IF = NP / FTP. TSS: obciążenie treningowe, 100 = godzina jazdy na FTP.")
    c[5].metric("Tętno śr. / maks.", f"{r.tetno_sr:.0f} / {r.tetno_max:.0f}" if pd.notna(r.tetno_sr) else "–")
    notes = []
    if pd.notna(r.praca_kj):
        notes.append(f"praca {r.praca_kj:.0f} kJ (ok. {r.praca_kj:.0f} kcal zużytych przez organizm)")
    if pd.notna(r.np):
        notes.append(f"NP {r.np / mass:.2f} W/kg")
    if pd.notna(r.decoupling):
        verdict = "dobra wytrzymałość tlenowa" if r.decoupling < 5 else "wyraźny dryf – zmęczenie, upał albo za mało jazd długich"
        notes.append(f"dryf tętna {r.decoupling:+.1f}% ({verdict})")
    if notes:
        st.caption(" · ".join(notes))

    efforts = analiza.detect_efforts(d["power"], ftp, d["heart_rate"]) if pd.notna(r.np) else pd.DataFrame()
    t_h = d["t"] / 3600
    has_alt = not r.trenazer and act.has("altitude")
    fig = make_subplots(rows=3 if has_alt else 2, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        row_heights=[0.5, 0.25, 0.25] if has_alt else [0.65, 0.35])
    if act.has("power"):
        fig.add_trace(go.Scatter(x=t_h, y=d["power"].rolling(10, center=True, min_periods=1).mean(), name="Moc (10 s)",
                                 line=dict(color="#D4602A", width=1.2)), row=1, col=1)
        fig.add_hline(y=ftp, line=dict(color="#999", dash="dot", width=1), row=1, col=1, annotation_text=f"FTP {ftp} W")
        for e in efforts.itertuples():
            fig.add_vrect(x0=e.start_s / 3600, x1=(e.start_s + e.czas_s) / 3600, row=1, col=1, line_width=0,
                          fillcolor="#F2B134" if e.rodzaj == "wysiłek" else "#C0392B", opacity=0.18)
    if act.has("heart_rate"):
        fig.add_trace(go.Scatter(x=t_h, y=d["heart_rate"], name="Tętno", line=dict(color="#C0392B", width=1)), row=2, col=1)
    if has_alt:
        fig.add_trace(go.Scatter(x=t_h, y=d["altitude"], name="Wysokość", fill="tozeroy", line=dict(color="#7F8C8D", width=1),
                                 fillcolor="rgba(127,140,141,0.3)"), row=3, col=1)
        fig.update_yaxes(range=wykresy.elevation_range(d["altitude"].dropna()), title_text="m", row=3, col=1)
    fig.update_yaxes(title_text="W", row=1, col=1, rangemode="tozero")
    fig.update_yaxes(title_text="ud/min", row=2, col=1)
    fig.update_xaxes(title_text="godziny od startu", row=3 if has_alt else 2, col=1)
    st.plotly_chart(style(fig, 520), width="stretch", config={"displaylogo": False})
    st.caption("Żółte pola: wykryte wysiłki (moc ≥ 90% FTP przez co najmniej 30 s). Czerwone: sprinty (5 s powyżej 150% FTP).")

    z1, z2 = st.columns(2)
    for col, zones, values, colors, title in [
        (z1, analiza.POWER_ZONES, r.strefy_mocy, ZONE_COLORS, "Czas w strefach mocy"),
        (z2, analiza.HR_ZONES, r.strefy_tetna, HR_COLORS, f"Czas w strefach tętna (% z {hr_max:.0f})"),
    ]:
        col.subheader(title)
        if isinstance(values, np.ndarray) and values.sum() > 0:
            pct = values / values.sum() * 100
            zl = [f"{n} ({lo}–{hi if hi < 1000 else '…'}%)" for n, lo, hi in zones]
            zf = go.Figure(go.Bar(y=zl, x=values / 60, orientation="h", marker_color=colors,
                                  text=[f"{m:.0f} min · {p:.0f}%" for m, p in zip(values / 60, pct)], textposition="auto"))
            zf.update_yaxes(autorange="reversed")
            zf.update_xaxes(title_text="minuty")
            col.plotly_chart(style(zf, 300), width="stretch", config={"displaylogo": False})
        else:
            col.caption("Brak danych.")

    if len(efforts):
        st.subheader(f"Wysiłki ({len(efforts)})")
        st.dataframe(pd.DataFrame({
            "rodzaj": efforts["rodzaj"], "start": efforts["start_s"].map(format_time), "czas": efforts["czas_s"].map(format_time),
            "moc śr. [W]": efforts["moc_sr"].round(0), "% FTP": efforts["proc_ftp"].round(0),
            "W/kg": (efforts["moc_sr"] / mass).round(2), "moc maks. [W]": efforts["moc_max"].round(0),
            "tętno śr.": efforts["tetno_sr"].round(0), "tętno maks.": efforts["tetno_max"].round(0),
        }), hide_index=True, width="stretch", height=min(400, 36 * (len(efforts) + 1) + 4))

    if has_alt and pd.notna(r.np):
        g = profil.add_grade(d)
        climbs = [c for c in profil.find_climbs(g) if c["end_s"] - c["start_s"] >= 120]
        if climbs:
            st.subheader(f"Podjazdy ({len(climbs)})")
            rows_c = []
            for cl in climbs:
                part = d.iloc[cl["start_s"]:cl["end_s"]]
                dur = cl["end_s"] - cl["start_s"]
                pw = part["power"].fillna(0).mean()
                rows_c.append({"od km": round(cl["d0"] / 1000, 1), "długość [km]": round(cl["length_m"] / 1000, 1),
                               "przewyższenie [m]": round(cl["gain_m"]), "nachylenie [%]": round(cl["gain_m"] / cl["length_m"] * 100, 1),
                               "czas": format_time(dur), "moc [W]": round(pw), "W/kg": round(pw / mass, 2),
                               "VAM [m/h]": round(cl["gain_m"] / dur * 3600),
                               "tętno śr.": round(part["heart_rate"].mean()) if part["heart_rate"].notna().any() else None})
            st.dataframe(pd.DataFrame(rows_c), hide_index=True, width="stretch")
            st.caption("VAM: metry przewyższenia na godzinę. Podjazdy dłuższe niż 2 min, nachylenie od 3%.")

    if r.mmp:
        st.subheader("Krzywa mocy tej jazdy na tle najlepszej z 90 dni")
        best90 = analiza.best_curve(with_power, r.start - pd.Timedelta(days=90))
        ks = [k for k in analiza.MMP_DURATIONS if k in r.mmp]
        mf = go.Figure()
        mf.add_trace(go.Scatter(x=[dur_label(k) for k in ks], y=[best90.get(k) for k in ks], name="najlepsza z 90 dni",
                                line=dict(color="#9AA5B1", dash="dash")))
        mf.add_trace(go.Scatter(x=[dur_label(k) for k in ks], y=[r.mmp[k] for k in ks], name="ta jazda",
                                line=dict(color="#D4602A", width=2.5)))
        mf.update_yaxes(title_text="W", rangemode="tozero")
        st.plotly_chart(style(mf, 320), width="stretch", config={"displaylogo": False})

# ================================================================ 2. tendencje
with tab2:
    lo_d, hi_d = S["start"].min().date(), S["start"].max().date()
    default_lo = max(lo_d, (pd.Timestamp(hi_d) - pd.DateOffset(months=12)).date())
    rng = st.slider("Okres", min_value=lo_d, max_value=hi_d, value=(default_lo, hi_d), format="DD.MM.YYYY")
    P = S[(S["start"].dt.date >= rng[0]) & (S["start"].dt.date <= rng[1])]
    load = analiza.daily_load(S[S["tss"].notna()])
    load = load[(load["data"].dt.date >= rng[0]) & (load["data"].dt.date <= rng[1])]

    m = st.columns(4)
    m[0].metric("Treningi", len(P))
    m[1].metric("Godziny", f"{P['czas_s'].sum() / 3600:.0f} h")
    m[2].metric("Dystans", f"{P['dystans_km'].sum():,.0f} km".replace(",", " "))
    if len(load):
        last = load.iloc[-1]
        m[3].metric("Forma (CTL) dziś", f"{last.ctl:.0f}", f"świeżość (TSB) {last.tsb:+.0f}", delta_color="off")

    st.subheader("Forma, zmęczenie i świeżość")
    if len(load):
        pf = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.06)
        pf.add_trace(go.Scatter(x=load["data"], y=load["atl"], name="zmęczenie (ATL, 7 dni)",
                                line=dict(color="#E8622C", width=1.2)), row=1, col=1)
        pf.add_trace(go.Scatter(x=load["data"], y=load["ctl"], name="forma (CTL, 42 dni)",
                                line=dict(color="#3A86FF", width=3)), row=1, col=1)
        pf.add_trace(go.Bar(x=load["data"], y=load["tsb"], name="świeżość (TSB)",
                            marker_color=np.where(load["tsb"] >= 0, "#2BA84A", "#C0392B")), row=2, col=1)
        pf.update_yaxes(title_text="TSS / dzień", row=1, col=1, rangemode="tozero")
        pf.update_yaxes(title_text="TSB", row=2, col=1)
        st.plotly_chart(style(pf, 440), width="stretch", config={"displaylogo": False})
        st.caption("CTL rośnie, gdy trenujesz regularnie więcej niż dotąd. Ujemne TSB to zmęczenie po ciężkich dniach, "
                   "dodatnie – wypoczęcie (np. przed startem). Liczone tylko z jazd z pomiarem mocy.")

    st.subheader("Tygodnie: czas w strefach mocy")
    W = analiza.weekly(P[P["np"].notna()])
    if len(W):
        wf = make_subplots(specs=[[{"secondary_y": True}]])
        for (name, _, _), color in zip(analiza.POWER_ZONES, ZONE_COLORS):
            wf.add_trace(go.Bar(x=W["tydzien"], y=W[name], name=name.split(" ")[0], marker_color=color))
        wf.add_trace(go.Scatter(x=W["tydzien"], y=W["tss"], name="TSS tygodnia", mode="lines+markers",
                                line=dict(color="#18212B", width=1.5)), secondary_y=True)
        wf.update_layout(barmode="stack")
        wf.update_yaxes(title_text="godziny", secondary_y=False)
        wf.update_yaxes(title_text="TSS", secondary_y=True, showgrid=False)
        st.plotly_chart(style(wf, 380), width="stretch", config={"displaylogo": False})
        tot = W[[z[0] for z in analiza.POWER_ZONES]].sum()
        share = tot / tot.sum() * 100
        low, mid, high = share.iloc[:2].sum(), share.iloc[2:4].sum(), share.iloc[4:].sum()
        st.caption(f"Rozkład w wybranym okresie: Z1–Z2 {low:.0f}%, Z3–Z4 {mid:.0f}%, Z5–Z7 {high:.0f}%. "
                   "Dla porównania: trening „polaryzowany” to zwykle ok. 75–80% w niskich strefach i ok. 15–20% w wysokich.")

    e1, e2 = st.columns(2)
    with e1:
        st.subheader("FTP szacowane w miesiącach")
        E = analiza.eftp_by_month(P[P["np"].notna()])
        if len(E):
            ef_ = go.Figure()
            for indoor, color, lab in [(False, "#3A86FF", "na zewnątrz"), (True, "#9AA5B1", "trenażer")]:
                part = E[E["trenazer"] == indoor]
                ef_.add_trace(go.Scatter(x=part["miesiac"], y=part["eftp"], mode="markers", name=lab,
                                         marker=dict(size=10, color=color), text=part["nazwa"],
                                         hovertemplate="%{x|%m.%Y}: %{y:.0f} W<br>%{text}<extra></extra>"))
            ef_.add_hline(y=ftp, line=dict(color="#999", dash="dot"), annotation_text=f"wpisane FTP {ftp} W")
            ef_.update_yaxes(title_text="W")
            st.plotly_chart(style(ef_, 320), width="stretch", config={"displaylogo": False})
            st.caption("0,95 × najlepsze 20 min w miesiącu. Niska wartość często znaczy tylko, że w tym miesiącu "
                       "nie było maksymalnego wysiłku 20-minutowego.")
    with e2:
        st.subheader("Wydajność tlenowa (moc / tętno)")
        F = P[P["ef"].notna() & ~P["trenazer"] & (P["czas_s"] >= 45 * 60) & (P["if_"] < 0.85)].sort_values("start")
        if len(F) >= 3:
            ff = go.Figure()
            ff.add_trace(go.Scatter(x=F["start"], y=F["ef"], mode="markers", name="jazda", marker=dict(color="#9AA5B1"),
                                    text=F["nazwa"], hovertemplate="%{x|%d.%m.%Y}: %{y:.2f}<br>%{text}<extra></extra>"))
            trend = F.set_index("start")["ef"].rolling("60D", min_periods=3).median()
            ff.add_trace(go.Scatter(x=trend.index, y=trend.values, name="mediana 60 dni", line=dict(color="#2BA84A", width=2.5)))
            ff.update_yaxes(title_text="W na uderzenie serca (NP / tętno)")
            st.plotly_chart(style(ff, 320), width="stretch", config={"displaylogo": False})
            st.caption("Jazdy na zewnątrz od 45 min, bez wyścigów (IF < 0,85). Rosnąca linia: ta sama moc przy niższym tętnie, "
                       "czyli lepsza forma tlenowa. Wpływa na nią też upał i zmęczenie.")
        else:
            st.caption("Za mało jazd na zewnątrz z mocą i tętnem w wybranym okresie.")

    st.subheader("Miesiące")
    Mo = P.assign(miesiac=P["start"].dt.to_period("M").dt.start_time).groupby("miesiac").agg(
        treningi=("plik", "size"), godziny=("czas_s", lambda x: x.sum() / 3600), km=("dystans_km", "sum"),
        przewyzszenie=("przewyzszenie_m", "sum"), tss=("tss", "sum"), trenazer=("trenazer", "sum")).reset_index()
    show_m = pd.DataFrame({"miesiąc": Mo["miesiac"].dt.strftime("%m.%Y"), "treningi": Mo["treningi"],
                           "w tym trenażer": Mo["trenazer"].astype(int), "godziny": Mo["godziny"].round(1),
                           "km": Mo["km"].round(0), "przewyższenie [m]": Mo["przewyzszenie"].round(0), "TSS": Mo["tss"].round(0)})
    st.dataframe(show_m.iloc[::-1], hide_index=True, width="stretch")
    st.download_button("Pobierz listę treningów (CSV)", csv_bytes(S.drop(columns=["strefy_mocy", "strefy_tetna", "mmp"])),
                       "treningi.csv", "text/csv")

# ================================================================ 3. profil kolarza
with tab3:
    since = st.radio("Z jakiego okresu", ["ostatnie 90 dni", "ostatnie 12 miesięcy", "całość"], horizontal=True, index=1)
    cut = {"ostatnie 90 dni": 90, "ostatnie 12 miesięcy": 365, "całość": None}[since]
    Q = with_power if cut is None else with_power[with_power["start"] >= S["start"].max() - pd.Timedelta(days=cut)]
    if Q.empty:
        st.info("Brak jazd z pomiarem mocy w tym okresie.")
        st.stop()
    best = analiza.best_curve(Q)
    out = analiza.best_curve(Q[~Q["trenazer"]])
    ind = analiza.best_curve(Q[Q["trenazer"]])

    st.subheader("Krzywa mocy")
    a1, a2 = st.columns([3, 2])
    with a1:
        cf = go.Figure()
        ks = list(best)
        for curve, name, color, dash in [(out, "na zewnątrz", "#3A86FF", None), (ind, "trenażer", "#9AA5B1", "dash")]:
            if curve:
                cf.add_trace(go.Scatter(x=[dur_label(k) for k in ks], y=[curve.get(k) for k in ks], name=name,
                                        line=dict(color=color, width=2.5, dash=dash)))
        cf.update_yaxes(title_text="W", rangemode="tozero")
        st.plotly_chart(style(cf, 340), width="stretch", config={"displaylogo": False})
    with a2:
        tb = pd.DataFrame({"czas": [dur_label(k) for k in ks], "najlepsza [W]": [round(best[k]) for k in ks],
                           "W/kg": [round(best[k] / mass, 2) for k in ks],
                           "na zewnątrz [W]": [round(out[k]) if k in out else None for k in ks],
                           "trenażer [W]": [round(ind[k]) if k in ind else None for k in ks]})
        st.dataframe(tb, hide_index=True, width="stretch", height=36 * (len(tb) + 1) + 4)
    if out and ind and 1200 in out and 1200 in ind:
        diff = (ind[1200] / out[1200] - 1) * 100
        st.caption(f"Najlepsze 20 min: trenażer {ind[1200]:.0f} W, na zewnątrz {out[1200]:.0f} W ({diff:+.0f}%). "
                   "Duża różnica zwykle oznacza, że maksymalne wysiłki robione są głównie na trenażerze.")

    st.subheader("Mocne strony względem FTP")
    stg = analiza.strengths(best, ftp)
    if len(stg):
        sf = go.Figure(go.Bar(x=stg["zdolność"], y=stg["proc_FTP"], marker_color=["#C0392B", "#E8622C", "#F2B134", "#3A86FF"][:len(stg)],
                              text=[f"{p:.0f}% FTP<br>{w:.0f} W · {w / mass:.1f} W/kg" for p, w in zip(stg["proc_FTP"], stg["moc_W"])],
                              textposition="outside"))
        sf.update_yaxes(title_text="% FTP", rangemode="tozero")
        st.plotly_chart(style(sf, 340), width="stretch", config={"displaylogo": False})
        st.caption("Najlepsza moc w kluczowych czasach jako procent FTP. Porównuj słupki między sobą i w czasie "
                   "(np. czy po bloku interwałów rośnie 5 min), a nie z innymi kolarzami. Najlepsze 20 min wynosi zwykle "
                   "ok. 105% FTP; wyraźnie więcej (powyżej ok. 110%) sugeruje, że wpisane FTP jest zaniżone.")

    st.subheader("Profil terenowy (jazdy na zewnątrz)")
    O = Q[~Q["trenazer"]]
    if len(O) < 3:
        st.caption("Za mało jazd na zewnątrz z pomiarem mocy.")
    else:
        bar2 = st.progress(0.0, text="Liczę nachylenie i podjazdy…")
        rides = []
        for j, f in enumerate(O["plik"]):
            p = DATA_DIR / f
            rr = terrain_ride(str(p), p.stat().st_mtime)
            if rr:
                rides.append(rr)
            bar2.progress((j + 1) / len(O), text=f"Liczę nachylenie i podjazdy… {j + 1}/{len(O)}")
        bar2.empty()
        n_climbs = sum(len(x["podjazdy"]) for x in rides)
        if not rides or n_climbs < 5:
            st.caption(f"W tych jazdach jest za mało podjazdów ({n_climbs}), żeby porównać teren.")
        else:
            prof = profil.build_profile(rides)
            hc = sum(1 for x in rides if x["podjazdy"])
            st.caption(f"{len(rides)} jazd, {n_climbs} podjazdów w {hc} jazdach, "
                       f"{prof['czas_w_terenie_h'].get('podjazd', 0):.0f} h pod górę.")
            t1, t2 = st.columns(2)
            with t1:
                ks2 = [k for k in profil.DURATIONS_S if k in prof["mmp_podjazd"] and k in prof["mmp_plasko"]]
                tf = go.Figure()
                tf.add_trace(go.Scatter(x=[dur_label(k) for k in ks2], y=[prof["mmp_podjazd"][k]["max"] for k in ks2],
                                        name="podjazd (≥ 3%)", line=dict(color="#D4602A", width=2.5)))
                tf.add_trace(go.Scatter(x=[dur_label(k) for k in ks2], y=[prof["mmp_plasko"][k]["max"] for k in ks2],
                                        name="płasko (< 1,5%)", line=dict(color="#2D6DB3", width=2.5)))
                tf.update_layout(title="Najlepsza moc pod górę i na płaskim")
                tf.update_yaxes(title_text="W", rangemode="tozero")
                st.plotly_chart(style(tf, 340), width="stretch", config={"displaylogo": False})
            with t2:
                g = prof["moc_vs_nachylenie"]
                gf = make_subplots(specs=[[{"secondary_y": True}]])
                gf.add_trace(go.Bar(x=g["przedzial"].astype(str), y=g["moc_mediana"], name="moc (mediana)",
                                    marker_color="#D4602A"))
                gf.add_trace(go.Scatter(x=g["przedzial"].astype(str), y=g["kadencja_mediana"], name="kadencja",
                                        line=dict(color="#18212B")), secondary_y=True)
                gf.update_layout(title="Moc i kadencja a nachylenie [%]")
                gf.update_yaxes(title_text="W", secondary_y=False)
                gf.update_yaxes(title_text="obr/min", secondary_y=True, showgrid=False)
                st.plotly_chart(style(gf, 340), width="stretch", config={"displaylogo": False})

            comp = []
            for k in [60, 300, 600, 1200]:
                if k in prof["mmp_podjazd"] and k in prof["mmp_plasko"]:
                    a, b = prof["mmp_podjazd"][k]["max"], prof["mmp_plasko"][k]["max"]
                    comp.append((dur_label(k), a, b, (a / b - 1) * 100))
            hrt = prof["moc_przy_tetnie"].pivot(index="przedzial_tetna", columns="teren", values="moc_mediana_W")
            hrt = hrt.dropna()
            lines = []
            if comp:
                rng_c = [c[3] for c in comp]
                lines.append(f"Najlepsza moc pod górę względem płaskiego: od {min(rng_c):+.0f}% do {max(rng_c):+.0f}% "
                             f"(okna {', '.join(c[0] for c in comp)}).")
            if len(hrt) and {"podjazd", "płasko"} <= set(hrt.columns):
                dd = (hrt["podjazd"] - hrt["płasko"])
                lines.append(f"Przy tym samym tętnie moc pod górę różni się od płaskiego o {dd.min():+.0f} do {dd.max():+.0f} W.")
                if comp and min(rng_c) > 3 and dd.abs().max() < 15:
                    lines.append("Czyli pod górę jedzie mocniej, ale na wyższym tętnie – nie jest tam wydajniejszy, tylko mocniej przyciska.")
            for line in lines:
                st.markdown(f"- {line}")
            with st.expander("Moc przy tym samym tętnie (okna 60 s)"):
                st.dataframe(hrt.round(0).reset_index().rename(columns={"przedzial_tetna": "tętno"}), hide_index=True)
