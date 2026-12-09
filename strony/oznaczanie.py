"""Narzędzie do ręcznego oznaczania odcinków treningu kolarskiego.

Uruchomienie:
    streamlit run app.py
    streamlit run app.py -- --dane ścieżka/do/plików --oznaczenia ścieżka/do/oznaczeń
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from data_io import Activity, csv_bytes, format_time, is_activity_file, load_activity, parse_time, save_csv, smooth
from labels import (
    DEFAULT_CLASSES,
    LabelFile,
    OverlapError,
    Segment,
    export_per_second,
    export_segments,
    label_path,
    segment_stats,
)

X0 = pd.Timestamp("2000-01-01")  # oś X jako czas, żeby plotly sam dobierał podziałkę przy powiększaniu
SNAP_S = 5  # zaznaczenie z wykresu „przykleja się” do granic odległych o najwyżej tyle sekund
PALETTE = ["#F2B134", "#E8622C", "#3A86FF", "#2BA84A", "#9B5DE5", "#00B8A9", "#8D6E63", "#EF476F"]


# ---------------------------------------------------------------- konfiguracja

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dane", default=str(ROOT / "dane"))
    p.add_argument("--oznaczenia", default=str(ROOT / "oznaczenia"))
    p.add_argument("--klasy", default=str(ROOT / "klasy.json"))
    args, _ = p.parse_known_args(sys.argv[1:])
    return args


ARGS = parse_args()
DATA_DIR = Path(ARGS.dane)
LABELS_DIR = Path(ARGS.oznaczenia)
DATA_DIR.mkdir(parents=True, exist_ok=True)
LABELS_DIR.mkdir(parents=True, exist_ok=True)


def load_config() -> dict:
    path = Path(ARGS.klasy)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


CONFIG = load_config()
CLASSES = CONFIG.get("klasy") or list(DEFAULT_CLASSES)
DEFAULT_FTP = CONFIG.get("ftp_domyslne")
KNOWN_COLORS = {"rozgrzewka": "#F2B134", "jazda spokojna": "#3A86FF", "tempo": "#9B5DE5",
                "wysiłek intensywny": "#E8622C", "regeneracja": "#2BA84A"}
COLORS = {c: KNOWN_COLORS.get(c, PALETTE[i % len(PALETTE)]) for i, c in enumerate(CLASSES)}


@st.cache_data(show_spinner="Wczytuję trening…")
def cached_activity(path: str, mtime: float) -> Activity:  # mtime: odświeżenie po podmianie pliku
    return load_activity(path)


def activity_files() -> list[Path]:
    return sorted(p for p in DATA_DIR.iterdir() if p.is_file() and is_activity_file(p.name))


def file_status(p: Path) -> str:
    lp = label_path(LABELS_DIR, p.name)
    if not lp.exists():
        return "nowy"
    return LabelFile.load(lp).status


STATUS_ICON = {"nowy": "○", "w toku": "◐", "gotowe": "●"}


# ---------------------------------------------------------------- stan sesji

ss = st.session_state
ss.setdefault("chart_ver", 0)  # zmiana klucza wykresu czyści zaznaczenie
ss.setdefault("history", {})  # plik -> lista poprzednich wersji odcinków (cofanie)
ss.setdefault("flash", None)
ss.setdefault("annotator", "")
ss.setdefault("last_ftp", DEFAULT_FTP)


def flash(kind: str, msg: str) -> None:
    ss.flash = (kind, msg)


def lf_path() -> Path:
    return label_path(LABELS_DIR, ss.act.name)


def save_lf() -> None:
    ss.lf.annotator = ss.annotator or ss.lf.annotator
    ss.lf.save(lf_path())


def push_history() -> None:
    ss.history.setdefault(ss.act.name, []).append(copy.deepcopy(ss.lf.segments))
    ss.history[ss.act.name] = ss.history[ss.act.name][-50:]


def current_range() -> tuple[int, int] | None:
    """Zakres z pól Początek/Koniec albo None (komunikat w ss.range_error)."""
    ss.range_error = None
    try:
        a, b = parse_time(ss.get("start_txt", "")), parse_time(ss.get("end_txt", ""))
    except ValueError as e:
        ss.range_error = str(e) if ss.get("start_txt") or ss.get("end_txt") else None
        return None
    if b <= a:
        ss.range_error = "Koniec musi być później niż początek."
        return None
    return max(0, a), min(b, ss.act.duration_s)


# ---------------------------------------------------------------- akcje (callbacki)

def on_add() -> None:
    rng = current_range()
    if rng is None:
        flash("error", ss.range_error or "Zaznacz fragment na wykresie albo wpisz początek i koniec.")
        return
    seg = Segment(start_s=rng[0], end_s=rng[1], label=ss.new_label, uncertain=ss.new_uncertain,
                  note=ss.new_note.strip())
    before = copy.deepcopy(ss.lf.segments)
    try:
        ss.lf.add(seg, overwrite=ss.overwrite)
    except OverlapError as e:
        flash("error", f"{e} Zaznacz „Nadpisz nakładające się odcinki”, jeśli nowy ma je zastąpić.")
        return
    except ValueError as e:
        flash("error", str(e))
        return
    ss.history.setdefault(ss.act.name, []).append(before)
    save_lf()
    flash("success", f"Dodano: {seg.label}, {format_time(seg.start_s)}–{format_time(seg.end_s)} "
                     f"({format_time(seg.duration_s)}).")
    # następny odcinek zwykle zaczyna się tam, gdzie skończył się poprzedni
    ss.start_txt, ss.end_txt, ss.new_note, ss.new_uncertain = format_time(seg.end_s), "", "", False
    ss.applied_sel = None
    ss.lap_pick = []
    ss.chart_ver += 1


def on_delete(ids: list[str]) -> None:
    push_history()
    ss.lf.remove(ids)
    save_lf()
    flash("success", f"Usunięto odcinków: {len(ids)}.")


def on_undo() -> None:
    hist = ss.history.get(ss.act.name, [])
    if hist:
        ss.lf.segments = hist.pop()
        save_lf()
        flash("success", "Cofnięto ostatnią zmianę.")


def on_meta_change() -> None:
    ss.lf.ftp = int(ss.ftp_in) if ss.ftp_in else None
    ss.last_ftp = ss.lf.ftp
    ss.lf.status = "gotowe" if ss.done_in else "w toku"
    ss.lf.notes = ss.notes_in
    save_lf()


def on_start_from_last() -> None:
    segs = ss.lf.sorted_segments()
    ss.start_txt = format_time(segs[-1].end_s if segs else 0)


def on_end_at_finish() -> None:
    ss.end_txt = format_time(ss.act.duration_s)


def on_lap_pick() -> None:
    """Wybrane okrążenia z licznika -> zakres od początku pierwszego do końca ostatniego."""
    picked = [ss.act.laps[i] for i in ss.lap_pick]
    if picked:
        ss.start_txt = format_time(min(a for a, _ in picked))
        ss.end_txt = format_time(max(b for _, b in picked))


# ---------------------------------------------------------------- pasek boczny


with st.sidebar:
    st.header("Oznaczanie treningów")
    st.text_input("Oznaczający (imię lub inicjały)", key="annotator")

    uploaded = st.file_uploader("Dodaj pliki FIT / CSV", type=["fit", "csv", "gz", "zip"], accept_multiple_files=True,
                                help="Także .fit.gz ze Stravy i .zip z Garmin Connect – bez rozpakowywania.")
    for up in uploaded or []:
        target = DATA_DIR / Path(up.name).name
        if not target.exists():
            target.write_bytes(up.getvalue())
            st.toast(f"Dodano {target.name}")

    files = activity_files()
    if not files:
        st.info("Brak plików. Wgraj trening powyżej albo skopiuj pliki do folderu:\n\n"
                f"`{DATA_DIR}`")
        st.stop()

    statuses = {p.name: file_status(p) for p in files}
    done = sum(s == "gotowe" for s in statuses.values())
    st.progress(done / len(files), text=f"Gotowe: {done} z {len(files)}")
    chosen = st.selectbox(
        "Trening",
        [p.name for p in files],
        format_func=lambda n: f"{STATUS_ICON[statuses[n]]}  {n}",
        help="○ nowy · ◐ w toku · ● gotowe",
    )

    st.subheader("Wykres")
    smooth_s = st.select_slider("Wygładzanie mocy", [1, 3, 5, 10, 30], value=3,
                                format_func=lambda v: f"{v} s", help="Tylko na wykresie. "
                                "Statystyki i eksport używają surowych danych 1 Hz.")
    show_hr = st.checkbox("Tętno", value=True)
    show_cad = st.checkbox("Kadencja", value=True)

    st.subheader("Eksport")
    include_wip = st.checkbox("Dołącz treningi „w toku” do zbioru 1 Hz", value=False)
    if st.button("Przygotuj eksport", width="stretch"):
        with st.spinner("Liczę…"):
            seg_df = export_segments(DATA_DIR, LABELS_DIR)
            sec_df = export_per_second(DATA_DIR, LABELS_DIR, only_done=not include_wip)
            out = ROOT / "eksport"
            out.mkdir(exist_ok=True)
            save_csv(seg_df, out / "odcinki.csv")
            save_csv(sec_df, out / "dane_1hz_z_klasami.csv")
            ss.export = (csv_bytes(seg_df), csv_bytes(sec_df),
                         len(seg_df), len(sec_df))
    if ss.get("export"):
        seg_csv, sec_csv, n_seg, n_sec = ss.export
        st.download_button(f"Odcinki ({n_seg})", seg_csv, "odcinki.csv", "text/csv", width="stretch")
        st.download_button(f"Dane 1 Hz z klasami ({n_sec:,} s)".replace(",", " "), sec_csv,
                           "dane_1hz_z_klasami.csv", "text/csv", width="stretch")

# ---------------------------------------------------------------- wczytanie treningu

path = DATA_DIR / chosen
if ss.get("act_name") != chosen:
    try:
        act = cached_activity(str(path), path.stat().st_mtime)
    except Exception as e:  # uszkodzony plik nie może zatrzymać pracy nad pozostałymi
        st.error(f"Nie udało się wczytać {chosen}: {e}")
        st.stop()
    ss.act, ss.act_name = act, chosen
    ss.lf = LabelFile.for_activity(act, label_path(LABELS_DIR, chosen), ftp=ss.last_ftp,
                                   annotator=ss.annotator, classes=CLASSES)
    ss.ftp_in = ss.lf.ftp or 0
    ss.done_in = ss.lf.status == "gotowe"
    ss.notes_in = ss.lf.notes
    ss.start_txt, ss.end_txt, ss.applied_sel, ss.lap_pick = "", "", None, []
    ss.chart_ver += 1

act: Activity = ss.act
lf: LabelFile = ss.lf
data = act.data
chart_key = f"chart_{ss.chart_ver}"

# zaznaczenie z wykresu (z poprzedniego przebiegu) -> pola Początek/Koniec
event = ss.get(chart_key)
if event and event.get("selection", {}).get("box"):
    xs = event["selection"]["box"][-1]["x"]
    secs = sorted((pd.Timestamp(x) - X0).total_seconds() for x in xs)
    # przeciąganie myszą jest nieprecyzyjne: krawędź blisko istniejącej granicy przyklejamy do niej
    anchors = [0, act.duration_s, *act.laps_s, *(v for s in ss.lf.segments for v in (s.start_s, s.end_s))]

    def snap(v: float) -> int:
        near = min(anchors, key=lambda a: abs(a - v))
        return int(near) if abs(near - v) <= SNAP_S else int(round(v))

    sel = (max(0, snap(secs[0])), min(act.duration_s, snap(secs[1])))
    if sel != ss.get("applied_sel") and sel[1] > sel[0]:
        ss.applied_sel = sel
        ss.start_txt, ss.end_txt = format_time(sel[0]), format_time(sel[1])

# ---------------------------------------------------------------- nagłówek

st.title(act.name)
info = [f"Czas: **{format_time(act.duration_s)}**", f"Format: {act.source_format}"]
if act.start_time:
    info.insert(0, f"Start: **{act.start_time:%d.%m.%Y %H:%M}**")
missing = [n for c, n in [("power", "moc"), ("heart_rate", "tętno"), ("cadence", "kadencja")] if not act.has(c)]
if missing:
    info.append("Brak: " + ", ".join(missing))
if act.laps_s:
    info.append(f"Okrążenia z licznika: {len(act.laps) or len(act.laps_s)}")
st.markdown(" · ".join(info))
if not act.has("power"):
    st.warning("Ten plik nie ma danych mocy – oznaczanie będzie opierać się tylko na tętnie i kadencji.")

if ss.flash:
    kind, msg = ss.flash
    (st.success if kind == "success" else st.error)(msg)
    ss.flash = None

c1, c2, c3 = st.columns([1, 1, 3])
c1.number_input("FTP [W]", min_value=0, max_value=700, step=5, key="ftp_in", on_change=on_meta_change,
                help="Potrzebne do % FTP. Zapisywane razem z oznaczeniami tego treningu.")
c2.toggle("Oznaczanie zakończone", key="done_in", on_change=on_meta_change)
c3.text_input("Uwagi do treningu", key="notes_in", on_change=on_meta_change,
              placeholder="np. trening na trenażerze, awaria pomiaru mocy w 40. minucie")

# ---------------------------------------------------------------- wykres

pending = current_range()
x = X0 + pd.to_timedelta(data["t"], unit="s")

fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.04,
                    specs=[[{}], [{"secondary_y": True}]])
fig.add_trace(go.Scatter(x=x, y=smooth(data["power"], smooth_s), name="Moc [W]", mode="lines",
                         line=dict(color="#14213D", width=1.4)), row=1, col=1)
if lf.ftp:
    fig.add_hline(y=lf.ftp, line=dict(color="#E8622C", dash="dash", width=1), row=1, col=1,
                  annotation_text=f"FTP {lf.ftp} W", annotation_position="top left")
hr_on = show_hr and act.has("heart_rate")
if hr_on:
    fig.add_trace(go.Scatter(x=x, y=data["heart_rate"], name="Tętno", mode="lines",
                             line=dict(color="#C0392B", width=1.2)), row=2, col=1)
if show_cad and act.has("cadence"):
    fig.add_trace(go.Scatter(x=x, y=smooth(data["cadence"], 5), name="Kadencja", mode="lines",
                             line=dict(color="#7F8C8D", width=1)), row=2, col=1, secondary_y=hr_on)
    # bez tętna kadencja idzie na główną oś dolnego wykresu – pusta oś bazowa psuje układ w przeglądarce

for seg in lf.sorted_segments():
    fig.add_vrect(x0=X0 + pd.Timedelta(seconds=seg.start_s), x1=X0 + pd.Timedelta(seconds=seg.end_s),
                  fillcolor=COLORS.get(seg.label, "#999999"), opacity=0.28, line_width=0, layer="below",
                  row="all", col=1)
    if seg.duration_s < 0.04 * act.duration_s:  # na wąskich odcinkach napisy by się nakładały
        continue
    fig.add_annotation(x=X0 + pd.Timedelta(seconds=(seg.start_s + seg.end_s) / 2), y=1.0, yref="y domain",
                       text=seg.label + (" ?" if seg.uncertain else ""), showarrow=False,
                       font=dict(size=10, color="#14213D"), row=1, col=1)
for lap in act.laps_s:
    fig.add_vline(x=X0 + pd.Timedelta(seconds=lap), line=dict(color="#555", dash="dot", width=1), row="all", col=1)
if pending:
    fig.add_vrect(x0=X0 + pd.Timedelta(seconds=pending[0]), x1=X0 + pd.Timedelta(seconds=pending[1]),
                  fillcolor="rgba(0,0,0,0)", line=dict(color="#14213D", width=2, dash="dash"), row="all", col=1)

gaps = data.index[data["gap"]]
if len(gaps):
    fig.add_trace(go.Scatter(x=X0 + pd.to_timedelta(gaps, unit="s"), y=[0] * len(gaps), mode="markers",
                             name="Brak danych", marker=dict(color="#999", size=3, symbol="line-ns-open")),
                  row=1, col=1)

fig.update_layout(height=560, margin=dict(l=10, r=10, t=30, b=10), dragmode="select", selectdirection="h",
                  hovermode="x unified", uirevision=act.name, legend=dict(orientation="h", y=1.08, x=0),
                  plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
fig.update_xaxes(tickformat="%H:%M:%S", hoverformat="%H:%M:%S", showgrid=True, gridcolor="rgba(128,128,128,0.22)")
fig.update_yaxes(title_text="W", row=1, col=1, gridcolor="rgba(128,128,128,0.22)", rangemode="tozero")
fig.update_yaxes(title_text="ud/min" if hr_on else "obr/min", row=2, col=1, gridcolor="rgba(128,128,128,0.22)")
fig.update_yaxes(title_text="obr/min", row=2, col=1, secondary_y=True, showgrid=False, visible=hr_on)

st.plotly_chart(fig, key=chart_key, on_select="rerun", selection_mode="box", width="stretch",
                config={"displaylogo": False, "scrollZoom": True})
st.markdown(" &nbsp; ".join(f'<span style="display:inline-block;width:12px;height:12px;background:{COLORS[c]};'
                            f'opacity:.6;border-radius:2px;vertical-align:middle"></span> {c}' for c in CLASSES),
            unsafe_allow_html=True)
st.caption("Przeciągnij po wykresie, żeby zaznaczyć fragment. Powiększasz kółkiem myszy lub lupą w rogu "
           "wykresu, podwójne kliknięcie przywraca cały trening. Krawędź zaznaczenia bliżej niż 5 s od granicy "
           "odcinka lub okrążenia (kropkowane linie) przykleja się do niej. Dokładne granice możesz poprawić w polach "
           "Początek i Koniec.")

# ---------------------------------------------------------------- nowy odcinek

left, right = st.columns([3, 2], gap="large")
with left:
    st.subheader("Nowy odcinek")
    a, b, c, d = st.columns([1, 1, 1.3, 1])
    a.text_input("Początek", key="start_txt", placeholder="mm:ss")
    b.text_input("Koniec", key="end_txt", placeholder="mm:ss")
    c.button("⇤ od ostatniego", on_click=on_start_from_last, width="stretch",
             help="Ustawia początek na koniec ostatniego oznaczonego odcinka.")
    d.button("do końca ⇥", on_click=on_end_at_finish, help="Ustawia koniec na koniec treningu.", width="stretch")
    if act.laps:
        covered_s = lf.label_array(act.duration_s) != ""

        def lap_label(i: int) -> str:
            a_, b_ = act.laps[i]
            p_ = data["power"].iloc[a_:b_].mean()
            done_ = "✓ " if covered_s[a_:b_].all() else ""
            return (f"{done_}{i + 1}. {format_time(a_)}–{format_time(b_)} · {format_time(b_ - a_)}"
                    + (f" · {p_:.0f} W" if pd.notna(p_) else ""))

        st.multiselect("…albo wybierz okrążenia z licznika", list(range(len(act.laps))), key="lap_pick",
                       format_func=lap_label, on_change=on_lap_pick, placeholder="np. 2, albo 1 i 2 razem",
                       help="Kilka okrążeń daje jeden odcinek od początku pierwszego do końca ostatniego. "
                            "✓ = okrążenie już w całości oznaczone.")
    st.radio("Klasa", CLASSES, key="new_label", horizontal=True)
    e, f = st.columns([3, 1.2])
    e.text_input("Notatka (opcjonalnie)", key="new_note", placeholder="np. pod wiatr, na podjeździe")
    f.checkbox("Niepewne", key="new_uncertain", help="Zaznacz, jeśli nie masz pewności co do granic lub klasy.")
    g, h = st.columns([1, 1.6])
    g.button("Dodaj odcinek", type="primary", on_click=on_add, width="stretch")
    h.checkbox("Nadpisz nakładające się odcinki", key="overwrite", value=False)
    if ss.range_error:
        st.caption(f"⚠ {ss.range_error}")

with right:
    st.subheader("Zaznaczony fragment")
    if pending:
        s = segment_stats(data, *pending, ftp=lf.ftp)
        m1, m2, m3 = st.columns(3)
        m1.metric("Czas", format_time(s["czas_s"]))
        m2.metric("Moc śr.", f"{s['moc_sr_W']} W" if s["moc_sr_W"] is not None else "–",
                  f"{s['proc_FTP']}% FTP" if s["proc_FTP"] else None, delta_color="off")
        m3.metric("NP", f"{s['NP_W']} W" if s["NP_W"] else "–", help="Liczone dla odcinków od 60 s.")
        m4, m5, m6 = st.columns(3)
        m4.metric("Tętno śr.", s["tetno_sr"] or "–")
        m5.metric("Kadencja śr.", s["kadencja_sr"] or "–")
        m6.metric("Braki danych", f"{s['braki_s']} s")
        clash = lf.overlapping(*pending)
        if clash:
            st.caption("⚠ Nachodzi na: " + ", ".join(f"{x.label} {format_time(x.start_s)}–{format_time(x.end_s)}"
                                                     for x in clash))
    else:
        st.caption("Nic nie zaznaczono.")

# ---------------------------------------------------------------- lista odcinków

st.subheader(f"Odcinki ({len(lf.segments)})")
segs = lf.sorted_segments()
if segs:
    rows = []
    for s in segs:
        st_ = segment_stats(data, s.start_s, s.end_s, lf.ftp)
        rows.append({"klasa": s.label, "początek": format_time(s.start_s), "koniec": format_time(s.end_s),
                     "czas": format_time(s.duration_s), "moc śr. [W]": st_["moc_sr_W"], "% FTP": st_["proc_FTP"],
                     "NP [W]": st_["NP_W"], "tętno śr.": st_["tetno_sr"], "kadencja śr.": st_["kadencja_sr"],
                     "niepewne": "tak" if s.uncertain else "", "notatka": s.note})
    table = st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", on_select="rerun",
                         selection_mode="multi-row", key=f"table_{ss.chart_ver}_{len(segs)}")
    picked = [segs[i].id for i in table.selection.rows]
    t1, t2, _ = st.columns([1, 1, 3])
    t1.button(f"Usuń zaznaczone ({len(picked)})", disabled=not picked, on_click=on_delete, args=(picked,),
              width="stretch")
    t2.button("Cofnij ostatnią zmianę", disabled=not ss.history.get(act.name), on_click=on_undo,
              width="stretch")
else:
    st.caption("Brak oznaczonych odcinków.")
    if ss.history.get(act.name):
        st.button("Cofnij ostatnią zmianę", on_click=on_undo)

# ---------------------------------------------------------------- pokrycie

covered = (lf.label_array() != "").sum()
moving = int((~data["gap"]).sum())
st.progress(min(1.0, covered / max(1, act.duration_s)),
            text=f"Oznaczono {format_time(covered)} z {format_time(act.duration_s)} "
                 f"({100 * covered / max(1, act.duration_s):.0f}%)")
holes = [(a, b) for a, b in lf.unlabeled_ranges(min_len_s=30) if data["gap"].iloc[a:b].mean() < 0.9]
if holes and segs:
    st.caption("Nieoznaczone fragmenty dłuższe niż 30 s: " +
               ", ".join(f"{format_time(a)}–{format_time(b)}" for a, b in holes[:12]) +
               (" …" if len(holes) > 12 else ""))

with st.expander("Jak to działa i gdzie są pliki"):
    st.markdown(f"""
- Treningi: `{DATA_DIR}` · oznaczenia (jeden plik JSON na trening): `{LABELS_DIR}` · eksport: `{ROOT / 'eksport'}`
- Każda zmiana zapisuje się od razu – nie trzeba niczego klikać na koniec.
- Klasy możesz zmienić w pliku `klasy.json` (lista pod kluczem `"klasy"`); obecnie: {", ".join(CLASSES)}.
- Odcinek obejmuje sekundy od początku do końca, bez sekundy końcowej, więc odcinki 10:00–14:00 i 14:00–17:00 się nie nakładają.
- Czas liczony jest od pierwszej próbki w pliku, razem z pauzami (pauza widoczna jako szare kreski przy osi).
""")
