import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "przyklad"))

import make_sample  # noqa: E402
from data_io import format_time, load_activity, parse_time, to_1hz  # noqa: E402
from labels import (LabelFile, OverlapError, Segment, export_per_second, export_segments,  # noqa: E402
                    label_path, normalized_power, segment_stats)


@pytest.fixture(scope="module")
def sample_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("dane")
    make_sample.main(str(d))
    return d


def test_fit_and_csv_give_same_data(sample_dir):
    fit = load_activity(sample_dir / "przyklad_interwaly.fit")
    csv = load_activity(sample_dir / "przyklad_interwaly.csv")
    assert fit.duration_s == csv.duration_s == 4080
    assert fit.laps_s == [600.0, 1440.0, 2280.0]
    pd.testing.assert_series_equal(fit.data["power"], csv.data["power"])
    assert fit.data["gap"].sum() == 25  # pauza na światłach


def test_short_gaps_interpolated_long_gaps_kept():
    df = pd.DataFrame({"t": [0, 1, 2, 5, 6, 20, 21], "power": [100, 100, 100, 160, 160, 200, 200]})
    out = to_1hz(df)
    assert out.loc[3, "power"] == pytest.approx(120)  # 2 s dziury -> interpolacja
    assert out.loc[10, "power"] != out.loc[10, "power"]  # NaN w długiej dziurze
    assert out["gap"].sum() == 2 + 13


def test_time_format_roundtrip():
    for s in [0, 59, 61, 3599, 3600, 5025]:
        assert parse_time(format_time(s)) == s
    with pytest.raises(ValueError):
        parse_time("12:x")


def test_overlap_rejected_then_overwrite_splits():
    lf = LabelFile(activity_file="a.fit", duration_s=1000)
    lf.add(Segment(0, 600, "jazda spokojna"))
    lf.add(Segment(600, 900, "wysiłek intensywny"))  # styk końca i początku jest dozwolony
    with pytest.raises(OverlapError):
        lf.add(Segment(200, 300, "regeneracja"))
    lf.add(Segment(200, 300, "regeneracja"), overwrite=True)
    got = [(s.start_s, s.end_s, s.label) for s in lf.sorted_segments()]
    assert got == [(0, 200, "jazda spokojna"), (200, 300, "regeneracja"), (300, 600, "jazda spokojna"),
                   (600, 900, "wysiłek intensywny")]
    assert lf.unlabeled_ranges() == [(900, 1000)]


def test_save_load_and_exports(sample_dir, tmp_path):
    act = load_activity(sample_dir / "przyklad_interwaly.fit")
    _, truth, _ = make_sample.build()
    lf = LabelFile.for_activity(act, label_path(tmp_path, act.name), ftp=280)
    for start, end, label in truth:
        lf.add(Segment(start, end, label))
    lf.status = "gotowe"
    lf.save(label_path(tmp_path, act.name))

    again = LabelFile.load(label_path(tmp_path, act.name))
    assert len(again.segments) == len(truth) and again.ftp == 280

    seg = export_segments(sample_dir, tmp_path)
    intervals = seg[seg["interwal"]]
    assert len(intervals) == 5
    assert intervals["moc_sr_W"].between(285, 315).all()
    assert intervals["proc_FTP"].between(100, 115).all()

    sec = export_per_second(sample_dir, tmp_path)
    assert len(sec) == act.duration_s and (sec["klasa"] != "").all()


def test_normalized_power_of_constant_is_constant():
    assert normalized_power(pd.Series(np.full(300, 250.0))) == pytest.approx(250)
    stats = segment_stats(pd.DataFrame({"power": [200.0] * 30, "cadence": 90.0, "heart_rate": 150.0,
                                        "speed": 30.0, "gap": False}), 0, 30, ftp=250)
    assert stats["proc_FTP"] == 80 and stats["NP_W"] is None


def test_gz_export_and_missing_heart_rate(sample_dir, tmp_path):
    import gzip
    raw = (sample_dir / "przyklad_interwaly.fit").read_bytes()
    gz = tmp_path / "123456.fit.gz"
    gz.write_bytes(gzip.compress(raw))
    act = load_activity(gz)
    assert act.duration_s == 4080 and "gz" in act.source_format
    assert act.laps[0] == (0, 600) and act.laps[-1][1] == 4080
    assert label_path(tmp_path, gz.name).name == "123456.json"

    df = pd.DataFrame({"t": range(10), "power": 150.0, "heart_rate": 0})
    assert to_1hz(df)["heart_rate"].isna().all()


def test_route_plan_hits_target_and_saves_np():
    import trasa
    from model_fizyczny import Rider, speed_from_power, power_from_speed
    # trasa syntetyczna: 10 km płasko, 5 km pod górę 6%, 5 km w dół
    lat = np.linspace(50.0, 50.18, 400)
    dist = np.linspace(0, 20000, 400)
    ele = np.where(dist < 10000, 200, np.where(dist < 15000, 200 + (dist - 10000) * 0.06, 500 - (dist - 15000) * 0.06))
    pts = pd.DataFrame({"lat": lat, "lon": 17.0, "ele": ele})
    route = trasa.build_route(pts, "test")
    rider = Rider(70)
    target = 50 * 60
    pc = trasa.constant_power_plan(route.segments, rider, target)
    pv = trasa.variable_power_plan(route.segments, rider, target, 0, 400)
    tc, tv = trasa.times_for_power(pc, route.segments, rider), trasa.times_for_power(pv, route.segments, rider)
    assert abs(tc.sum() - target) < 5 and abs(tv.sum() - target) < 30
    assert trasa.normalized_power(pv, tv) < trasa.normalized_power(pc, tc)
    climb = route.segments["grade"] > 4
    assert pv[climb].mean() > pv[~climb].mean()  # mocniej pod górę
    # zjazd: prędkość z mocy 0 W jest duża (fizyczny pierwiastek), a moc odwrotna się zgadza
    v = speed_from_power(150, np.array([-6.0, 0.0, 6.0]), rider)
    assert v[0] > v[1] > v[2] > 1
    assert np.allclose(power_from_speed(v, np.array([-6.0, 0.0, 6.0]), rider), 150, atol=0.5)


def test_csv_for_polish_excel(tmp_path):
    from data_io import read_csv_pl, save_csv
    df = pd.DataFrame({"teren": ["płasko", "podjazd"], "moc": [176.5, 201.25]})
    save_csv(df, tmp_path / "x.csv")
    raw = (tmp_path / "x.csv").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf") and b";" in raw and b"176,50" in raw
    pd.testing.assert_frame_equal(read_csv_pl(tmp_path / "x.csv"), df)


def test_workout_fit_roundtrip():
    import licznik
    sec = pd.DataFrame({"od_km": [0.0, 24.2, 25.7], "do_km": [24.2, 25.7, 44.9], "nachylenie_sr": [0.3, 3.2, -0.6],
                        "moc_W": [177.3, 207.0, 160.0], "predkosc_kmh": [29.0, 17.7, 33.0], "czas_s": [3000, 300, 2100]})
    back = licznik.read_workout(licznik.workout_fit(sec, "test"))
    assert len(back) == 3
    assert back["dystans_m"].round().tolist() == [24200, 1500, 19200]
    assert back.loc[1, "moc_od_W"] < 207 < back.loc[1, "moc_do_W"]
    assert back["cel"].eq("power").all() and back["czas_trwania"].eq("distance").all()


def test_sections_keep_climb_separate():
    import trasa
    n = 300  # 30 km po 100 m: płasko 170 W, w środku 2 km podjazdu 210 W
    p = np.full(n, 170.0); p[140:160] = 210.0; p[::7] += 6  # drobny szum nie może rozbijać fragmentów
    tab = pd.DataFrame({"start_m": np.arange(n) * 100.0, "length_m": 100.0, "grade": 0.0, "moc_licznik_W": p, "czas_s": 12.0})
    sec = trasa.sections(tab)
    assert len(sec) == 3 and abs(sec.loc[1, "od_km"] - 14.0) < 0.15 and sec.loc[1, "moc_W"] > 200


def test_analysis_summary_zones_efforts_and_load():
    import analiza
    from data_io import Activity
    n = 3600
    p = np.full(n, 150.0); p[600:900] = 300.0; p[2000:2008] = 600.0  # 5 min mocno, sprint 8 s
    df = pd.DataFrame({"t": np.arange(n), "power": p, "heart_rate": 140.0, "cadence": 90.0, "speed": 30.0,
                       "distance": np.arange(n) * 30 / 3600, "altitude": 100.0, "lat": np.nan, "lon": np.nan, "gap": False})
    act = Activity(name="x.fit", data=df, start_time=pd.Timestamp("2026-05-01 08:00").to_pydatetime(), sub_sport="virtual_activity")
    s = analiza.summarize(act, ftp=250, hr_max=190)
    assert s.trenazer and s.czas_s == n
    assert s.strefy_mocy.sum() == n and s.strefy_mocy[1] > 0  # 150 W = 60% FTP -> Z2
    assert 40 < s.tss < 90 and s.mmp[300] == pytest.approx(300, abs=1)
    e = analiza.detect_efforts(df["power"], 250, df["heart_rate"])
    assert list(e["rodzaj"]) == ["wysiłek", "sprint"] and abs(e.loc[0, "czas_s"] - 300) <= 10
    S = pd.DataFrame([{"start": pd.Timestamp("2026-05-01"), "tss": 100.0}, {"start": pd.Timestamp("2026-05-03"), "tss": 50.0}])
    load = analiza.daily_load(S)
    assert load.iloc[0]["ctl"] == pytest.approx(100 * (1 - np.exp(-1 / 42)))
    assert load["atl"].max() > load["ctl"].max()  # zmęczenie reaguje szybciej niż forma


def test_plan_treningowy():
    import datetime as dt
    import plan_treningowy as pt
    import trasa
    from model_fizyczny import Rider
    route = trasa.load_route((ROOT / "przyklady" / "przelecz_prababka.gpx").read_bytes())
    s = pt.RouteSolver(route, Rider(60, 11, 0, 0.32, 0.004))
    t259, t300 = s.finish_time(259), s.finish_time(300)
    assert t300 < t259                                   # więcej mocy = szybciej
    req = s.required_ftp(t259)
    assert abs(req - 259) < 10                           # odwrotność się zgadza
    pi = pt.PlanInput(start=dt.date(2027, 1, 4), event=dt.date(2027, 4, 3), ftp=259, hours_now=6, hours_max=9,
                      days=4, event_hours=t259 / 3600, climbing=True, climb_pct=90, event_if=0.85)
    W, R = pt.build_plan(pi)
    assert len(W) == 13 and W["godziny"].max() <= 9.6
    assert R.iloc[-1]["trening"].kind == "start" and R.iloc[-1]["data"] == pi.event
    assert R.iloc[0]["trening"].kind == "test"
    L = pt.project_load(R, pi.start, 30, 30)
    assert L.iloc[-1]["tsb"] > -10                       # tapering daje świeżość
    assert len(pt.workout_fit(R.iloc[1]["trening"])) > 100


def test_adapt_plan():
    import datetime as dt
    import plan_treningowy as pt
    pi = pt.PlanInput(start=dt.date(2026, 11, 2), event=dt.date(2027, 3, 13), ftp=250, hours_now=6, hours_max=9,
                      days=5, event_hours=8, climbing=True, climb_pct=75, event_if=0.66)
    W, R = pt.build_plan(pi)
    today = dt.date(2026, 11, 18)
    rides = []
    for r in R.itertuples():
        if r.data > today or r.data == dt.date(2026, 11, 17):      # jeden pominięty trening jakościowy (wt)
            continue
        wo = r.trening
        f = 1.1 if wo.kind == "test" else 0.95 * 1.05 * 1.1 * 1.08   # test → FTP 274 W; potem 108% celu (łatwo)
        mmp = {d: max([p for s, p, _ in wo.steps if s >= d] or [60]) / 100 * 250 * f
               for d in (60, 300, 600, 1200, 1800, 3600)}
        rides.append({"start": pd.Timestamp(r.data) + pd.Timedelta(hours=17), "czas_s": wo.duration_s,
                      "tss": wo.tss, "mmp": mmp, "nazwa": wo.name, "plik": f"{r.data}.fit"})
    W2, R2, A = pt.adapt_plan(pi, pd.DataFrame(rides), today)
    assert A.ftp > 250                                               # test podniósł FTP
    assert A.intensity > 1.0                                         # łatwe treningi → trudniej
    assert (R2["status"] == "pominięty").sum() == 1
    assert (R2["status"] == "przeniesiony").sum() == 1               # pominięty przeniesiony w tym tygodniu
    assert A.adapt_from == today + dt.timedelta(days=1)
    assert any("Test FTP" in t for _, t in A.log)


def test_przykladowe_treningi(tmp_path):
    import analiza
    added = analiza.add_examples(ROOT / "przyklady" / "treningi", tmp_path)
    assert len(added) == 2
    names = analiza.load_names(tmp_path)
    for f in added:
        act = load_activity(tmp_path / f)
        assert not (act.has("lat") and act.data["lat"].notna().any())   # bez GPS
        s = analiza.summarize(act, 230, 190, names[f]["nazwa"], True)
        assert s.np > 100 and s.czas_s > 2400
