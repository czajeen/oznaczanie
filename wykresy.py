"""Wspólne elementy wykresów: kolory mocy i wypełnienie profilu gradientem."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.colors import sample_colorscale

# niebieski (lekko) → żółty → pomarańczowy (mocno); te same kolory w wypełnieniu i na skali
POWER_SCALE = [[0.0, "#3A86FF"], [0.5, "#F2B134"], [1.0, "#D4602A"]]
GRID = "rgba(128,128,128,0.22)"


def power_range(power) -> tuple[float, float]:
    """Zakres skali kolorów: od 5. do 95. percentyla mocy w planie, żeby różnice były widoczne."""
    p = np.asarray(power, dtype=float)
    p = p[np.isfinite(p)]
    if not len(p):
        return 0.0, 1.0
    lo, hi = np.percentile(p, [5, 95])
    if hi - lo < 20:
        mid = (lo + hi) / 2
        lo, hi = mid - 10, mid + 10
    return float(max(0, lo)), float(hi)


def profile_trace(km, ele, power, stops: int = 160) -> go.Scatter:
    """Profil wysokości wypełniony poziomym gradientem: kolor w danym miejscu trasy = moc z planu."""
    km = np.asarray(km, dtype=float)
    power = np.nan_to_num(np.asarray(power, dtype=float), nan=0.0)
    xs = np.linspace(km[0], km[-1], stops)
    p = np.interp(xs, km, power)
    p = np.convolve(np.pad(p, 2, mode="edge"), np.ones(5) / 5, mode="valid")  # bez migotania co 100 m
    lo, hi = power_range(power)
    colors = sample_colorscale(POWER_SCALE, list(np.clip((p - lo) / (hi - lo), 0, 1)))
    # półprzezroczyste, żeby siatka i linia profilu były widoczne w jasnym i ciemnym motywie
    colors = [c.replace("rgb(", "rgba(").replace(")", ",0.75)") for c in colors]
    pos = np.linspace(0, 1, stops)
    return go.Scatter(
        x=km, y=ele, mode="lines", name="Wysokość (kolor = moc z planu)",
        line=dict(color="rgba(120,120,120,0.9)", width=1.2),
        fill="tozeroy",
        fillgradient=dict(type="horizontal", colorscale=[[float(a), c] for a, c in zip(pos, colors)],
                          start=float(km[0]), stop=float(km[-1])),
        hovertemplate="km %{x:.1f}<br>%{y:.0f} m n.p.m.<extra></extra>",
    )


def elevation_range(ele) -> list[float]:
    """Oś wysokości od tuż pod minimum, żeby profil nie był spłaszczony (oś od 0 m zabiera pół wykresu)."""
    lo, hi = float(np.nanmin(ele)), float(np.nanmax(ele))
    pad = max(10.0, 0.08 * (hi - lo))
    return [lo - pad, hi + pad]


def colorbar_trace(power) -> go.Scatter:
    """Niewidoczny ślad, który rysuje tylko skalę kolorów mocy obok wykresu."""
    return go.Scatter(x=[None], y=[None], mode="markers", showlegend=False, hoverinfo="skip",
                      marker=dict(color=list(power_range(power)), colorscale=POWER_SCALE,
                                  cmin=power_range(power)[0], cmax=power_range(power)[1], size=0,
                                  colorbar=dict(title="W", len=0.45, y=0.8, thickness=14)))
