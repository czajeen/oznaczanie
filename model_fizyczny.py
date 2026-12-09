"""Model fizyczny jazdy: moc → prędkość → czas na odcinku o znanym nachyleniu.

Bilans mocy (Martin i in., 1998, w uproszczeniu, bez zmian energii kinetycznej):
    η · P = m · g · v · (sin θ + Crr · cos θ) + ½ · ρ · CdA · v³
P – moc na korbie [W], m – masa kolarza z rowerem [kg], θ – kąt nachylenia, v – prędkość [m/s],
Crr – współczynnik oporu toczenia, CdA – opór aerodynamiczny [m²], ρ – gęstość powietrza, η – sprawność napędu.
Wiatr pominięty (brak danych), więc model działa najlepiej na podjazdach, gdzie dominuje grawitacja.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

G = 9.81


@dataclass
class Rider:
    mass_kg: float  # kolarz
    bike_kg: float = 9.0
    extra_kg: float = 2.0  # strój, bidony, licznik
    cda: float = 0.32  # m², pozycja na klamkach
    crr: float = 0.004  # opona szosowa na asfalcie
    efficiency: float = 0.976

    @property
    def system_kg(self) -> float:
        return self.mass_kg + self.bike_kg + self.extra_kg


def air_density(altitude_m: np.ndarray | float, temp_c: float = 20.0) -> np.ndarray:
    """Gęstość powietrza: model barometryczny, temperatura stała."""
    p = 101325 * np.exp(-np.asarray(altitude_m, dtype=float) / 8434.5)
    return p / (287.05 * (temp_c + 273.15))


def speed_from_power(power_w, grade_pct, rider: Rider, altitude_m=0.0) -> np.ndarray:
    """Prędkość ustalona [m/s] dla danej mocy i nachylenia (rozwiązanie równania trzeciego stopnia Newtonem)."""
    power = np.broadcast_to(np.asarray(power_w, dtype=float), np.shape(grade_pct)).copy()
    theta = np.arctan(np.asarray(grade_pct, dtype=float) / 100)
    rho = air_density(altitude_m)
    a = 0.5 * rho * rider.cda
    b = rider.system_kg * G * (np.sin(theta) + rider.crr * np.cos(theta))
    target = rider.efficiency * power
    # Na zjeździe (b < 0) równanie ma kilka pierwiastków; fizyczny jest największy. Funkcja jest wypukła
    # dla v > 0, więc Newton startujący z prawej strony schodzi monotonicznie właśnie do niego.
    v = np.full_like(theta, 40.0)
    for _ in range(60):
        f = a * v**3 + b * v - target
        df = 3 * a * v**2 + b
        v = np.clip(v - f / np.maximum(df, 1e-6), 0.3, 40)
    return v


def power_from_speed(v_ms, grade_pct, rider: Rider, altitude_m=0.0) -> np.ndarray:
    theta = np.arctan(np.asarray(grade_pct, dtype=float) / 100)
    rho = air_density(altitude_m)
    v = np.asarray(v_ms, dtype=float)
    p = rider.system_kg * G * v * (np.sin(theta) + rider.crr * np.cos(theta)) + 0.5 * rho * rider.cda * v**3
    return np.maximum(p, 0) / rider.efficiency


def segment_time(length_m: np.ndarray, grade_pct: np.ndarray, power_w, rider: Rider, altitude_m=0.0) -> float:
    """Czas przejazdu odcinka podzielonego na kawałki (np. co 100 m) przy zadanej mocy."""
    v = speed_from_power(power_w, grade_pct, rider, altitude_m)
    return float(np.sum(np.asarray(length_m) / v))
