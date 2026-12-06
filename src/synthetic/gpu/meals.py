"""Meal composition: fat and protein per meal, a diet type per person, and what they do to the body.

The simulator's gut (Dalla Man) is driven by carbohydrate alone and was fitted on the Mayo meal (10 kcal/kg, 45 %
carbohydrate, 40 % fat, 15 % protein: 0.44 g/kg of fat and 0.37 g/kg of protein). ``docs/synthetic/
MEAL_COMPOSITION_EVIDENCE.md`` collects what fat and protein do; ``docs/synthetic/ADDITIONS.md`` section 7 measures
each piece. Every piece is a setting of ``simulation.yaml`` and off by default:

- ``meal_composition``: each meal gets fat F and protein P (g), and kmax and kmin are multiplied by
  exp(-kF (F - F_ref) - kP (P - P_ref)), floored at ``meal_gut_floor``, until the next meal;
- ``meal_fat_resistance``: insulin sensitivity (Vmx, kp3) times (1 - 0.0035 F) from 2 to 10 hours after the meal;
- ``meal_protein_glucose``: 0.2 g of glucose per g of protein, through a kernel starting 90 minutes after the meal
  with its mode 4.5 hours after it, from 12.5 g of protein with carbohydrate (75 g alone);
- ``diet_types``: a person is on a standard, low-carbohydrate or very-low diet; energy stays, so less carbohydrate
  means more fat and protein, and their meals and doses scale with the carbohydrate;
- ``meal_speed_log_sd``: a per-meal log-normal speed of the gut, breakfast faster by ``breakfast_speed``.
"""
from __future__ import annotations

import numpy as np

DAY = 1440
F_REF, P_REF = 0.44, 0.37            # g/kg, the Mayo meal
F_PER_C, P_PER_C = 31.0 / 79.0, 26.0 / 79.0   # g per g of carbohydrate in the same meal (70 kg)
# Share of energy from carbohydrate, fat and protein, and how much of the standard carbohydrate is eaten.
DIETS = {"standard": (0.45, 0.37, 0.18, 1.0), "low": (0.20, 0.52, 0.28, 0.45), "very_low": (0.08, 0.62, 0.30, 0.18)}


def draw_diet(rng: np.random.Generator, low: float, very_low: float) -> str:
    u = rng.random()
    return "very_low" if u < very_low else "low" if u < very_low + low else "standard"


def _slot(minute: int) -> str:
    h = (minute % DAY) / 60.0
    return "breakfast" if 5 <= h < 11 else "lunch" if 11 <= h < 16 else "dinner" if 16 <= h < 22 else "snack"


RICHNESS = {"breakfast": 0.8, "lunch": 1.0, "dinner": 1.25, "snack": 0.9}   # fat and protein, against the day's mean


def protein_kernel(onset=90, mode=270, length=600):
    """Share of protein-derived glucose appearing each minute after a meal: a gamma (shape 3) from ``onset``, with
    its mode at ``mode`` minutes after the meal; sums to 1 over ``length`` minutes."""
    t = np.arange(length, dtype=float) - onset
    theta = (mode - onset) / 2.0
    k = np.where(t > 0, t ** 2 * np.exp(-np.clip(t, 0, None) / theta), 0.0)
    return k / k.sum()


KERNEL = protein_kernel()


def plan_meals(meals: np.ndarray, bw: float, life, rng: np.random.Generator, diet: str):
    """Per-minute arrays for one person: gut multiplier, insulin-sensitivity multiplier and protein glucose (g/min),
    and a table of the meals (minute, carbohydrate, fat, protein)."""
    T = len(meals)
    gut, si, ra = np.ones(T), np.ones(T), np.zeros(T)
    carb_share, fat_share, prot_share, _ = DIETS[diet]
    starts = np.flatnonzero(meals > 0)
    table = []
    cov = np.array([[1.0, 0.7], [0.7, 1.0]]) * life.meal_fat_protein_log_sd ** 2
    for j, m in enumerate(starts):
        c = float(meals[m])
        energy = c * 4.0 / carb_share
        slot = _slot(int(m))
        z = rng.multivariate_normal([0.0, 0.0], cov)
        fat = energy * fat_share / 9.0 * RICHNESS[slot] * float(np.exp(z[0]))
        prot = energy * prot_share / 4.0 * RICHNESS[slot] * float(np.exp(z[1]))
        speed = float(np.exp(rng.normal(0.0, life.meal_speed_log_sd))) * (life.breakfast_speed if slot == "breakfast" else 1.0)
        table.append((int(m), c, fat, prot))
        end = int(starts[j + 1]) if j + 1 < len(starts) else T
        g = speed
        if life.meal_composition:
            # The reference is the Mayo meal: by body weight (F_ref = 0.44 g/kg), or in proportion to this meal's
            # carbohydrate, so that a meal of the Mayo composition keeps the template gut at any size.
            f_ref, p_ref = (F_REF * bw, P_REF * bw) if life.meal_reference == "body_weight" else (F_PER_C * c, P_PER_C * c)
            g *= max(float(np.exp(-life.meal_kf * (fat - f_ref) - life.meal_kp * (prot - p_ref))), life.meal_gut_floor)
        gut[m:end] = g
        if life.meal_fat_resistance:
            lo, hi = min(m + 120, T), min(m + 600, T)
            si[lo:hi] *= max(1.0 - 0.0035 * fat, 0.5)
        if life.meal_protein_glucose and (prot >= 75.0 or (prot >= 12.5 and c > 0)):
            hi = min(m + len(KERNEL), T)
            ra[m:hi] += 0.2 * prot * KERNEL[: hi - m]
    return gut, si, ra, np.array(table).reshape(-1, 4)
