"""The UVA/Padova patient of simglucose in PyTorch, batched, for counterfactual scenarios drawn during training.

A line-by-line port of ``simglucose.patient.t1dpatient.T1DPatient``: the 13-state model (``model``), the meal
bookkeeping of ``step`` and ``_announce_meal`` (carbs eaten at up to 5 g a minute from what was announced; the
stomach contents captured when eating starts), and the subcutaneous glucose observation. Every lane of a batch
is one person in one scenario, with its own parameters, state and bookkeeping, and the batch is stepped one
minute at a time with piecewise-constant inputs, as the generator steps the CPU simulator.

The CPU simulator integrates each minute with SciPy's adaptive ``dopri5`` (rtol 1e-6, atol 1e-12). This port
integrates each minute with ``substeps`` classical Runge-Kutta steps in float64, a fixed scheme that runs the
same on every lane; ``uvap_check.py`` measures how far it lands from the CPU traces (``uvap_reference.py``) in
the edge cases a review of 2026-12-01 listed, and the step count is chosen from that measurement, not
assumed.

Two additions beyond the original model, both off unless asked for (``docs/synthetic/ADDITIONS.md``):

- ``tau``: a per-lane delay of the subcutaneous insulin input, in minutes, before the first subcutaneous
  compartment (Schiavon 2018, Faggionato 2021). It is a buffer of the last minutes' inputs, not a chain of
  compartments: the inputs are piecewise constant per minute, so a buffer delays them exactly by whole minutes, a
  fractional delay is the linear blend of the two neighbouring minutes (which conserves every unit), and no state
  with a fast rate is added to the Runge-Kutta step. The buffer is part of the state a branch saves (``ubuf``).
- ``rescue_gut``: a second gut, three more states (13 to 15), for rescue carbohydrates taken in a low, with the
  glucose-drink parameters of Dalla Man 2006 and the emptying thresholds fixed in grams from its 75 g fit, so a
  small dose empties at the fast rate. Meals keep the patient's own gut.

It does not reproduce the sensor's noise stream: it returns the noise-free subcutaneous glucose ``Gsub``. A
caller that needs CGM readings adds a noise tape taken from the CPU sensor, shared by the arms of a branch.
"""
from __future__ import annotations

import torch

PARAMS = ("BW", "kmax", "kmin", "kabs", "b", "d", "f", "kp1", "kp2", "kp3", "Fsnc", "ke1", "ke2", "k1", "k2", "Vm0",
          "Vmx", "Km0", "m1", "m2", "m4", "m30", "ka1", "ka2", "kd", "Vi", "Ib", "p2u", "ki", "ksc", "Vg", "u2ss")
VARYING = ("kp1", "Vmx", "Fsnc", "ka1", "ka2")   # set per minute by the generator 
EAT_RATE = 5.0                                   # g per minute (T1DPatient.EAT_RATE)
MASKED = (3, 4, 5, 9, 10, 11, 12)                # states whose derivative is zeroed while they are negative
RESCUE_MASKED = (13, 14, 15)                     # the rescue gut's states, when it is on
# Rescue gut (Dalla Man, Camilleri, Cobelli 2006, 75 g glucose drink); thresholds b*D and c*D in mg from D = 75 g.
RESCUE_GUT = {"kmax": 0.045, "kmin": 0.013, "kabs": 0.205, "f": 0.9, "b": 0.85, "c": 0.25, "D": 75_000.0}


class Patients:
    """A batch of patients. ``params``: (B, len(PARAMS)) float64; ``x``: (B, 13) initial states (default: the
    steady state held in simglucose's parameter table, which the caller passes)."""

    def __init__(self, params: torch.Tensor, x: torch.Tensor, substeps: int = 16, tau: torch.Tensor | None = None,
                 rescue_gut: bool = False):
        self.p = {n: params[:, i].clone() for i, n in enumerate(PARAMS)}
        self.base = {n: self.p[n].clone() for n in VARYING}
        B = x.size(0)
        self.rescue_gut = rescue_gut
        if rescue_gut and x.size(1) == 13:
            x = torch.cat([x, torch.zeros(B, 3, dtype=x.dtype, device=x.device)], 1)
        self.x = x.clone()
        # The insulin delay: input of minute t reaches the first compartment as (1 - w) u[t - i] + w u[t - i - 1],
        # with i + w = tau; ubuf[:, k] holds the input k minutes ago.
        self.tau = None if tau is None else tau.to(x.dtype).clone()
        if self.tau is not None:
            i = torch.floor(self.tau)
            self.tau_i, self.tau_w = i.long(), self.tau - i
            self.ubuf = torch.zeros(B, int(i.max().item()) + 2, dtype=x.dtype, device=x.device)
        z = torch.zeros(B, dtype=x.dtype, device=x.device)
        self.last_qsto = x[:, 0] + x[:, 1]
        self.last_food = z.clone()
        self.last_cho = z.clone()                      # the carbs eaten in the previous minute (after the eat rate)
        self.eating = torch.zeros(B, dtype=torch.bool, device=x.device)
        self.planned = z.clone()
        self.substeps = substeps

    def gsub(self) -> torch.Tensor:
        return self.x[:, 12] / self.p["Vg"]

    def clone(self) -> "Patients":
        """A copy to fork branches from (the deep copy the generator takes at a snapshot)."""
        c = Patients.__new__(Patients)
        c.p = {k: v.clone() for k, v in self.p.items()}
        c.base = {k: v.clone() for k, v in self.base.items()}
        for k in ("x", "last_qsto", "last_food", "last_cho", "eating", "planned"):
            setattr(c, k, getattr(self, k).clone())
        c.substeps = self.substeps
        if hasattr(self, "base_meal"):
            c.base_meal = {k: v.clone() for k, v in self.base_meal.items()}
        c.rescue_gut = self.rescue_gut
        c.tau = None if self.tau is None else self.tau.clone()
        if c.tau is not None:
            c.tau_i, c.tau_w, c.ubuf = self.tau_i.clone(), self.tau_w.clone(), self.ubuf.clone()
        return c

    def set_varying(self, mult: torch.Tensor) -> None:
        """(B, 5) multipliers of the base values of kp1, Vmx, Fsnc, ka1 and ka2 for this minute."""
        for i, n in enumerate(VARYING):
            self.p[n] = self.base[n] * mult[:, i]

    def delayed(self, insulin: torch.Tensor) -> torch.Tensor:
        """The insulin input reaching the first subcutaneous compartment this minute (U/min), after ``tau``."""
        if self.tau is None:
            return insulin
        self.ubuf = torch.cat([insulin[:, None], self.ubuf[:, :-1]], 1)
        now = self.ubuf.gather(1, self.tau_i[:, None])[:, 0]
        before = self.ubuf.gather(1, (self.tau_i + 1)[:, None])[:, 0]
        return (1.0 - self.tau_w) * now + self.tau_w * before

    def set_meal(self, gut: torch.Tensor, si: torch.Tensor, ra: torch.Tensor | None = None) -> None:
        """Meal composition for this minute (docs/synthetic/ADDITIONS.md, section 7), called after ``set_varying``:
        ``gut`` multiplies kmax and kmin (gastric emptying), ``si`` multiplies Vmx and kp3 (insulin sensitivity, the
        late effect of fat), and ``ra`` is extra glucose appearing from protein, g per minute."""
        if not hasattr(self, "base_meal"):
            self.base_meal = {k: self.p[k].clone() for k in ("kmax", "kmin", "kp3")}
        self.p["kmax"] = self.base_meal["kmax"] * gut
        self.p["kmin"] = self.base_meal["kmin"] * gut
        self.p["kp3"] = self.base_meal["kp3"] * si
        self.p["Vmx"] = self.p["Vmx"] * si
        if ra is not None:
            self.p["ra_extra"] = ra * 1000.0 / self.p["BW"]

    def step(self, cho: torch.Tensor, insulin: torch.Tensor, rescue: torch.Tensor | None = None) -> None:
        """One minute. ``cho``: carbs announced this minute (g); ``insulin``: U/min; ``rescue``: rescue carbs taken
        this minute (g), into the rescue gut (only with ``rescue_gut``; otherwise pass them in ``cho``)."""
        insulin = self.delayed(insulin)
        # _announce_meal
        self.planned = self.planned + cho
        to_eat = torch.where(self.planned > 0, torch.clamp(self.planned, max=EAT_RATE), torch.zeros_like(cho))
        self.planned = torch.clamp(self.planned - to_eat, min=0.0)
        # eating starts: the stomach contents before this minute, and the food counter reset
        start = (to_eat > 0) & (self.last_cho <= 0)
        self.last_qsto = torch.where(start, self.x[:, 0] + self.x[:, 1], self.last_qsto)
        self.last_food = torch.where(start, torch.zeros_like(self.last_food), self.last_food)
        self.eating = self.eating | start
        self.last_food = torch.where(self.eating, self.last_food + to_eat, self.last_food)
        end = (to_eat <= 0) & (self.last_cho > 0)
        self.eating = self.eating & ~end
        self.last_cho = to_eat
        d = to_eat * 1000.0                                          # g -> mg, per minute
        u = insulin * 6000.0 / self.p["BW"]                          # U/min -> pmol/kg/min
        dbar = self.last_qsto + self.last_food * 1000.0
        if self.rescue_gut:
            dr = (rescue if rescue is not None else torch.zeros_like(cho)) * 1000.0
            self.x = self._minute(self.x, d, u, dbar, self.p, dr)
        else:
            if rescue is not None:
                raise ValueError("rescue carbs need rescue_gut=True")
            self.x = self._minute(self.x, d, u, dbar, self.p)

    def _minute(self, x, d, u, dbar, p, dr=None):
        h = 1.0 / self.substeps
        for _ in range(self.substeps):
            k1 = rhs(x, d, u, dbar, p, dr)
            k2 = rhs(x + 0.5 * h * k1, d, u, dbar, p, dr)
            k3 = rhs(x + 0.5 * h * k2, d, u, dbar, p, dr)
            k4 = rhs(x + h * k3, d, u, dbar, p, dr)
            x = x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        return x

    def compile(self) -> "Patients":
        """Fuse one minute's integration into a few kernels (torch.compile); the arithmetic is unchanged."""
        self._minute = torch.compile(self._minute, dynamic=False)
        return self

def rhs(x, d, u, dbar, p, dr=None):
    qsto = x[:, 0] + x[:, 1]
    safe = torch.where(dbar > 0, dbar, torch.ones_like(dbar))
    aa = 5.0 / (2.0 * safe * (1.0 - p["b"]))
    cc = 5.0 / (2.0 * safe * p["d"])
    kgut = p["kmin"] + (p["kmax"] - p["kmin"]) / 2.0 * (
        torch.tanh(aa * (qsto - p["b"] * safe)) - torch.tanh(cc * (qsto - p["d"] * safe)) + 2.0)
    kgut = torch.where(dbar > 0, kgut, p["kmax"])
    dx = [None] * 13
    dx[0] = -p["kmax"] * x[:, 0] + d
    dx[1] = p["kmax"] * x[:, 0] - x[:, 1] * kgut
    dx[2] = kgut * x[:, 1] - p["kabs"] * x[:, 2]
    rat = p["f"] * p["kabs"] * x[:, 2] / p["BW"]
    if "ra_extra" in p:
        rat = rat + p["ra_extra"]
    if dr is not None:
        r = RESCUE_GUT
        qr = x[:, 13] + x[:, 14]
        a_r, c_r = 5.0 / (2.0 * r["D"] * (1.0 - r["b"])), 5.0 / (2.0 * r["D"] * r["c"])
        kgut_r = r["kmin"] + (r["kmax"] - r["kmin"]) / 2.0 * (
            torch.tanh(a_r * (qr - r["b"] * r["D"])) - torch.tanh(c_r * (qr - r["c"] * r["D"])) + 2.0)
        rat = rat + r["f"] * r["kabs"] * x[:, 15] / p["BW"]
    egp = p["kp1"] - p["kp2"] * x[:, 3] - p["kp3"] * x[:, 8]
    et = torch.where(x[:, 3] > p["ke2"], p["ke1"] * (x[:, 3] - p["ke2"]), torch.zeros_like(x[:, 3]))
    dx[3] = torch.clamp(egp, min=0.0) + rat - p["Fsnc"] - et - p["k1"] * x[:, 3] + p["k2"] * x[:, 4]
    vmt = p["Vm0"] + p["Vmx"] * x[:, 6]
    uidt = vmt * x[:, 4] / (p["Km0"] + x[:, 4])
    dx[4] = -uidt + p["k1"] * x[:, 3] - p["k2"] * x[:, 4]
    dx[5] = -(p["m2"] + p["m4"]) * x[:, 5] + p["m1"] * x[:, 9] + p["ka1"] * x[:, 10] + p["ka2"] * x[:, 11]
    it = x[:, 5] / p["Vi"]
    dx[6] = -p["p2u"] * x[:, 6] + p["p2u"] * (it - p["Ib"])
    dx[7] = -p["ki"] * (x[:, 7] - it)
    dx[8] = -p["ki"] * (x[:, 8] - x[:, 7])
    dx[9] = -(p["m1"] + p["m30"]) * x[:, 9] + p["m2"] * x[:, 5]
    dx[10] = u - (p["ka1"] + p["kd"]) * x[:, 10]
    dx[11] = p["kd"] * x[:, 10] - p["ka2"] * x[:, 11]
    dx[12] = -p["ksc"] * x[:, 12] + p["ksc"] * x[:, 3]
    if dr is not None:
        dx += [-r["kmax"] * x[:, 13] + dr, r["kmax"] * x[:, 13] - kgut_r * x[:, 14], kgut_r * x[:, 14] - r["kabs"] * x[:, 15]]
    for i in MASKED + (RESCUE_MASKED if dr is not None else ()):
        dx[i] = torch.where(x[:, i] >= 0, dx[i], torch.zeros_like(dx[i]))
    return torch.stack(dx, -1)
