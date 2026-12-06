#!/usr/bin/env python3
"""A counterfactual training population on the GPU: imperfect people with branches of what a changed action does.

Each person lives as :mod:`synthetic.gpu.life` simulates them, with the settings of ``simulation.yaml``. At chosen
moments their body is saved, and from each saved state two futures of four hours are run side by side on the GPU:
the person's inputs exactly as they were received (the base trace), and the same inputs with one action changed
(the branch trace). Everything else is held as recorded, open loop, so the difference between the two traces is the
effect of that one change on that body at that moment. Both traces carry the same sensor noise.

The moments and their changes, per person (as in the earlier CPU population of the forecasting repository):

- ``bolus_scale``: a planned meal bolus of 0.5 U or more, scaled by 0, 0.5, 1.5 and 2 (the test kinds);
- ``meal_scale``: a planned meal, scaled by 0, 0.5 and 1.5;
- ``random_bolus`` and ``random_meal``: a bolus of 0.5 to 5 U or a meal of 10 to 80 g added at a random moment,
  independent of the person's state (the randomised training kinds).

Moments are drawn from the plan before the run, from the second day on and at least four hours before the end, from
a random stream of their own, so the people are those of :mod:`synthetic.gpu.check` with the same seed.

One ``person_NNNNN.npz`` per person, readable by the forecasting repository's trainers:

- factual series at five-minute steps: ``cgm`` (sensor), ``gsub`` (noise-free), ``ins`` (U per step, as delivered
  to the body), ``carb`` (g per step, as eaten: stage 1 is ideal data), ``logged`` (g per step, as the person logged
  it, for stage 2), ``bolus`` (U per step of the boluses within ``ins``);
- the person: ``base_name``, ``mode`` (loop, pump or mdi), ``loop``, ``bw``, ``cr`` and ``cf`` (the body's true carb
  ratio and correction factor), ``cr_set`` and ``cf_set`` (what the person uses), ``dynamics``, ``insulin_type``
  (``template`` for the original model's insulin, else standard, fiasp, lyumjev or regular) and ``insulin_tau`` (its
  absorption delay in minutes), ``insulin_action`` (its sensitivity and speed multipliers, 1 and 1 when not
  scaled); ``rescue`` (g per step of the carbs eaten for lows, within ``carb``);
- per branch: ``kind``, ``step`` (the five-minute step of the branch start), ``scale``, ``dcho`` and ``dins`` (the
  change in g and U), ``trace`` and ``base_trace`` (49 sensor readings from the branch start, five minutes apart),
  ``trace_true`` and ``base_trace_true`` (the same, noise-free).

A person whose glucose left 40 to 400 mg/dL is still written, with ``out_of_bounds`` set, so the caller decides.
People already written are skipped, so a preempted job resumes.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from synthetic.generators import uva_padova as up
from synthetic.gpu import check as LC
from synthetic.gpu import generator_behaviour as BT
from synthetic.gpu import life as BL
from synthetic.gpu import patient as U

STEP = BT.STEP
DAY = BT.DAY
FUTURE_MIN = 240
BOLUS_SCALES = (0.0, 0.5, 1.5, 2.0)
MEAL_SCALES = (0.0, 0.5, 1.5)
DYNAMICS = ("kabs", "kmax", "kmin", "Vmx", "p2u", "ki", "ksc")
STATE = ("x", "last_qsto", "last_food", "last_cho", "eating", "planned")


def choose_moments(plan, extra, index, seed, days, moments, random_moments):
    """The branches of one person: [kind, start minute, scale, change g, change U, minute of the change] per branch.
    A branch starts at the five-minute step holding its event, so its readings fall on the factual grid; the bolus
    change is filled in after the run, when the bolus given is known."""
    rng = np.random.default_rng([seed, index, 61])
    T = days * DAY
    lo, hi = DAY, T - FUTURE_MIN - STEP
    meals = extra.meals if extra.meals is not None else plan.meals
    bol = np.flatnonzero(extra.boluses[lo:hi] >= 0.5) + lo
    meal = np.flatnonzero(meals[lo:hi] > 0) + lo
    out = []
    for kind, pool, scales in (("bolus_scale", bol, BOLUS_SCALES), ("meal_scale", meal, MEAL_SCALES)):
        if len(pool) == 0:
            continue
        for m in np.sort(rng.choice(pool, min(moments, len(pool)), replace=False)):
            for s in scales:
                out.append([kind, int(m) // STEP * STEP, float(s), 0.0, 0.0, int(m)])
    for _ in range(random_moments):
        m = int(rng.integers(lo // STEP, hi // STEP)) * STEP
        if rng.random() < 0.5:
            out.append(["random_bolus", m, 1.0, 0.0, float(rng.uniform(0.5, 5.0)), m])
        else:
            out.append(["random_meal", m, 1.0, float(rng.uniform(10.0, 80.0)), 0.0, m])
    return out


class Recorder:
    """Wraps ``Patients.step`` of a batch: saves the state of the people who branch at this minute, before the minute
    is simulated, and records the carbs announced, the rescue carbs and the insulin delivered every minute."""

    def __init__(self, pts, snaps: dict[int, list[int]], B: int, T: int, device, dtype):
        self.pts, self.snaps, self.minute = pts, snaps, 0
        self.keys = STATE + (("ubuf",) if pts.tau is not None else ())
        self.cho = torch.zeros(B, T, dtype=dtype, device=device)
        self.rescue = torch.zeros(B, T, dtype=dtype, device=device)
        self.ins = torch.zeros(B, T, dtype=dtype, device=device)
        self.saved: dict[tuple[int, int], dict] = {}
        self._step = pts.step
        pts.step = self.step

    def step(self, cho, insulin, rescue=None):
        m = self.minute
        people = self.snaps.get(m)
        if people:
            idx = torch.as_tensor(people, device=self.cho.device)
            rows = {k: getattr(self.pts, k)[idx].clone() for k in self.keys}
            for j, b in enumerate(people):
                self.saved[(b, m)] = {k: v[j] for k, v in rows.items()}
        self.cho[:, m] = cho
        self.ins[:, m] = insulin
        if rescue is None:
            self._step(cho, insulin)
        else:
            self.rescue[:, m] = rescue
            self._step(cho, insulin, rescue)
        self.minute += 1


@torch.no_grad()
def rollouts(params, states, mult, cho, ins, noise, st, smin, smax, device, dtype, substeps=16, tau=None,
             rescue=None):
    """Run N futures of FUTURE_MIN minutes from saved states. ``params`` (N, P); ``mult`` (N, F, 5); ``cho``,
    ``ins`` and ``rescue`` (N, F) per minute; ``noise`` (N, F // st + 1) sensor noise from the branch start; ``tau``
    (N,) the insulin delays, or None; ``rescue`` None when the body has no rescue gut. Returns the sensor and the
    noise-free readings every five minutes, (N, F // STEP + 1) each."""
    t = lambda a: torch.as_tensor(a, dtype=dtype, device=device)  # noqa: E731
    pts = U.Patients(t(params), torch.stack([s["x"] for s in states]).to(dtype), substeps,
                     tau=None if tau is None else t(tau), rescue_gut=rescue is not None)
    for k in STATE[1:] + (("ubuf",) if tau is not None else ()):
        v = torch.stack([s[k] for s in states])
        setattr(pts, k, v if v.dtype == torch.bool else v.to(dtype))
    mult, cho, ins, noise = t(mult), t(cho), t(ins), t(noise)
    rescue = None if rescue is None else t(rescue)
    F = cho.size(1)
    true, sensor = [], []
    for minute in range(F + 1):
        if minute % STEP == 0:
            g = pts.gsub()
            true.append(g)
            reading = torch.clamp(g + noise[:, minute // st], smin, smax)
            sensor.append(torch.clamp(reading, up.CGM_MIN, up.CGM_MAX))
        if minute == F:
            break
        pts.set_varying(mult[:, minute])
        if rescue is None:
            pts.step(cho[:, minute], ins[:, minute])
        else:
            pts.step(cho[:, minute], ins[:, minute], rescue[:, minute])
    return torch.stack(sensor, 1).cpu().numpy(), torch.stack(true, 1).cpu().numpy()


def _plan(job):
    index, seed, days = job
    p = BT.plan(index, seed, LC.tuning(), days)
    p.rng_after_plan = None
    return p, BL.plan_life(p, LC.tuning(), BL.Life.load(), days, seed)


def generate(indices, args, device="cuda", dtype=torch.float32):
    """Simulate one batch of people and write their files."""
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        pairs = list(ex.map(_plan, [(i, args.seed, args.days) for i in indices], chunksize=8))
    plans, extras = [p for p, _ in pairs], [x for _, x in pairs]
    life = BL.Life.load()
    if any(x.meal_gut is not None for x in extras):
        # The branch replays do not carry the per-minute meal-composition arrays yet; they would not replay.
        raise NotImplementedError("meal composition is not supported by the counterfactual population yet")
    plans, extras = BL.fit_settings(plans, extras, life, device=device)
    branches = [choose_moments(p, x, i, args.seed, args.days, args.moments, args.random_moments)
                for p, x, i in zip(plans, extras, indices)]
    snaps: dict[int, list[int]] = {}
    for b, br in enumerate(branches):
        for m in sorted({r[1] for r in br}):
            snaps.setdefault(m, []).append(b)
    batch = BL.LifeBatch(plans, extras, LC.tuning(), life, args.days, device, dtype, compile=args.compile)
    B, T = len(plans), args.days * DAY
    rec = Recorder(batch.pts, snaps, B, T, device, dtype)
    out = batch.run()
    t1 = time.time()
    cho_min, ins_min = rec.cho.cpu().numpy(), rec.ins.cpu().numpy()
    res_min = rec.rescue.cpu().numpy() if life.rescue_gut else None
    tau_all = BL.taus(extras)
    pend_after = batch.pend.cpu().numpy()  # every bolus asked for, minute by minute
    o = {k: v.double().cpu().numpy() if v.is_floating_point() else v.cpu().numpy() for k, v in out.items()}
    noise = batch.noise.cpu().numpy()
    st, smin, smax = batch.st, batch.smin, batch.smax
    base_params = np.stack(BL.bodies(plans, extras))
    # Build every future: one base per (person, minute), one changed per branch.
    jobs = []      # (person, start minute, change g, change U, offset of the change)
    for b, br in enumerate(branches):
        for m in sorted({r[1] for r in br}):
            jobs.append((b, m, 0.0, 0.0, 0))
        for r in br:
            kind, s, mc = r[0], r[2], r[5]
            if kind == "bolus_scale":
                r[4] = float(pend_after[b, mc]) * (s - 1.0)   # the bolus given at that minute, scaled
            elif kind == "meal_scale":
                r[3] = float(cho_min[b, mc]) * (s - 1.0)
            jobs.append((b, r[1], r[3], r[4], mc - r[1]))
    F = FUTURE_MIN
    results_s, results_t = [], []
    for c0 in range(0, len(jobs), args.rollout_batch):
        chunk = jobs[c0:c0 + args.rollout_batch]
        bs = [j[0] for j in chunk]
        ms = [j[1] for j in chunk]
        cho = np.stack([cho_min[b, m:m + F] for b, m in zip(bs, ms)]).copy()
        ins = np.stack([ins_min[b, m:m + F] for b, m in zip(bs, ms)]).copy()
        rows_, offs = np.arange(len(chunk)), np.array([j[4] for j in chunk])
        cho[rows_, offs] = np.maximum(cho[rows_, offs] + np.array([j[2] for j in chunk]), 0.0)
        ins[rows_, offs] = np.maximum(ins[rows_, offs] + np.array([j[3] for j in chunk]), 0.0)
        mult = np.stack([batch.mult_cpu[b, m:m + F] for b, m in zip(bs, ms)])
        nz = np.stack([noise[b, m // st: m // st + F // st + 2] for b, m in zip(bs, ms)])
        states = [rec.saved[(b, m)] for b, m in zip(bs, ms)]
        res = None if res_min is None else np.stack([res_min[b, m:m + F] for b, m in zip(bs, ms)])
        s_, t_ = rollouts(base_params[bs], states, mult, cho, ins, nz, st, smin, smax, device, dtype, args.substeps,
                          tau=None if tau_all is None else tau_all[bs], rescue=res)
        results_s.append(s_)
        results_t.append(t_)
    sensor, true = np.concatenate(results_s), np.concatenate(results_t)
    pos = {j: k for k, j in enumerate(jobs)}
    t2 = time.time()
    written = 0
    for b, (p, x, i) in enumerate(zip(plans, extras, indices)):
        br = branches[b]
        base_of = {m: pos[(b, m, 0.0, 0.0, 0)] for m in {r[1] for r in br}}
        rows = [pos[(b, r[1], r[3], r[4], r[5] - r[1])] for r in br]
        bases = [base_of[r[1]] for r in br]
        n = T // STEP
        rec_out = dict(
            cgm=o["cgm"][b].astype(np.float32), gsub=o["gsub"][b].astype(np.float32),
            ins=o["ins"][b].astype(np.float32), carb=o["carb"][b].astype(np.float32),
            logged=o["logged"][b].astype(np.float32),
            bolus=pend_after[b, :n * STEP].reshape(n, STEP).sum(1).astype(np.float32),
            base_name=np.array(p.person.base_name), mode=np.array(BL.MODE_NAMES[int(o["mode"][b])]),
            loop=np.array(int(o["mode"][b]) == BL.LOOP), bw=np.array(float(p.params[0])),
            cr=np.array(float(x.cr_true)), cf=np.array(float(x.cf_true)),
            cr_set=np.array(float(x.cr)), cf_set=np.array(float(x.cf)),
            dynamics=np.array([float(p.params[list(U.PARAMS).index(k)]) for k in DYNAMICS]),
            insulin_type=np.array(x.insulin_type), insulin_tau=np.array(float(x.tau)),
            insulin_action=np.array(x.action, dtype=np.float32),
            rescue=o["rescue"][b].astype(np.float32),
            out_of_bounds=np.array(bool(o["out_of_bounds"][b])),
            # the unchanged future against the factual run, mg/dL: 0 up to rounding if the replay is faithful
            replay_diff=np.array(float(max((np.abs(true[k] - o["gsub"][b][m // STEP: m // STEP + FUTURE_MIN // STEP + 1]).max()
                                            for m, k in base_of.items()), default=0.0))),
            kind=np.array([r[0] for r in br]), step=np.array([r[1] // STEP for r in br], dtype=np.int32),
            scale=np.array([r[2] for r in br], dtype=np.float32),
            dcho=np.array([r[3] for r in br], dtype=np.float32), dins=np.array([r[4] for r in br], dtype=np.float32),
            trace=sensor[rows].astype(np.float32), base_trace=sensor[bases].astype(np.float32),
            trace_true=true[rows].astype(np.float32), base_trace_true=true[bases].astype(np.float32),
        )
        path = args.out / f"person_{i:05d}.npz"
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **rec_out)
        tmp.rename(path)
        written += 1
    return {"people": written, "branches": len(jobs), "simulate_s": round(t1 - t0), "rollout_s": round(t2 - t1),
            "write_s": round(time.time() - t2), "out_of_bounds": int(o["out_of_bounds"].sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--people", type=int, default=20000)
    ap.add_argument("--first", type=int, default=0, help="Index of the first person.")
    ap.add_argument("--days", type=int, default=90)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--batch", type=int, default=512, help="People simulated together.")
    ap.add_argument("--moments", type=int, default=4, help="Scaled bolus moments and scaled meal moments, each.")
    ap.add_argument("--random-moments", type=int, default=60)
    ap.add_argument("--rollout-batch", type=int, default=8192)
    ap.add_argument("--substeps", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "settings.json").write_text(json.dumps({"config": BL.load_config(), **{k: str(v) for k, v in vars(args).items()}},
                                                      indent=1))
    todo = [i for i in range(args.first, args.first + args.people) if not (args.out / f"person_{i:05d}.npz").exists()]
    for c in range(0, len(todo), args.batch):
        report = generate(todo[c:c + args.batch], args)
        print(json.dumps({"first": todo[c], **report}), flush=True)


if __name__ == "__main__":
    main()
