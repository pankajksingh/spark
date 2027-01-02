"""Test three trained policies and save the results next to them, in measurements.json.

    python measure.py results

Every policy faces the same attempts (the same seeds), in two worlds:

    ideal      perfect sensors and instant motors, as in phase 1
    realistic  the noise, delay, weight, grip and motor changes of phase 3, without its random pushes

Then it makes one realistic change at a time, to see which of them a policy can't handle.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # many small jobs: one thread each

import numpy as np

from simulate import attempt, load_policy, make_env, motors_off

FORCES = [round(0.05 + 0.025 * i, 3) for i in range(11)]  # newtons
STAND_ATTEMPTS, PUSH_ATTEMPTS, CHANGE_ATTEMPTS = 20, 40, 20
CHANGES = {  # one at a time, on top of phase 2's noise and delay
    "body 20% lighter": dict(mass_scale_range=(0.8, 0.8)),
    "body 20% heavier": dict(mass_scale_range=(1.2, 1.2)),
    "50% more grip": dict(friction_scale_range=(1.5, 1.5)),
    "motor noise": dict(motor_noise_scale=0.02),
} | {f"motors at {p}%": dict(motor_gain_range=(p / 100, p / 100)) for p in (100, 90, 80, 70, 60, 50, 40)}


def push_time(seed):
    """When the push comes: a random moment 1 to 2 seconds in, the same for every policy."""
    return np.random.default_rng(seed).uniform(1, 2)


def job(args):
    folder, test, phase, world, force, change = args
    act = load_policy(Path(folder) / "policies" / f"phase-{phase}.pt") if phase else motors_off
    env = make_env(world, **CHANGES.get(change, {}))
    if test == "stand":
        runs = [attempt(act, seed=s, seconds=50, env=env) for s in range(STAND_ATTEMPTS)]
    elif test == "change":
        runs = [attempt(act, seed=s, seconds=10, env=env) for s in range(CHANGE_ATTEMPTS)]
    else:
        runs = [
            attempt(act, seed=s, seconds=5, pushes=[(push_time(s), force)], env=env)
            for s in range(PUSH_ATTEMPTS)
        ]
    return dict(
        test=test, phase=phase, world=world, force=force, change=change, attempts=len(runs),
        survived=sum(r["up"] for r in runs),
        **{k: round(float(np.mean([r[k] for r in runs])), 4)
           for k in ("seconds", "total", "lean", "effort", "drift_cm")},
    )


def main(folder):
    worlds = ("ideal", "realistic")
    jobs = [(folder, "stand", p, w, 0.0, None) for p, w in product((0, 1, 2, 3), worlds)]
    jobs += [
        (folder, "push", p, w, sign * f, None)
        for p, w, sign, f in product((1, 2, 3), worlds, (1, -1), FORCES)
    ]
    jobs += [(folder, "change", p, "noisy", 0.0, c) for p, c in product((1, 2, 3), CHANGES)]
    workers = max(1, min(6, (os.cpu_count() or 2) - 2))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(job, jobs))
    path = Path(folder) / "measurements.json"
    path.write_text(json.dumps(rows, indent=1))
    print(f"Saved {len(rows)} results to {path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
