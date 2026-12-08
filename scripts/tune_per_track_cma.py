"""Per-track tuning of driver v3 with CMA-ES (instead of CEM), on solo time trials.

Same search space, scoring and output format as scripts/tune_per_track.py (imported from
there); only the search changes: a numpy (mu/mu_w, lambda)-CMA-ES in the [0, 1] cube
(samples clipped to the bounds), which also learns correlations between parameters.
No extra dependency (the `cma` package is not needed).

At the end, base, best-seen set and final CMA mean race --check-seeds fresh seeds;
the fastest of the three there is kept.

Run from the repository root:

    PYTHONPATH=src uv run python scripts/tune_per_track_cma.py --tracks olivermath --generations 1 --population 4   # smoke test
    PYTHONPATH=src uv run python scripts/tune_per_track_cma.py --seeds 4 --check-seeds 4                        # all tracks
"""

import argparse
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tune_per_track import (CHECK_SEED_OFFSET, ROOT, SEARCH, TRACKS, TUNE_SEED_OFFSET,  # noqa: E402
                            evaluate, to_params, to_unit, track_length)


class CMAES:
    """Minimal (mu/mu_w, lambda)-CMA-ES (Hansen's tutorial), minimisation."""

    def __init__(self, mean: np.ndarray, sigma: float, lam: int):
        n = len(mean)
        self.n, self.lam, self.mean, self.sigma = n, lam, mean.astype(float), sigma
        self.mu = lam // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1.0 / np.sum(self.w ** 2)
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0.0, np.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.chi_n = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n ** 2))
        self.pc, self.ps, self.C = np.zeros(n), np.zeros(n), np.eye(n)
        self.gen = 0

    def ask(self, rng) -> list[np.ndarray]:
        self.C = (self.C + self.C.T) / 2
        d2, self.B = np.linalg.eigh(self.C)
        self.D = np.sqrt(np.maximum(d2, 1e-20))
        z = rng.standard_normal((self.lam, self.n))
        return [np.clip(self.mean + self.sigma * self.B @ (self.D * zi), 0.0, 1.0) for zi in z]

    def tell(self, xs: list[np.ndarray], scores: list[float]):
        order = np.argsort(scores)[: self.mu]
        y = np.array([(xs[i] - self.mean) / self.sigma for i in order])  # Clipped samples: stays in bounds
        yw = self.w @ y
        self.mean = self.mean + self.sigma * yw
        inv_sqrt = self.B @ np.diag(1 / self.D) @ self.B.T
        self.ps = (1 - self.cs) * self.ps + np.sqrt(self.cs * (2 - self.cs) * self.mueff) * inv_sqrt @ yw
        self.gen += 1
        hsig = (np.linalg.norm(self.ps) / np.sqrt(1 - (1 - self.cs) ** (2 * self.gen)) / self.chi_n
                < 1.4 + 2 / (self.n + 1))
        self.pc = (1 - self.cc) * self.pc + hsig * np.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        rank_mu = (self.w[:, None] * y).T @ y
        self.C = ((1 - self.c1 - self.cmu) * self.C
                  + self.c1 * (np.outer(self.pc, self.pc) + (1 - hsig) * self.cc * (2 - self.cc) * self.C)
                  + self.cmu * rank_mu)
        self.sigma *= np.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chi_n - 1))
        self.sigma = float(np.clip(self.sigma, 1e-3, 0.5))


def tune_track(pool, track: str, base: dict, args, run_dir: Path) -> dict:
    rng = np.random.default_rng(args.seed + TRACKS.index(track) if track in TRACKS else args.seed)
    seeds = [TUNE_SEED_OFFSET + s for s in range(args.seeds)]
    base_score = evaluate(pool, [base], track, seeds, args.max_steps)[0]
    best, best_score, history = dict(base), base_score, []
    es = CMAES(to_unit(base), args.sigma, args.population)
    start = time.time()
    for gen in range(args.generations):
        units = es.ask(rng)
        sets = [to_params(base, u) for u in units]
        scores = evaluate(pool, sets, track, seeds, args.max_steps)
        es.tell(units, scores)
        i = int(np.argmin(scores))
        if scores[i] < best_score:
            best, best_score = sets[i], scores[i]
        history.append({"generation": gen, "best": float(scores[i]), "mean_of_set": float(np.mean(scores)),
                        "best_so_far": best_score, "sigma": es.sigma})
        print(f"  {track} gen {gen}: best {scores[i]:.1f}  best so far {best_score:.1f}  sigma {es.sigma:.3f}  "
              f"(base {base_score:.1f}, {time.time() - start:.0f} s)", flush=True)

    # Fresh seeds: base vs best seen vs final mean (the mean is less fitted to the tuning races)
    mean_set = to_params(base, es.mean)
    check = [CHECK_SEED_OFFSET + s for s in range(args.check_seeds)]
    base_check, best_check, mean_check = evaluate(pool, [base, best, mean_set], track, check, args.max_steps)
    kept, params = min([("base", base_check, base), ("best", best_check, best), ("mean", mean_check, mean_set)],
                       key=lambda t: t[1])[0::2]
    result = {"track": track, "length": track_length(track), "base_tune": base_score, "tuned_tune": best_score,
              "base_check": base_check, "tuned_check": best_check, "mean_check": mean_check, "kept": kept,
              "params": params, "history": history}
    (run_dir / f"{track}.json").write_text(json.dumps(result, indent=1))
    print(f"{track}: tuning {base_score:.1f} -> {best_score:.1f}; check base {base_check:.1f}, "
          f"best {best_check:.1f}, mean {mean_check:.1f} -> keep {kept}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tracks", nargs="+", default=TRACKS)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--population", type=int, default=16)
    parser.add_argument("--sigma", type=float, default=0.12, help="Initial step size in the [0, 1] cube")
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--check-seeds", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument("--base", type=Path, default=ROOT / "src" / "driver_v3" / "best_params.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "per_track_cma")
    args = parser.parse_args()

    from driver_v3.driver import load_params

    base = {**load_params(args.base), "start_delay": 10}
    run_dir = (args.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps({**{k: str(v) for k, v in vars(args).items()},
                                                     "method": "cma-es", "search": SEARCH,
                                                     "base_params": base}, indent=1))
    table = {}
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        for track in args.tracks:
            r = tune_track(pool, track, base, args, run_dir)
            table[track] = {"length": r["length"], "params": r["params"]}
            (run_dir / "per_track_params.json").write_text(json.dumps(table, indent=1))
    print(f"Saved {run_dir / 'per_track_params.json'}")


if __name__ == "__main__":
    main()
