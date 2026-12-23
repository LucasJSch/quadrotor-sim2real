"""Step 4: robustness study over a grid of physical parameters.

Evaluates each trained policy on every cell of
  mass scale x action delay x constant wind
with observation noise and wind gusts on in every cell. The grid extends past
the DR training ranges (mass 0.9-1.1, delay 0-30 ms, wind <= 0.04 N) to show how
each policy degrades out of distribution.

A rollout succeeds if the episode runs to the end and the mean distance to the
target over the last second is under SUCCESS_RADIUS.

Outputs: results/robustness/robustness.json and robustness.png (one heatmap
per policy and wind level, success rate over mass x delay).

Usage:
  python scripts/robustness.py runs/hover_v2 runs/hover_dr_v1 [--episodes 64]
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from envs import randomize  # noqa: E402
from scripts.eval import env_for_run, load_policy  # noqa: E402

MASS_SCALES = [0.8, 0.9, 1.0, 1.1, 1.2]
DELAY_STEPS = [0, 1, 2, 3, 5]  # x10 ms at 100 Hz
WIND_N = [0.0, 0.02, 0.04, 0.06]
SUCCESS_RADIUS = 0.05  # m
# DR training ranges, used to mark in-distribution cells.
TRAIN_MASS = randomize.RANGES["mass_scale"]
TRAIN_DELAY_MAX = 3
TRAIN_WIND_MAX = 0.04


def evaluate(run: Path, episodes: int, seed: int) -> dict:
  env = env_for_run(run)  # DR values come from the grid, not the config
  policy = load_policy(run, env)
  base_model = env.mjx_model
  horizon = env._config.episode_length
  last_second = int(round(1.0 / env.dt))
  gust_std = env._config.dr.gust_std

  def rollout(mass, delay, wind_mag, key):
    k_reset, k_dir = jax.random.split(key)
    old = env._mjx_model
    env._mjx_model = randomize.scale_model(base_model, mass, 1.0, 1.0)
    try:
      state = env.reset(k_reset)
      heading = jax.random.uniform(k_dir, (), minval=-jp.pi, maxval=jp.pi)
      info = {
          **state.info,
          "delay": delay.astype(jp.int32),
          "wind": wind_mag * jp.array([jp.cos(heading), jp.sin(heading), 0.0]),
          "gust_std": jp.asarray(gust_std),
          "obs_noise": jp.asarray(1.0),
      }
      state = state.replace(info=info)

      def body(carry, _):
        state, alive = carry
        action, _ = policy(state.obs, key)
        nxt = env.step(state, action)
        alive = alive & (nxt.done == 0)
        dist = jp.linalg.norm(nxt.info["target"] - nxt.data.qpos[:3])
        return (nxt, alive), dist

      (_, alive), dist = jax.lax.scan(body, (state, jp.array(True)), None, horizon)
    finally:
      env._mjx_model = old
    final_err = dist[-last_second:].mean()
    return alive, final_err

  cells = list(itertools.product(MASS_SCALES, DELAY_STEPS, WIND_N))
  mass = np.repeat([c[0] for c in cells], episodes)
  delay = np.repeat([c[1] for c in cells], episodes)
  wind = np.repeat([c[2] for c in cells], episodes)
  keys = jax.random.split(jax.random.PRNGKey(seed), len(mass))
  alive, err = jax.jit(jax.vmap(rollout))(
      jp.asarray(mass, jp.float32), jp.asarray(delay), jp.asarray(wind, jp.float32), keys)
  alive = np.asarray(alive).reshape(len(cells), episodes)
  err = np.asarray(err).reshape(len(cells), episodes)
  success = alive & (err < SUCCESS_RADIUS)

  rows = []
  for i, (m, d, w) in enumerate(cells):
    ok = err[i][alive[i]]
    in_dist = (TRAIN_MASS[0] <= m <= TRAIN_MASS[1] and d <= TRAIN_DELAY_MAX
               and w <= TRAIN_WIND_MAX)
    rows.append({
        "mass_scale": m, "delay_ms": d * 10, "wind_n": w, "in_dr_range": in_dist,
        "success_rate": float(success[i].mean()),
        "early_termination_rate": float(1 - alive[i].mean()),
        "final_error_median_m": float(np.median(ok)) if ok.size else None,
    })
  in_d = [r["success_rate"] for r in rows if r["in_dr_range"]]
  out_d = [r["success_rate"] for r in rows if not r["in_dr_range"]]
  return {
      "run": run.name,
      "success_in_dr_range": float(np.mean(in_d)),
      "success_outside_dr_range": float(np.mean(out_d)),
      "success_overall": float(np.mean([r["success_rate"] for r in rows])),
      "cells": rows,
  }


def plot(results: list, path: Path) -> None:
  import matplotlib
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  from matplotlib.patches import Rectangle

  fig, axes = plt.subplots(len(results), len(WIND_N),
                           figsize=(3.2 * len(WIND_N), 3.0 * len(results)),
                           squeeze=False, constrained_layout=True)
  for r_i, res in enumerate(results):
    for w_i, w in enumerate(WIND_N):
      grid = np.zeros((len(MASS_SCALES), len(DELAY_STEPS)))
      for c in res["cells"]:
        if c["wind_n"] == w:
          grid[MASS_SCALES.index(c["mass_scale"]),
               DELAY_STEPS.index(c["delay_ms"] // 10)] = c["success_rate"]
      ax = axes[r_i, w_i]
      im = ax.imshow(grid, vmin=0, vmax=1, cmap="viridis", origin="lower")
      for y in range(grid.shape[0]):
        for x in range(grid.shape[1]):
          ax.text(x, y, f"{grid[y, x]:.0%}", ha="center", va="center", fontsize=7,
                  color="white" if grid[y, x] < 0.6 else "black")
      if w <= TRAIN_WIND_MAX:
        y0 = MASS_SCALES.index(TRAIN_MASS[0]) - 0.5
        y1 = MASS_SCALES.index(TRAIN_MASS[1]) + 0.5
        x1 = DELAY_STEPS.index(TRAIN_DELAY_MAX) + 0.5
        ax.add_patch(Rectangle((-0.5, y0), x1 + 0.5, y1 - y0, fill=False,
                               edgecolor="red", linewidth=1.5, linestyle="--"))
      ax.set_xticks(range(len(DELAY_STEPS)), [f"{d * 10}" for d in DELAY_STEPS])
      ax.set_yticks(range(len(MASS_SCALES)), [f"{m:.1f}" for m in MASS_SCALES])
      ax.set_xlabel("action delay (ms)")
      if w_i == 0:
        ax.set_ylabel(f"{res['run']}\nmass scale")
      ax.set_title(f"wind {w:.2f} N")
  fig.colorbar(im, ax=axes, shrink=0.6, label="success rate")
  fig.suptitle("Hover success rate (red box: DR training range)")
  fig.savefig(path, dpi=130)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("runs", type=Path, nargs="+")
  parser.add_argument("--episodes", type=int, default=64, help="episodes per grid cell")
  parser.add_argument("--seed", type=int, default=7)
  parser.add_argument("--out", type=Path, default=REPO / "results" / "robustness")
  args = parser.parse_args()

  args.out.mkdir(parents=True, exist_ok=True)
  results = []
  for run in args.runs:
    res = evaluate(run, args.episodes, args.seed)
    results.append(res)
    print(f"{run.name:20s} success: in DR range {res['success_in_dr_range']:.1%}, "
          f"outside {res['success_outside_dr_range']:.1%}, "
          f"overall {res['success_overall']:.1%}")
  (args.out / "robustness.json").write_text(json.dumps(results, indent=2))
  plot(results, args.out / "robustness.png")
  print(f"-> {args.out}")


if __name__ == "__main__":
  main()
