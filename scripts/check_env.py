"""Step 2 checks for CrazyflieHover, run before any training.

1. Zero action from a level, motionless start at the target holds position.
2. 1000 steps of random actions on a batch of envs: no NaNs, terminations happen
   and their reasons are reported.
3. Batched stepping throughput on the current JAX backend.

Usage: python scripts/check_env.py [--num-envs 1024]
"""

import argparse
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from envs import CrazyflieHover  # noqa: E402


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--num-envs", type=int, default=1024)
  args = parser.parse_args()

  env = CrazyflieHover()
  print(f"backend: {jax.default_backend()}, obs size: {env.observation_size}, "
        f"action size: {env.action_size}, n_substeps: {env.n_substeps}")
  reset = jax.jit(env.reset)
  step = jax.jit(env.step)

  # 1. Zero action from rest at the target.
  state = reset(jax.random.PRNGKey(0))
  target = state.info["target"]
  data = state.data.replace(
      qpos=jp.concatenate([target, jp.array([1.0, 0, 0, 0])]),
      qvel=jp.zeros(6),
  )
  state = state.replace(data=data)
  for _ in range(200):
    state = step(state, jp.zeros(4))
  drift = float(jp.linalg.norm(state.data.qpos[:3] - target))
  print(f"[1] zero action for 2 s from rest at target: drift = {drift:.2e} m, "
        f"done = {bool(state.done)}")
  assert drift < 1e-3, "hover thrust mapping is wrong"

  # 2. Random actions on a batch.
  n = args.num_envs
  v_reset = jax.jit(jax.vmap(env.reset))
  v_step = jax.jit(jax.vmap(env.step))
  keys = jax.random.split(jax.random.PRNGKey(1), n)
  state = v_reset(keys)
  assert state.obs.shape == (n, env.observation_size)
  rng = jax.random.PRNGKey(2)
  done_any = np.zeros(n, dtype=bool)
  reasons = {k: 0 for k in ("tilt", "floor", "distance")}
  for _ in range(1000):
    rng, k = jax.random.split(rng)
    action = jax.random.uniform(k, (n, 4), minval=-1, maxval=1)
    state = v_step(state, action)
    newly = np.asarray(state.done, dtype=bool) & ~done_any
    for r in reasons:
      reasons[r] += int(np.sum(newly & (np.asarray(state.metrics[f"terminated/{r}"]) > 0)))
    done_any |= np.asarray(state.done, dtype=bool)
  finite = bool(jp.isfinite(state.obs).all()) and bool(jp.isfinite(state.reward).all())
  print(f"[2] random actions, {n} envs x 1000 steps: finite = {finite}, "
        f"terminated = {done_any.mean():.0%}, first-termination reasons = {reasons}")
  assert finite

  # 3. Throughput.
  state = v_reset(keys)
  action = jp.zeros((n, 4))
  state = v_step(state, action)
  jax.block_until_ready(state.obs)
  t0 = time.perf_counter()
  steps = 200
  for _ in range(steps):
    state = v_step(state, action)
  jax.block_until_ready(state.obs)
  dt = time.perf_counter() - t0
  print(f"[3] throughput: {n * steps / dt:,.0f} env steps/s "
        f"({n * steps * env.n_substeps / dt:,.0f} physics steps/s)")


if __name__ == "__main__":
  main()
