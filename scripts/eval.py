"""Evaluate a trained CrazyflieHover policy.

Runs N full episodes in parallel with the deterministic policy and reports:
  - early-termination rate (crash / tilt / fly-away before the episode ends)
  - final hover error: mean distance to target over the last second
  - time to reach: first time within 10 cm of the target
Optionally renders one episode to an mp4 (needs MUJOCO_GL=egl or osmesa).

Usage:
  python scripts/eval.py runs/hover_v1 [--episodes 256] [--video]
"""

import argparse
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
from brax.io import model as brax_model
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from envs import CrazyflieHover, default_config  # noqa: E402
from scripts.train import make_network_factory  # noqa: E402

REACH_RADIUS = 0.10  # m


def env_for_run(run: Path) -> CrazyflieHover:
  """Env matching a run's saved config, with training-time DR turned off.

  Runs from before the integral observation existed have no `obs_integral`
  key and were trained without it.
  """
  saved = json.loads((run / "config.json").read_text())["env_config"]
  cfg = default_config()
  cfg.obs_integral = saved.get("obs_integral", False)
  return CrazyflieHover(cfg)


def load_policy(run: Path, env: CrazyflieHover):
  params = brax_model.load_params(str(run / "params.pkl"))
  networks = make_network_factory()(
      env.observation_size, env.action_size,
      preprocess_observations_fn=running_statistics.normalize,
  )
  return ppo_networks.make_inference_fn(networks)(params, deterministic=True)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("run", type=Path)
  parser.add_argument("--episodes", type=int, default=256)
  parser.add_argument("--seed", type=int, default=123)
  parser.add_argument("--video", action="store_true")
  args = parser.parse_args()

  env = env_for_run(args.run)
  policy = load_policy(args.run, env)
  horizon = env._config.episode_length
  last_second = int(round(1.0 / env.dt))

  def rollout(key):
    state = env.reset(key)

    def body(carry, _):
      state, alive = carry
      action, _ = policy(state.obs, key)
      nxt = env.step(state, action)
      alive = alive & (nxt.done == 0)
      dist = jp.linalg.norm(nxt.info["target"] - nxt.data.qpos[:3])
      return (nxt, alive), (dist, alive)

    _, (dist, alive) = jax.lax.scan(body, (state, jp.array(True)), None, horizon)
    return dist, alive

  keys = jax.random.split(jax.random.PRNGKey(args.seed), args.episodes)
  dist, alive = jax.jit(jax.vmap(rollout))(keys)
  dist, alive = np.asarray(dist), np.asarray(alive)

  survived = alive[:, -1]
  final_err = dist[survived, -last_second:].mean(axis=1)
  within = dist < REACH_RADIUS
  reached = within.any(axis=1) & survived
  t_reach = within.argmax(axis=1)[reached] * env.dt

  results = {
      "episodes": args.episodes,
      "early_termination_rate": float(1 - survived.mean()),
      "final_error_mean_m": float(final_err.mean()) if final_err.size else None,
      "final_error_p95_m": float(np.percentile(final_err, 95)) if final_err.size else None,
      "reach_rate": float(reached.mean()),
      "time_to_reach_median_s": float(np.median(t_reach)) if t_reach.size else None,
  }
  print(json.dumps(results, indent=2))
  (args.run / "eval.json").write_text(json.dumps(results, indent=2))

  if args.video:
    import mediapy

    state = jax.jit(env.reset)(jax.random.PRNGKey(args.seed))
    step, act = jax.jit(env.step), jax.jit(policy)
    traj = [state]
    for _ in range(horizon):
      action, _ = act(state.obs, jax.random.PRNGKey(0))
      state = step(state, action)
      traj.append(state)
      if state.done:
        break
    frames = env.render(traj, camera="track", height=480, width=640)
    path = args.run / "rollout.mp4"
    mediapy.write_video(str(path), frames, fps=1.0 / env.dt)
    print(f"video -> {path}")


if __name__ == "__main__":
  main()
