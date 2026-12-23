"""Step 3: train a CrazyflieHover policy with Brax PPO.

Each run writes to runs/<name>/: config.json (env + PPO config, seed, git
commit), metrics.jsonl (one line per evaluation), params.pkl (final policy).

Usage:
  python scripts/train.py --name hover_v1
  python scripts/train.py --name smoke --num-timesteps 200000 --num-envs 128
  python scripts/train.py --name hover_dr_v1 --dr    # with domain randomization
"""

import argparse
import functools
import json
import subprocess
import sys
import time
from pathlib import Path

import jax
from brax.io import model as brax_model
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
from mujoco_playground import wrapper

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from envs import CrazyflieHover, default_config  # noqa: E402
from envs import randomize  # noqa: E402

PPO_DEFAULTS = dict(
    num_timesteps=20_000_000,
    num_evals=10,
    num_envs=1024,
    batch_size=256,
    num_minibatches=32,
    num_updates_per_batch=4,
    unroll_length=20,
    discounting=0.97,
    learning_rate=3e-4,
    entropy_cost=1e-2,
    reward_scaling=1.0,
    normalize_observations=True,
    max_grad_norm=1.0,
)
POLICY_LAYERS = (128, 128, 128)
VALUE_LAYERS = (256, 256, 256)


def git_commit() -> str:
  try:
    out = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                         capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"],
                           capture_output=True, text=True).stdout.strip()
    return out + ("-dirty" if dirty else "")
  except (OSError, subprocess.CalledProcessError):
    return "unknown"


def make_network_factory():
  return functools.partial(
      ppo_networks.make_ppo_networks,
      policy_hidden_layer_sizes=POLICY_LAYERS,
      value_hidden_layer_sizes=VALUE_LAYERS,
  )


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--name", required=True)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--num-timesteps", type=int, default=PPO_DEFAULTS["num_timesteps"])
  parser.add_argument("--num-envs", type=int, default=PPO_DEFAULTS["num_envs"])
  parser.add_argument("--num-evals", type=int, default=PPO_DEFAULTS["num_evals"])
  parser.add_argument("--dr", action="store_true",
                      help="domain randomization: model params, delay, wind, obs noise")
  parser.add_argument("--no-integral", action="store_true",
                      help="drop the position-error integral from the observation")
  args = parser.parse_args()

  out = REPO / "runs" / args.name
  if out.exists():
    sys.exit(f"{out} already exists; pick another --name")
  out.mkdir(parents=True)

  env_cfg = default_config()
  env_cfg.dr.enabled = args.dr
  env_cfg.obs_integral = not args.no_integral
  env = CrazyflieHover(env_cfg)
  eval_env = CrazyflieHover(env_cfg)

  ppo_cfg = {**PPO_DEFAULTS, "num_timesteps": args.num_timesteps,
             "num_envs": args.num_envs, "num_evals": args.num_evals}
  # Brax requires batch_size * num_minibatches to be a multiple of num_envs.
  if (ppo_cfg["batch_size"] * ppo_cfg["num_minibatches"]) % ppo_cfg["num_envs"]:
    sys.exit("batch_size * num_minibatches must be a multiple of num_envs")

  (out / "config.json").write_text(json.dumps({
      "env": "CrazyflieHover",
      "env_config": env_cfg.to_dict(),
      "ppo": ppo_cfg,
      "policy_layers": POLICY_LAYERS,
      "value_layers": VALUE_LAYERS,
      "model_randomization": randomize.RANGES if args.dr else None,
      "seed": args.seed,
      "git_commit": git_commit(),
      "jax_backend": jax.default_backend(),
  }, indent=2))

  metrics_file = (out / "metrics.jsonl").open("w")
  t0 = time.time()

  def progress(step, metrics):
    row = {"step": int(step), "wall_s": round(time.time() - t0, 1)}
    row.update({k: float(v) for k, v in metrics.items()})
    metrics_file.write(json.dumps(row) + "\n")
    metrics_file.flush()
    print(f"step {step:>11,}  t={row['wall_s']:>7.1f}s  "
          f"reward={row.get('eval/episode_reward', float('nan')):8.1f}  "
          f"mean dist={row.get('eval/episode_distance', float('nan')) / max(row.get('eval/avg_episode_length', 1.0), 1.0):6.3f} m  "
          f"len={row.get('eval/avg_episode_length', float('nan')):6.1f}", flush=True)

  _, params, _ = ppo.train(
      environment=env,
      eval_env=eval_env,
      wrap_env_fn=wrapper.wrap_for_brax_training,
      episode_length=env_cfg.episode_length,
      network_factory=make_network_factory(),
      seed=args.seed,
      progress_fn=progress,
      randomization_fn=randomize.domain_randomize if args.dr else None,
      **ppo_cfg,
  )
  metrics_file.close()
  brax_model.save_params(str(out / "params.pkl"), params)
  print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
  main()
