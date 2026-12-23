# quadrotor-sim2real

Real-to-sim-to-real for small quadrotors: custom MuJoCo Playground (MJX) environments, PPO
training with domain randomization, system identification from real flight logs, and
deployment on a real toy drone (KY605S).

## Plan

| Step | Output |
|---|---|
| 1 | Inspect the MuJoCo Menagerie Crazyflie model, hover-thrust sanity check |
| 2 | `CrazyflieHover` MJX environment |
| 3 | PPO hover policy (Brax, thousands of parallel envs) |
| 4 | Domain randomization (mass, thrust, latency, wind) and held-out robustness study |
| 5 | Waypoint task with a curriculum |
| 6 | `ToyDrone` environment: command-level twin of the KY605S, parameters from system identification |
| 7 | NumPy policy export for the real-time flight loop |
| 8 | Hardware: control link, camera tracking, system identification, deployment, sim vs. real metrics |

## Layout

```
envs/      MJX environments
configs/   training and drone-parameter configs
sysid/     system identification from real flight logs
deploy/    policy export and the real-drone flight loop
scripts/   train / eval entry points
```

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./scripts/fetch_assets.sh                      # Crazyflie model from MuJoCo Menagerie
python -c "import jax; print(jax.devices())"   # should list the GPU
```

## Usage

```bash
python scripts/inspect_model.py                # Step 1: model facts + hover-thrust sanity check
python scripts/check_env.py                    # Step 2: env checks + throughput
python scripts/train.py --name hover_v1        # Step 3: PPO training -> runs/hover_v1/
MUJOCO_GL=egl python scripts/eval.py runs/hover_v1 --video
```

Prefix any command with `JAX_PLATFORMS=cpu` to run without a GPU.

## Environment: `CrazyflieHover`

Reach and hold a random target with the Menagerie Crazyflie 2 (27 g).

| | |
|---|---|
| Control | 100 Hz policy, 500 Hz physics |
| Action | collective thrust (hover thrust ± 0.08 N) and body moments, normalized to [-1, 1] |
| Observation (22) | target − position, linear velocity, rotation matrix, angular velocity, previous action |
| Reward | exp(−distance / 0.3 m) + uprightness − angular-velocity and action-rate penalties |
| Termination | tilt > 60°, height < 3 cm, or more than 2 m from the target |

The Menagerie moment actuators (gear 1e-5 N·m) give under 0.5 rad/s² of angular
acceleration, too little authority to recover from disturbances, so the env raises
the gear to 1e-3 N·m (about 40 rad/s²). Contacts and fluid forces are disabled; see
`envs/crazyflie_hover.py` for the reasoning.

The Crazyflie model comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).

## Results

### `hover_v1`: nominal hover, no domain randomization

20M PPO steps, 2,048 parallel envs, seed 0, about 2 minutes on an RTX 4060 Laptop GPU.
Evaluated on 512 held-out episodes (5 s each) with the deterministic policy:

| Metric | Value |
|---|---|
| Early terminations | 0% |
| Reached within 10 cm | 100% |
| Median time to reach | 0.56 s |
| Hover error over the last second (mean / p95) | 1.5 mm / 2.9 mm |

This policy has only seen the nominal model: no mass, thrust, latency or wind
variation. Step 4 measures how it degrades when those change.
