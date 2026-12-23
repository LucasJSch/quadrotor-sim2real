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
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -c "import jax; print(jax.devices())"
```

The Crazyflie model comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).
