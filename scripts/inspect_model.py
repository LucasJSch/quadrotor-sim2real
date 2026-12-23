"""Step 1: inspect the Menagerie Crazyflie model and sanity-check hover thrust.

Prints mass, inertia, actuators and integrator settings, then runs three short
open-loop rollouts in plain MuJoCo: thrust = m*g (should hold altitude), +10%
(should climb) and -10% (should descend). Finally checks the model converts to MJX.

Usage: python scripts/inspect_model.py
"""

import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from envs.assets import CF2_SCENE, require  # noqa: E402


def main() -> None:
  model = mujoco.MjModel.from_xml_path(str(require(CF2_SCENE)))
  body = model.body("cf2")
  mass = float(body.mass[0])
  g = float(-model.opt.gravity[2])
  hover = mass * g

  integrator = mujoco.mjtIntegrator(int(model.opt.integrator)).name
  print(f"timestep          : {model.opt.timestep} s")
  print(f"integrator        : {integrator}")
  print(f"fluid density/visc: {model.opt.density} / {model.opt.viscosity}")
  print(f"mass              : {mass} kg")
  print(f"inertia (diag)    : {body.inertia}")
  print(f"hover thrust m*g  : {hover:.5f} N")
  print("actuators:")
  for i in range(model.nu):
    a = model.actuator(i)
    print(f"  {a.name:12s} ctrlrange={a.ctrlrange} gear={a.gear[:6]}")
  key = model.key("hover")
  print(f"keyframe 'hover' ctrl: {key.ctrl}")

  print("\nopen-loop thrust test, 2 s from z=1.0 m:")
  data = mujoco.MjData(model)
  for scale in (1.0, 1.1, 0.9):
    mujoco.mj_resetData(model, data)
    data.qpos[2] = 1.0
    data.ctrl[0] = hover * scale
    for _ in range(int(2.0 / model.opt.timestep)):
      mujoco.mj_step(model, data)
    print(f"  thrust = {scale:.1f} * m*g -> z = {data.qpos[2]:.3f} m, "
          f"vz = {data.qvel[2]:+.3f} m/s")

  # Max angular acceleration the moment actuators can produce at |ctrl| = 1.
  for i, axis in zip(range(1, 4), "xyz"):
    torque = np.abs(model.actuator_gear[i, 3:6]).max()
    inertia = body.inertia["xyz".index(axis)]
    print(f"max {axis} angular accel at |ctrl|=1: {torque / inertia:.2f} rad/s^2")

  from mujoco import mjx
  mjx.put_model(model)
  print("\nmjx.put_model: OK")


if __name__ == "__main__":
  main()
