"""CrazyflieHover: fly the Menagerie Crazyflie 2 to a target point and hold it.

Control interface (normalized action a in [-1, 1]^4, policy at 1/ctrl_dt Hz):
  a[0]   -> collective thrust = hover_thrust + a[0] * thrust_delta, clipped to the
            actuator range
  a[1:4] -> body moments about x, y, z (actuator ctrl in [-1, 1])

Observation (22 values):
  target - position (world, 3), linear velocity (world, 3), rotation matrix
  (body to world, 9), angular velocity (body, 3), previous action (4)

Design notes:
  - The Menagerie moment actuators use gear 1e-5 N*m, which at the model's
    inertia gives under 0.5 rad/s^2 of angular acceleration: too little control
    authority to recover from disturbances. `moment_gear` overrides it (default
    1e-3 N*m, about 40 rad/s^2), closer to a real Crazyflie's differential thrust.
  - Contacts are disabled by default: episodes terminate below `min_height`
    anyway, and skipping mesh collision keeps MJX stepping cheap.
  - Fluid forces are disabled (density = viscosity = 0) so the dynamics stay
    simple and identifiable; wind and drag get added explicitly in Step 4.
"""

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
from ml_collections import config_dict
import mujoco
from mujoco import mjx
from mujoco_playground._src import mjx_env

from envs.assets import CF2_SCENE, require


def default_config() -> config_dict.ConfigDict:
  return config_dict.create(
      ctrl_dt=0.01,
      sim_dt=0.002,
      episode_length=500,
      impl="jax",
      contacts=False,
      fluid=False,
      moment_gear=1e-3,
      thrust_delta=0.08,  # N, max deviation from hover thrust
      # Target sampling box (world frame, m).
      target_low=[-1.0, -1.0, 0.5],
      target_high=[1.0, 1.0, 1.5],
      # Initial-state perturbations around the target.
      init_pos_range=0.5,  # m, uniform per axis
      init_tilt=0.3,  # rad, uniform roll/pitch
      init_lin_vel_std=0.2,  # m/s
      init_ang_vel_std=0.5,  # rad/s
      # Termination.
      max_tilt_cos=0.5,  # terminate when body z axis is >60 deg from vertical
      min_height=0.03,
      max_distance=2.0,
      reward=config_dict.create(
          pos_scale=0.3,  # m, length scale of exp(-dist / scale)
          upright=0.2,
          ang_vel=0.01,
          action_rate=0.05,
      ),
  )


def _quat_to_mat(q: jax.Array) -> jax.Array:
  w, x, y, z = q
  return jp.array([
      [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
  ])


def _small_tilt_quat(roll: jax.Array, pitch: jax.Array, yaw: jax.Array) -> jax.Array:
  cr, sr = jp.cos(roll / 2), jp.sin(roll / 2)
  cp, sp = jp.cos(pitch / 2), jp.sin(pitch / 2)
  cy, sy = jp.cos(yaw / 2), jp.sin(yaw / 2)
  return jp.array([
      cr * cp * cy + sr * sp * sy,
      sr * cp * cy - cr * sp * sy,
      cr * sp * cy + sr * cp * sy,
      cr * cp * sy - sr * sp * cy,
  ])


class CrazyflieHover(mjx_env.MjxEnv):
  """Reach and hold a random target position."""

  def __init__(
      self,
      config: config_dict.ConfigDict = default_config(),
      config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
  ):
    super().__init__(config, config_overrides=config_overrides)
    self._xml_path = require(CF2_SCENE).as_posix()
    mj_model = mujoco.MjModel.from_xml_path(self._xml_path)
    mj_model.opt.timestep = self.sim_dt
    if not self._config.contacts:
      mj_model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    if not self._config.fluid:
      mj_model.opt.density = 0.0
      mj_model.opt.viscosity = 0.0
    for i in range(1, 4):
      gear = mj_model.actuator_gear[i, 3:6]
      mj_model.actuator_gear[i, 3:6] = jp.sign(gear) * self._config.moment_gear

    self._mj_model = mj_model
    self._mjx_model = mjx.put_model(mj_model, impl=self._config.impl)

    self._mass = float(mj_model.body("cf2").mass[0])
    self._hover_thrust = self._mass * float(-mj_model.opt.gravity[2])
    self._thrust_range = jp.array(mj_model.actuator_ctrlrange[0])
    self._target_low = jp.array(self._config.target_low)
    self._target_high = jp.array(self._config.target_high)

  # --- Playground interface -------------------------------------------------

  @property
  def xml_path(self) -> str:
    return self._xml_path

  @property
  def action_size(self) -> int:
    return 4

  @property
  def mj_model(self) -> mujoco.MjModel:
    return self._mj_model

  @property
  def mjx_model(self) -> mjx.Model:
    return self._mjx_model

  @property
  def hover_thrust(self) -> float:
    return self._hover_thrust

  def reset(self, rng: jax.Array) -> mjx_env.State:
    cfg = self._config
    rng, k_tgt, k_pos, k_att, k_lv, k_av = jax.random.split(rng, 6)

    target = jax.random.uniform(
        k_tgt, (3,), minval=self._target_low, maxval=self._target_high
    )
    pos = target + jax.random.uniform(
        k_pos, (3,), minval=-cfg.init_pos_range, maxval=cfg.init_pos_range
    )
    pos = pos.at[2].set(jp.maximum(pos[2], 0.2))
    rpy = jax.random.uniform(
        k_att, (3,), minval=jp.array([-cfg.init_tilt, -cfg.init_tilt, -jp.pi]),
        maxval=jp.array([cfg.init_tilt, cfg.init_tilt, jp.pi]),
    )
    quat = _small_tilt_quat(*rpy)
    qpos = jp.concatenate([pos, quat])
    qvel = jp.concatenate([
        cfg.init_lin_vel_std * jax.random.normal(k_lv, (3,)),
        cfg.init_ang_vel_std * jax.random.normal(k_av, (3,)),
    ])

    # mjx.make_data directly: mujoco_playground 0.1.0's make_data helper passes
    # `nconmax`, which newer MJX versions renamed.
    data = mjx.make_data(self.mj_model, impl=self.mjx_model.impl.value)
    data = data.replace(qpos=qpos, qvel=qvel)
    data = mjx.forward(self.mjx_model, data)

    info = {
        "rng": rng,
        "target": target,
        "last_act": jp.zeros(4),
    }
    metrics = {
        "distance": jp.zeros(()),
        "reward/position": jp.zeros(()),
        "reward/upright": jp.zeros(()),
        "reward/ang_vel": jp.zeros(()),
        "reward/action_rate": jp.zeros(()),
        "terminated/tilt": jp.zeros(()),
        "terminated/floor": jp.zeros(()),
        "terminated/distance": jp.zeros(()),
    }
    obs = self._get_obs(data, info)
    return mjx_env.State(data, obs, jp.zeros(()), jp.zeros(()), metrics, info)

  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
    cfg = self._config
    action = jp.clip(action, -1.0, 1.0)
    thrust = jp.clip(
        self._hover_thrust + action[0] * cfg.thrust_delta, *self._thrust_range
    )
    ctrl = jp.concatenate([thrust[None], action[1:]])
    data = mjx_env.step(self.mjx_model, state.data, ctrl, self.n_substeps)

    pos = data.qpos[:3]
    rot = _quat_to_mat(data.qpos[3:7])
    ang_vel = data.qvel[3:6]
    dist = jp.linalg.norm(state.info["target"] - pos)
    up = rot[2, 2]

    terms = {
        "reward/position": jp.exp(-dist / cfg.reward.pos_scale),
        "reward/upright": cfg.reward.upright * (up + 1.0) / 2.0,
        "reward/ang_vel": -cfg.reward.ang_vel * jp.linalg.norm(ang_vel),
        "reward/action_rate": -cfg.reward.action_rate
        * jp.sum(jp.square(action - state.info["last_act"])),
    }
    reward = sum(terms.values())

    tilt = up < cfg.max_tilt_cos
    floor = pos[2] < cfg.min_height
    far = dist > cfg.max_distance
    bad = jp.isnan(data.qpos).any() | jp.isnan(data.qvel).any()
    done = (tilt | floor | far | bad).astype(jp.float32)

    info = {**state.info, "last_act": action}
    metrics = {
        **state.metrics,
        **terms,
        "distance": dist,
        "terminated/tilt": tilt.astype(jp.float32),
        "terminated/floor": floor.astype(jp.float32),
        "terminated/distance": far.astype(jp.float32),
    }
    obs = self._get_obs(data, info)
    reward = jp.where(bad, 0.0, reward)
    return state.replace(data=data, obs=obs, reward=reward, done=done,
                         metrics=metrics, info=info)

  # --- helpers --------------------------------------------------------------

  def _get_obs(self, data: mjx.Data, info: Dict[str, Any]) -> jax.Array:
    rot = _quat_to_mat(data.qpos[3:7])
    obs = jp.concatenate([
        info["target"] - data.qpos[:3],
        data.qvel[:3],
        rot.ravel(),
        data.qvel[3:6],
        info["last_act"],
    ])
    return jp.nan_to_num(obs)
