"""CrazyflieHover: fly the Menagerie Crazyflie 2 to a target point and hold it.

Control interface (normalized action a in [-1, 1]^4, policy at 1/ctrl_dt Hz):
  a[0]   -> collective thrust = hover_thrust + a[0] * thrust_delta, clipped to the
            actuator range
  a[1:4] -> body moments about x, y, z (actuator ctrl in [-1, 1])

Observation (25 values; 22 with obs_integral=False):
  target - position (world, 3), linear velocity (world, 3), rotation matrix
  (body to world, 9), angular velocity (body, 3), previous action (4),
  integral of the measured position error (world, 3, normalized to [-1, 1])

  The integral term gives the policy what a PID controller's I-term gives it:
  a memory of persistent error. Without it a memoryless policy can only push
  back against a constant wind in proportion to the current offset, so it
  settles away from the target. The integral accumulates the *noisy* measured
  error (as a real controller would) and is clipped at integral_limit to stop
  windup.

Design notes:
  - The Menagerie moment actuators use gear 1e-5 N*m, which at the model's
    inertia gives under 0.5 rad/s^2 of angular acceleration: too little control
    authority to recover from disturbances. `moment_gear` overrides it (default
    1e-3 N*m, about 40 rad/s^2), closer to a real Crazyflie's differential thrust.
  - Contacts are disabled by default: episodes terminate below `min_height`
    anyway, and skipping mesh collision keeps MJX stepping cheap.
  - Fluid forces are disabled (density = viscosity = 0) so the dynamics stay
    simple and identifiable; wind is added explicitly as an external force.

Domain randomization (config.dr.enabled):
  - Model parameters (mass, inertia, thrust and moment gains) are randomized by
    envs/randomize.py through Brax's randomization_fn.
  - Per episode, in this env: action delay of 0..dr.max_delay_steps control
    steps, a constant wind force plus per-step gusts, and Gaussian observation
    noise. Each is stored in state.info, so evaluation can set exact values.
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
      # Size of the action-delay ring buffer: the largest delay (in control
      # steps) that evaluation can apply, independent of the training range.
      delay_buffer=8,
      obs_integral=True,
      integral_limit=0.5,  # m*s, anti-windup clip per axis
      dr=config_dict.create(
          enabled=False,
          max_delay_steps=3,  # 0..30 ms at 100 Hz
          wind_max=0.04,  # N, ~15% of weight, mostly horizontal
          gust_std=0.005,  # N, per-step gust noise
          obs_noise=config_dict.create(
              pos=0.005,  # m
              lin_vel=0.02,  # m/s
              rot=0.01,  # rotation-matrix entries
              ang_vel=0.05,  # rad/s
          ),
      ),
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
    self._body_id = mj_model.body("cf2").id
    noise = self._config.dr.obs_noise
    self._obs_noise_std = jp.concatenate([
        jp.full(3, noise.pos), jp.full(3, noise.lin_vel), jp.full(9, noise.rot),
        jp.full(3, noise.ang_vel), jp.zeros(4),
    ])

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
    rng, k_tgt, k_pos, k_att, k_lv, k_av, k_dr, k_obs = jax.random.split(rng, 8)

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
        "act_buffer": jp.zeros((cfg.delay_buffer, 4)),
        "int_err": jp.zeros(3),
        **self._sample_dr(k_dr),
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
    obs, _ = self._get_obs(data, info, k_obs, integrate=False)
    return mjx_env.State(data, obs, jp.zeros(()), jp.zeros(()), metrics, info)

  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
    cfg = self._config
    info = state.info
    rng, k_gust, k_obs = jax.random.split(info["rng"], 3)
    action = jp.clip(action, -1.0, 1.0)

    # Action delay: the actuators see the command from `delay` steps ago.
    buffer = jp.roll(info["act_buffer"], 1, axis=0).at[0].set(action)
    applied = buffer[info["delay"]]
    thrust = jp.clip(
        self._hover_thrust + applied[0] * cfg.thrust_delta, *self._thrust_range
    )
    ctrl = jp.concatenate([thrust[None], applied[1:]])

    # Wind: constant per episode plus per-step gusts, applied at the body CoM.
    force = info["wind"] + info["gust_std"] * jax.random.normal(k_gust, (3,))
    data = state.data.replace(
        xfrc_applied=state.data.xfrc_applied.at[self._body_id, :3].set(force)
    )
    data = mjx_env.step(self.mjx_model, data, ctrl, self.n_substeps)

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

    info = {**info, "rng": rng, "last_act": action, "act_buffer": buffer}
    metrics = {
        **state.metrics,
        **terms,
        "distance": dist,
        "terminated/tilt": tilt.astype(jp.float32),
        "terminated/floor": floor.astype(jp.float32),
        "terminated/distance": far.astype(jp.float32),
    }
    obs, int_err = self._get_obs(data, info, k_obs, integrate=True)
    info = {**info, "int_err": int_err}
    reward = jp.where(bad, 0.0, reward)
    return state.replace(data=data, obs=obs, reward=reward, done=done,
                         metrics=metrics, info=info)

  # --- helpers --------------------------------------------------------------

  def _sample_dr(self, rng: jax.Array) -> Dict[str, jax.Array]:
    """Per-episode randomization; all zeros when DR is disabled."""
    dr = self._config.dr
    on = 1.0 if dr.enabled else 0.0
    k_delay, k_dir, k_mag, k_vert = jax.random.split(rng, 4)
    delay = jax.random.randint(k_delay, (), 0, dr.max_delay_steps + 1)
    heading = jax.random.uniform(k_dir, (), minval=-jp.pi, maxval=jp.pi)
    magnitude = jax.random.uniform(k_mag, (), maxval=dr.wind_max)
    vertical = jax.random.uniform(k_vert, (), minval=-0.25, maxval=0.25)
    wind = magnitude * jp.array([jp.cos(heading), jp.sin(heading), vertical])
    return {
        "delay": (delay * int(on)).astype(jp.int32),
        "wind": wind * on,
        "gust_std": jp.asarray(dr.gust_std * on),
        "obs_noise": jp.asarray(on),
    }

  def _get_obs(self, data: mjx.Data, info: Dict[str, Any], rng: jax.Array,
               integrate: bool):
    """Returns (observation, updated position-error integral)."""
    cfg = self._config
    rot = _quat_to_mat(data.qpos[3:7])
    obs = jp.concatenate([
        info["target"] - data.qpos[:3],
        data.qvel[:3],
        rot.ravel(),
        data.qvel[3:6],
        info["last_act"],
    ])
    noise = self._obs_noise_std * jax.random.normal(rng, obs.shape)
    obs = jp.nan_to_num(obs + info["obs_noise"] * noise)
    int_err = info["int_err"]
    if integrate:
      int_err = jp.clip(int_err + obs[:3] * self.dt,
                        -cfg.integral_limit, cfg.integral_limit)
    if cfg.obs_integral:
      obs = jp.concatenate([obs, int_err / cfg.integral_limit])
    return obs, int_err
