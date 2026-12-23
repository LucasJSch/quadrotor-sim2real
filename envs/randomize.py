"""Model-level domain randomization for CrazyflieHover.

Brax calls `domain_randomize(model, rng=<one key per env>)` once at the start of
training. Each env slot gets its own model variant for the whole run.

Randomized physical parameters (uniform scale factors, ranges in RANGES):
  mass and inertia      : the same factor for both, so the inertia stays
                          consistent with a uniformly heavier or lighter airframe
  thrust gain           : thrust actuator gear (motor/propeller efficiency)
  moment gains          : per-axis moment actuator gear

Per-episode effects that are not model fields (action delay, wind, observation
noise) live in the env itself; see `CrazyflieHover` and `config.dr`.
"""

import jax
import jax.numpy as jp
from mujoco import mjx

RANGES = {
    "mass_scale": (0.9, 1.1),
    "thrust_scale": (0.9, 1.1),
    "moment_scale": (0.8, 1.2),
}

CF2_BODY_ID = 1  # body 0 is the world
THRUST_ACT = 0
MOMENT_ACTS = (1, 2, 3)


def scale_model(model: mjx.Model, mass_scale, thrust_scale, moment_scale) -> mjx.Model:
  """Return a copy of `model` with the Crazyflie's physical parameters scaled.

  `moment_scale` is a scalar or a length-3 array (x, y, z).
  """
  moment_scale = jp.broadcast_to(jp.asarray(moment_scale), (3,))
  body_mass = model.body_mass.at[CF2_BODY_ID].multiply(mass_scale)
  body_inertia = model.body_inertia.at[CF2_BODY_ID].multiply(mass_scale)
  gear = model.actuator_gear.at[THRUST_ACT].multiply(thrust_scale)
  for axis, act in enumerate(MOMENT_ACTS):
    gear = gear.at[act].multiply(moment_scale[axis])
  return model.tree_replace({
      "body_mass": body_mass,
      "body_inertia": body_inertia,
      "actuator_gear": gear,
  })


def domain_randomize(model: mjx.Model, rng: jax.Array):
  """Vectorized model randomization in the format Brax PPO expects."""

  @jax.vmap
  def sample(key):
    k_m, k_t, k_mo = jax.random.split(key, 3)
    mass = jax.random.uniform(k_m, (), minval=RANGES["mass_scale"][0],
                              maxval=RANGES["mass_scale"][1])
    thrust = jax.random.uniform(k_t, (), minval=RANGES["thrust_scale"][0],
                                maxval=RANGES["thrust_scale"][1])
    moment = jax.random.uniform(k_mo, (3,), minval=RANGES["moment_scale"][0],
                                maxval=RANGES["moment_scale"][1])
    m = scale_model(model, mass, thrust, moment)
    return m.body_mass, m.body_inertia, m.actuator_gear

  body_mass, body_inertia, actuator_gear = sample(rng)
  in_axes = jax.tree_util.tree_map(lambda x: None, model)
  in_axes = in_axes.tree_replace({
      "body_mass": 0,
      "body_inertia": 0,
      "actuator_gear": 0,
  })
  model_v = model.tree_replace({
      "body_mass": body_mass,
      "body_inertia": body_inertia,
      "actuator_gear": actuator_gear,
  })
  return model_v, in_axes
