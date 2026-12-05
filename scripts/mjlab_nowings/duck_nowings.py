"""mjlab walking tasks for the plain Microduck replica: no prop pods ("wings"), Feetech HD1910 servos.

The flying_duck project trains its walking policies in mjlab (pollen-robotics/microduck_rl) on the *folded
Flying Duck*: the Microduck with two prop pods welded to its flanks, 1.00 kg. Its Velocity tasks also keep the
stock Dynamixel XL330 servo model; only its WalkFly task has the HD1910. This module registers the walking task
for the robot that is actually on the bench: the stock Microduck body, HD1910 servos, nothing on the flanks.

    Mjlab-Velocity-{Flat,Rough}-MicroDuck-HD1910             # stock model
    Mjlab-Velocity-{Flat,Rough}-Backlash-MicroDuck-HD1910    # +-1 deg gear play per servo, encoder behind it

What is taken from where:
  task (rewards, commands, DR, curricula, PPO)  microduck_rl's Velocity recipe, untouched. flying_duck narrows the
                                                linear tracking std for its heavier robot; not done here.
  robot model                                   microduck_rl's robot_walk[_backlash].xml, +3 g at each of the 15
                                                servo housings (HD1910 21 g vs XL330 18 g): flying_duck's
                                                `_hd1910_masses`
  servos                                        flying_duck's HD1910 settings (`walkfly._HD1910`): LuwuDynamics'
                                                1910 BAM M6 fit, kp_fw 5, 7.4-8.0 V with sag, 3-6 steps of delay

Observation and action layout are the stock ones (61 / 14), so the exported ONNX is a drop-in for the duck.
Run through scripts/train_walk_nowings.sh, which puts flying_duck's environment and sources on the path.
"""
from dataclasses import dataclass, replace

import mjlab  # noqa: F401  (loads the task plugins: mjlab_microduck and flying_duck register theirs first)
from mjlab.tasks.registry import register_mjlab_task
from mjlab_microduck.actuator.friction_dr_bam import BacklashEncoderBamActuator
from mjlab_microduck.robot import microduck_constants as mc
from mjlab_microduck.tasks.backlash import make_backlash_variant
from mjlab_microduck.tasks.microduck_velocity_env_cfg import MicroduckRlCfg, make_microduck_velocity_env_cfg

from flying_duck import walkfly
from flying_duck.tasks import MicroduckOnPolicyRunner

_SERVOS = dict(walkfly._HD1910, target_names_expr=(r"^(?!passive_).*",))      # all 14: there are no pod joints here


class HD1910BacklashActuator(walkfly.SmoothedTargetBamActuator, BacklashEncoderBamActuator):
    """The HD1910 (Feetech control law, whose smoothed target flying_duck initialises) with its position loop
    closed on the encoder reading through the backlash hinge, as microduck_rl's backlash tasks do it."""


@dataclass(kw_only=True)
class HD1910BacklashActuatorCfg(walkfly.SmoothedTargetBamActuatorCfg):
    def build(self, entity, target_ids, target_names) -> HD1910BacklashActuator:
        return HD1910BacklashActuator(self, entity, target_ids, target_names)


# spec_fns must be module-level functions (env cfgs are pickled; an MjSpec is not)
def walk_spec():
    spec = mc.get_walk_spec()
    walkfly._hd1910_masses(spec)
    return spec


def walk_backlash_spec():
    spec = mc.get_walk_backlash_spec()
    walkfly._hd1910_masses(spec)
    return spec


def _robot(base, spec_fn, actuator):
    return replace(base, spec_fn=spec_fn, articulation=replace(base.articulation, actuators=(actuator,)))


ROBOT_CFG = _robot(mc.MICRODUCK_WALK_ROBOT_CFG, walk_spec, walkfly.SmoothedTargetBamActuatorCfg(**_SERVOS))
BACKLASH_ROBOT_CFG = _robot(mc.MICRODUCK_WALK_BACKLASH_ROBOT_CFG, walk_backlash_spec, HD1910BacklashActuatorCfg(**_SERVOS))


def velocity(play=False, rough=False, backlash=False):
    cfg = make_microduck_velocity_env_cfg(play=play, rough=rough)
    if backlash:
        return make_backlash_variant(cfg, BACKLASH_ROBOT_CFG)
    cfg.scene.entities = {**cfg.scene.entities, "robot": ROBOT_CFG}
    return cfg


TASK_IDS = []
for _terrain in ("Flat", "Rough"):
    for _bl in (False, True):
        _id = f"Mjlab-Velocity-{_terrain}{'-Backlash' if _bl else ''}-MicroDuck-HD1910"
        register_mjlab_task(
            task_id=_id,
            env_cfg=velocity(rough=_terrain == "Rough", backlash=_bl),
            play_env_cfg=velocity(play=True, rough=_terrain == "Rough", backlash=_bl),
            rl_cfg=MicroduckRlCfg,
            runner_cls=MicroduckOnPolicyRunner,
        )
        TASK_IDS.append(_id)
