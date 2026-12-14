"""The gentle walk (duck_pilot.GENTLE: OpenMicroDuck's walk and stand policies) against this repository's walk policy,
both driven by the pilot in the simulator, with the hip pitch zeros right and 5 deg off (thighs further forward than
the duck believes), at every speed level.

    ~/.venvs/microduck_live/bin/python firmware/test_gentle.py

Prints per case: falls, the worst tilt, how far the leg goals move per 20 ms tick, and the distance covered."""
import os, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "app")]
import duck_pilot, engine, feetech, policy_net

J = duck_pilot.JOINTS
YAW = [J.index("left_hip_yaw"), J.index("right_hip_yaw")]
LO, HI = (np.array([feetech.RANGE[n][i] for n in J]) for i in (0, 1))
STEPS = [(3, {}, "stand"), (4, dict(y=1), "forward"), (2, {}, ""), (3, dict(y=-1), "back"), (2, {}, ""), (3, dict(x=1), "side"), (2, {}, ""),
         (4, dict(w=1), "turn"), (2, {}, "")]


def run(nets, gentle, level, off, seed):
    rng = np.random.default_rng(seed)
    duck = engine.Duck()
    duck.servos.set_lag(int(rng.integers(engine.DELAY_RANGE[0], engine.DELAY_RANGE[1] + 1)))
    duck.reset(yaw=float(rng.uniform(-0.035, 0.035)))
    d, s = duck.data, duck.servos
    pilot = duck_pilot.Pilot(nets, level=level, gentle=gentle)
    assert pilot.gentle == gentle
    res, prev, tilt, step = {}, None, 0.0, []
    for secs, what, tag in STEPS:
        pilot.drive(**what)
        p0, yaw0 = d.qpos[duck.free_qadr:duck.free_qadr + 2].copy(), None
        for _ in range(round(secs / duck_pilot.DT)):
            q = d.qpos[duck.free_qadr + 3:duck.free_qadr + 7]
            goal = pilot.tick(d.sensordata[duck.gyro_adr:duck.gyro_adr + 3].copy(), q.copy(),
                              d.qpos[s.qpos_idx] + d.qpos[duck.bl_qidx] - off, d.qvel[s.dof_idx] + d.qvel[duck.bl_didx])
            goal[YAW] = np.clip(goal[YAW], LO[YAW] - np.radians(4), HI[YAW] + np.radians(4))      # as duck_agent.Drive does
            if prev is not None and what:
                step.append(np.degrees(goal - prev)[duck_pilot.LEGS])
            prev = goal
            for _ in range(duck.decimation):
                s.command(goal + off)
                s.substep()
            tilt = max(tilt, pilot.tilt)
        if tag in ("forward", "back", "side"):
            res[tag] = float(np.linalg.norm(d.qpos[duck.free_qadr:duck.free_qadr + 2] - p0))
    return pilot.falls, tilt, float(np.sqrt((np.array(step) ** 2).mean())), res


if __name__ == "__main__":
    nets = policy_net.load(str(HERE / "policies.npz"))
    assert all(r in nets for r in duck_pilot.GENTLE), "the pack has no gentle pair: run policy_pack.py with OpenMicroDuck checked out beside this repository"
    off5 = np.zeros(14)
    off5[J.index("left_hip_pitch")], off5[J.index("right_hip_pitch")] = np.radians(-5), np.radians(5)
    print(f"{'policy':8s} {'hip pitch zeros':16s} level  falls/4  worst tilt  leg goal deg/tick   forward 4 s   back 3 s   side 3 s")
    for gentle in (False, True):
        for name, off in (("right", np.zeros(14)), ("5 deg off", off5)):
            for level in ((1, 3, 5) if not gentle else (1, 2, 3, 5)):
                R = [run(nets, gentle, level, off, seed) for seed in range(4)]
                m = lambda k: np.mean([r[3][k] for r in R])
                print(f"{'gentle' if gentle else 'fast':8s} {name:16s} {level:5d} {sum(r[0] for r in R):8d} {max(r[1] for r in R):10.0f} "
                      f"{np.mean([r[2] for r in R]):17.1f} {m('forward'):11.2f} m {m('back'):8.2f} m {m('side'):8.2f} m")
