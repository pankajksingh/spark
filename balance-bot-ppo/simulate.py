"""Shared by the notebook and measure.py: load a policy, run the robot, push it, film it."""
import io
import os
import sys
from functools import cache
from pathlib import Path

if sys.platform == "linux":
    os.environ.setdefault("MUJOCO_GL", "egl")  # draw without a window

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE / "third_party"))

import mujoco
import numpy as np
import torch
from balance_bot_env import BalanceBotEnv, DomainRandomConfig
from PIL import Image, ImageDraw

ROBOT = HERE / "third_party" / "robot" / "bala2-fire-simplified.xml"
REWARD = dict(
    pitch_penalty_coef=0.5,
    action_penalty_coef=0.01,
    position_penalty_coef=0.001,
    speed_penalty_coef=20.0,
    yaw_penalty_coef=0.1,
)
SENSING = dict(  # imperfect sensors and slow motors
    pitch_noise_std_dev=0.01,
    pitch_rate_noise_std_dev=0.01,
    wheel_vel_noise_std_dev=0.1,
    action_delay_steps=2,
    action_delay_random=True,
)
PHYSICS = dict(  # a different robot and floor in every episode
    mass_scale_range=(0.8, 1.2),
    friction_scale_range=(0.5, 1.5),
    motor_noise_scale=0.02,
    motor_gain_range=(0.6, 1.0),
)
PUSHES = dict(push_prob=0.005, push_force_max_n=0.3)

WORLDS = {
    "ideal": {},                          # phase 1 trains here
    "noisy": SENSING,                     # phase 2
    "realistic": SENSING | PHYSICS,       # used for testing: phase 3 without its random pushes
    "pushed": SENSING | PHYSICS | PUSHES,  # phase 3
}


def make_env(world="ideal", **changes):
    """One of the WORLDS, optionally with single settings changed."""
    settings = WORLDS[world] | changes
    return BalanceBotEnv(
        mjcf_path=ROBOT, domain_rand=DomainRandomConfig(**settings) if settings else None, **REWARD
    )


def load_policy(path):
    """The trained actor as a function: 4 sensor readings in, 2 motor commands out."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    w1, b1, w2, b2, w3, b3 = (
        saved[f"actor_mean.{layer}.{kind}"].numpy() for layer in (0, 2, 4) for kind in ("weight", "bias")
    )

    def act(obs):
        hidden = np.tanh(w2 @ np.tanh(w1 @ obs + b1) + b2)
        return np.clip(w3 @ hidden + b3, -1, 1)

    return act


def motors_off(obs):
    return np.zeros(2)


PUSH_SECONDS, PUSH_HEIGHT = 0.1, 0.04  # each push lasts 0.1 s, applied 4 cm above the axle


def attempt(act, world="ideal", seed=0, seconds=5.0, pushes=(), env=None, watch=None):
    """Run one attempt. pushes: (start in seconds, force in newtons; + is forward).

    Stops at a fall, unless `watch(env, step, force)` is given to film it."""
    env = env or make_env(world)
    obs, _ = env.reset(seed=seed)
    dt = env.model.opt.timestep
    windows = [(int(start / dt), int(start / dt) + round(PUSH_SECONDS / dt), f) for start, f in pushes]
    total = lean = effort = 0.0
    fell_at = None
    for step in range(int(seconds / dt)):
        force = sum(f for first, last, f in windows if first <= step < last)
        env.data.qfrc_applied[:] = 0
        if force:
            point = env.data.body("chassis").xpos + [0, 0, PUSH_HEIGHT]
            mujoco.mj_applyFT(
                env.model, env.data, np.array([force, 0.0, 0.0]), np.zeros(3),
                point, env._chassis_id, env.data.qfrc_applied,
            )
        action = act(obs) if fell_at is None else motors_off(obs)
        obs, reward, fell, _, _ = env.step(action)
        if fell_at is None:
            total += reward
            effort += np.abs(action).mean()
            steps = step + 1
            if fell:
                fell_at = steps * dt
            else:
                lean = max(lean, abs(float(np.degrees(obs[0]))))
        if watch:
            watch(env, step, force)
        elif fell:
            break
    return dict(
        up=fell_at is None, seconds=steps * dt, total=float(total), lean=lean,
        effort=float(effort / steps), drift_cm=float(100 * np.hypot(*env.data.qpos[:2])),
    )


@cache
def can_draw():
    """Drawing needs a graphics library (EGL on Linux), which some servers don't have."""
    try:
        mujoco.Renderer(make_env().model, height=8, width=8).close()
        return True
    except Exception:
        return False


def film(policies, world="ideal", seed=0, seconds=5.0, pushes=(), size=(320, 240)):
    """Film every policy in the same attempt, side by side. Returns (results, GIF bytes).

    The GIF is None on a computer that can't draw the robot. The results don't need drawing."""
    if not can_draw():
        return {name: attempt(act, world, seed, seconds, pushes) for name, act in policies.items()}, None
    every, shots, results = 12, {}, {}  # one picture per 60 ms, played back in real time
    for name, act in policies.items():
        env = make_env(world)
        renderer = mujoco.Renderer(env.model, height=size[1], width=size[0])
        camera = mujoco.MjvCamera()
        camera.distance, camera.azimuth, camera.elevation = 0.33, 65, -12
        frames, shown = [], [0, 0.0]

        def watch(env, step, force):
            if force:
                shown[:] = [step + 60, force]  # keep the arrow visible for 0.3 s
            if step % every:
                return
            body = env.data.xpos[env._chassis_id]
            camera.lookat[:] = [body[0], body[1], 0.03]
            renderer.update_scene(env.data, camera=camera)
            if step < shown[0]:
                scene, sign = renderer.scene, np.sign(shown[1])
                tip = np.array([body[0] - sign * 0.03, body[1], body[2] + PUSH_HEIGHT])
                tail = tip - [sign * (0.03 + 0.2 * abs(shown[1])), 0, 0]
                arrow = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(
                    arrow, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3),
                    np.zeros(9), np.array([1, 0.85, 0.1, 1], dtype=np.float32),
                )
                mujoco.mjv_connector(arrow, mujoco.mjtGeom.mjGEOM_ARROW, 0.004, tail, tip)
                scene.ngeom += 1
            frames.append(renderer.render().copy())

        results[name] = attempt(act, world, seed, seconds, pushes, env=env, watch=watch)
        renderer.close()
        shots[name] = frames

    pictures = []
    for row in zip(*shots.values()):
        picture = Image.fromarray(np.concatenate(row, axis=1))
        draw = ImageDraw.Draw(picture)
        for i, name in enumerate(shots):
            draw.text((i * size[0] + 10, 8), name, fill="white", font_size=18, stroke_width=2, stroke_fill="black")
        pictures.append(picture.quantize(64, dither=Image.Dither.NONE))
    gif = io.BytesIO()
    pictures[0].save(gif, "GIF", save_all=True, append_images=pictures[1:], duration=60, loop=0)
    return results, gif.getvalue()
