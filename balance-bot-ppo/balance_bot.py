# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "marimo==0.26.1",
#     "matplotlib==3.11.2",
#     "mujoco==3.7.0",
#     "gymnasium==1.2.3",
#     "numpy==2.4.6",
#     "torch==2.11.0",
#     "tensorboard==2.20.0",
#     "tensorboardX==2.6.5",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Three robots that stand perfectly still, and the one you should trust

    A small two-wheeled robot falls over in about half a second. We train a tiny
    neural network to keep it upright, using **PPO**, a popular reinforcement
    learning method. Everything happens in simulation, on an ordinary CPU.

    The story has three parts:

    1. **The robot:** what it senses, what it controls, and how it is scored.
    2. **Training:** three phases, each in a less perfect world than the last.
    3. **Testing:** is a robot that stands still also hard to knock over?

    **How to run.** The notebook opens with the saved results of our run, so you can
    explore everything without training. If cells stay empty, choose **Run all**. To
    train your own robot, choose **full** in section 4 and press the **Train** buttons in
    order: each phase starts from the one before. Each took us 5 to 6 minutes on a small
    desktop computer without a graphics card.

    ## What comes from Shawn Hymel, and what we added

    This tutorial builds on Shawn Hymel's
    [Reinforcement Learning for Robotics](https://github.com/ShawnHymel/make-reinforcement-learning-for-robotics)
    (Apache-2.0), whose PPO code is adapted from
    [CleanRL](https://github.com/vwxyzjn/cleanrl) (MIT). Their files are in
    `third_party/`, unchanged.

    **The same:** the robot, its sensors and motors, the reward, the PPO code and
    settings, and the three training phases.

    | Different | Shawn's notebook | This notebook |
    |:---|:---|:---|
    | **Where it runs** | Google Colab | [marimo](https://marimo.io): in your browser with molab, or on your own computer |
    | **Setup** | `pip install` in the notebook | [uv](https://docs.astral.sh/uv/), with a lock file that fixes every version |
    | **Training** | Run the cells in order | A button and a progress bar for each phase, plus a quick mode |
    | **Push test** | None | Push the robot yourself, and compare the three phases side by side |
    | **Full test** | One filmed attempt after each phase | Many attempts per policy, in a perfect and a realistic world |
    | **Explore** | | A reward calculator, and saved results to browse without training |
    | **Real robot** | Exports the policy to an M5Stack Bala2-Fire | Left out: simulation only |
    """)


@app.cell
def _():
    import json
    import os
    import shutil
    import subprocess
    import sys
    from contextlib import chdir

    import gymnasium as gym
    import matplotlib.pyplot as plt
    import numpy as np
    import torch

    return chdir, gym, json, np, os, plt, shutil, subprocess, sys, torch


@app.cell
def _(mo, sys):
    # simulate.py runs, pushes and films the robot; it also makes third_party/ importable
    if str(mo.notebook_dir()) not in sys.path:
        sys.path.insert(0, str(mo.notebook_dir()))

    from simulate import REWARD, attempt, film, load_policy, make_env, motors_off
    from ppo_trainer import Agent, PPOConfig, train
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator



    def show_film(gif, **size):
        if gif is None:
            return mo.callout(
                "This server can't draw the robot. To see the films, run the notebook on your own computer.",
                kind="info",
            )
        return mo.image(gif, **size)

    return (
        Agent,
        EventAccumulator,
        PPOConfig,
        REWARD,
        attempt,
        film,
        load_policy,
        make_env,
        motors_off,
        show_film,
        train,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Part 1: The robot

    ## 1. Falling over

    The robot has two wheels, each with its own motor. Its weight sits above the
    axle, like a broom balanced on your hand, so any lean grows unless something
    corrects it. Every attempt starts with a tiny random nudge, forward or backward.

    Here are three attempts with the motors off:
    """)


@app.cell
def _(attempt, film, mo, motors_off, show_film):
    _, _gif = film({"motors off": motors_off}, seed=0, seconds=1.5)
    _, _gif2 = film({"motors off": motors_off}, seed=2, seconds=1.5)
    _, _gif3 = film({"motors off": motors_off}, seed=3, seconds=1.5)
    _falls = [attempt(motors_off, seed=s)["seconds"] for s in range(20)]
    mo.vstack(
        [
            mo.hstack([show_film(g, width=230) for g in (_gif, _gif2, _gif3)], justify="start"),
            mo.md(
                f"Over 20 attempts, it passes 30°, which counts as a fall, after "
                f"**{sum(_falls) / 20:.2f} seconds** on average."
            ),
        ]
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. What the policy sees and does

    The **policy** is the neural network that drives the robot. 200 times a second it
    reads 4 numbers and answers with 2:

    | In | From |
    |:---|:---|
    | Pitch: how far it leans | accelerometer and gyroscope, combined |
    | Pitch rate: how fast the lean changes | gyroscope |
    | Left and right wheel speed | wheel encoders |

    | Out | Meaning |
    |:---|:---|
    | Left and right motor command | from -1 (full reverse) to 1 (full forward) |

    It is small: two hidden layers of 32 neurons. It has no memory, so the two rates
    matter. Leaning 5° while falling needs a different answer than leaning 5° while
    recovering.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The reward

    Nobody tells the robot *how* to balance. It only gets a score at every step:

    ```text
    reward = 1                                            for staying up
           - 0.5   · pitch²                               leaning
           - 0.01  · (left_motor² + right_motor²)         using the motors
           - 0.001 · distance_from_start²                 wandering off
           - 20    · robot_speed²                         moving
           - 0.1   · |yaw_rate|                           turning on the spot
    ```

    Pitch is in radians, distance in meters, speed in meters per second, and yaw rate in
    radians per second. The motor commands go from -1 to 1.

    An attempt ends after a fall, or after 10,000 steps
    (50 seconds), so 10,000 is the best possible total. Falling early gives up all the
    points that were still to come.

    **Try it.** Which costs more, leaning or moving?
    """)


@app.cell
def _(mo):
    lean_slider = mo.ui.slider(0, 30, value=5, label="Pitch (degrees)", show_value=True)
    speed_slider = mo.ui.slider(0, 30, value=10, label="Robot speed (cm/s)", show_value=True)
    yaw_slider = mo.ui.slider(0, 5, step=0.1, value=0.1, label="Yaw rate (rad/s)", show_value=True)
    motor_slider = mo.ui.slider(0, 1, step=0.05, value=0.2, label="Motor command (both wheels)", show_value=True)
    mo.vstack([lean_slider, speed_slider, yaw_slider, motor_slider])
    return lean_slider, motor_slider, speed_slider, yaw_slider


@app.cell
def _(REWARD, lean_slider, mo, motor_slider, np, speed_slider, yaw_slider):
    _costs = {
        "lean": REWARD["pitch_penalty_coef"] * np.radians(lean_slider.value) ** 2,
        "speed": REWARD["speed_penalty_coef"] * (speed_slider.value / 100) ** 2,
        "yaw": REWARD["yaw_penalty_coef"] * yaw_slider.value,
        "motors": REWARD["action_penalty_coef"] * 2 * motor_slider.value**2,
    }
    mo.md(
        f"Reward for this step: **{1 - sum(_costs.values()):.3f}** = 1"
        + "".join(f" - {cost:.4f} ({name})" for name, cost in _costs.items())
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Part 2: Training

    ## 4. How PPO learns

    PPO repeats two steps:

    1. **Collect.** 8 simulated robots run for 2,048 steps each. The policy adds some
       randomness to its commands, so the robots try slightly different things.
    2. **Learn.** A second network, the **critic**, predicts how many points each
       moment should lead to. Commands that turned out better than it predicted become
       more likely, and those that turned out worse become less likely. The 16,384
       steps are used for 320 small updates, then thrown away.

    The policy that collected the data is soon out of date, so PPO stops a step from
    pulling the policy any further once it has changed the chance of that command by
    about 20%. This limit is called **clipping**.

    Choose what to look at. **Full** is the real training. **Quick** is a smoke test of
    under a minute per phase, to check that everything works: the robot will still fall.
    """)


@app.cell
def _(mo):
    _here = mo.notebook_dir()
    _options = {
        "full: train it yourself": "outputs/full",
        "quick: train it yourself (smoke test)": "outputs/quick",
    }
    if (_here / "results" / "policies" / "phase-3.pt").exists():
        _options = {"saved: the results of our run": "results"} | _options
    mode = mo.ui.radio(options=_options, value=next(iter(_options)), label="Run")
    mode
    return (mode,)


@app.cell
def _(mo, mode):
    run_dir = mo.notebook_dir() / mode.value
    can_train = mode.value != "results"
    quick = mode.value.endswith("quick")
    mo.md(
        "Showing our saved results. To train, choose **full** or **quick** above."
        if not can_train
        else f"Training will save to `{mode.value}/`. To follow it live, run this in a terminal "
        f"and open <http://localhost:6006>:\n\n"
        f"```bash\nuv run tensorboard --logdir {mode.value}/runs\n```"
    )
    return can_train, quick, run_dir


@app.cell
def _(PPOConfig, quick):
    def settings(phase):
        """Shawn Hymel's PPO settings. Only the quick mode's length is ours."""
        iterations = 5 if quick else 300_000 // 2048
        return PPOConfig(
            exp_name=f"balance-bot-phase-{phase}",
            env_id="BalanceBot-v0",
            seed=42,
            num_envs=8,
            num_steps=2048,
            total_timesteps=8 * (2048 * iterations if quick else 300_000),
            num_minibatches=32,
            update_epochs=10,
            learning_rate=3e-4,
            anneal_lr=True,
            gamma=0.99,
            gae_lambda=0.95,
            clip_coef=0.2,
            value_clip=1.0,
            ent_coef=0.0,
            vf_coef=0.5,
            max_grad_norm=0.5,
            actor_hidden_layers=2,
            actor_hidden_size=32,
            critic_hidden_layers=2,
            critic_hidden_size=32,
            checkpoint_interval=5 if quick else 50,
            save_model=True,
            timestep=0.0,
        )

    return (settings,)


@app.cell
def _(
    Agent,
    EventAccumulator,
    chdir,
    gym,
    json,
    make_env,
    mo,
    os,
    run_dir,
    settings,
    shutil,
    torch,
    train,
):
    class WatchedEnvs(gym.vector.SyncVectorEnv):
        """The 8 robots, plus a progress report every 256 steps."""

        def __init__(self, make_fns, report):
            super().__init__(make_fns)
            self.report, self.count, self.recent = report, 0, []

        def step(self, actions):
            out = super().step(actions)
            self.count += 1
            if "episode" in out[4]:
                done = out[4]["_episode"]
                self.recent = (self.recent + list(out[4]["episode"]["l"][done]))[-10:]
            if self.count % 256 == 0:
                self.report(self.recent)
            return out


    def train_phase(phase, world):
        """Train one phase, starting from the one before. Saves the policy and its history."""
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        for folder in ("policies", "training"):
            (run_dir / folder).mkdir(parents=True, exist_ok=True)
        config = settings(phase)
        total = config.total_timesteps // (config.num_envs * config.num_steps) * config.num_steps

        with mo.status.progress_bar(total=total, title=f"Training phase {phase}") as bar:

            def report(recent):
                seconds = sum(recent) / len(recent) * 0.005 if recent else 0
                bar.update(256, subtitle=f"The last 10 attempts lasted {seconds:.1f} s on average")

            envs = WatchedEnvs(
                [lambda: gym.wrappers.RecordEpisodeStatistics(make_env(world))] * config.num_envs, report
            )
            agent = None
            if phase > 1:
                agent = Agent(envs, config)
                before = run_dir / "policies" / f"phase-{phase - 1}.pt"
                agent.load_state_dict(torch.load(before, map_location="cpu", weights_only=True))
            with chdir(run_dir):  # the trainer writes to runs/ in the current folder
                result = train(config, envs=envs, agent=agent)
                best = (result.best_model_path or result.final_model_path).resolve()
                log = result.checkpoint_dir.resolve()
            envs.close()

        events = EventAccumulator(str(log), size_guidance={"scalars": 0})
        events.Reload()
        history = [
            [length.step, round(length.value), round(score.value, 2)]
            for length, score in zip(
                events.Scalars("charts/episodic_length"), events.Scalars("charts/episodic_return")
            )
        ]
        (run_dir / "training" / f"phase-{phase}.json").write_text(json.dumps(history))
        shutil.copy(best, run_dir / "policies" / f"phase-{phase}.pt")

    return (train_phase,)


@app.cell
def _(can_train, json, load_policy, mo, run_dir, train_phase):
    def get_phase(phase, world, button):
        """Train if the button was pressed, otherwise load. Stops the cell if there is nothing yet."""
        policy = run_dir / "policies" / f"phase-{phase}.pt"
        before = run_dir / "policies" / f"phase-{phase - 1}.pt"
        if button.value:
            mo.stop(
                not can_train,
                mo.callout("To train, choose **full** or **quick** in section 4.", kind="warn"),
            )
            mo.stop(
                phase > 1 and not before.exists(),
                mo.callout(f"Train phase {phase - 1} first: this phase starts from it.", kind="warn"),
            )
            train_phase(phase, world)
        mo.stop(
            not policy.exists(),
            mo.md(f"No phase {phase} policy yet. Press **Train phase {phase}** to start."),
        )
        note = mo.md(f"Using the phase {phase} policy in `{policy.relative_to(mo.notebook_dir())}`.")
        if can_train and phase > 1 and before.stat().st_mtime > policy.stat().st_mtime:
            note = mo.callout(
                f"Phase {phase - 1} was retrained after this. Train phase {phase} again to match.", kind="warn"
            )
        history = json.loads((run_dir / "training" / f"phase-{phase}.json").read_text())
        return {"act": load_policy(policy), "history": history}, note

    return (get_phase,)


@app.cell
def _(np, plt):
    def plot_training(phase, history):
        """Every attempt during training: how long it lasted, and its score."""
        steps, lengths, scores = np.array(history).T
        fig, axes = plt.subplots(1, 2, figsize=(9, 3), sharex=True)
        for ax, values, label in zip(axes, (lengths * 0.005, scores), ("seconds upright", "total reward")):
            ax.plot(steps / 1e6, values, ".", markersize=3, alpha=0.5)
            ax.set(xlabel="training steps (millions)", ylabel=label)
            ax.grid(alpha=0.3)
        fig.suptitle(f"Phase {phase}: each dot is one attempt")
        fig.tight_layout()
        return fig

    return (plot_training,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Phase 1: a perfect world

    The sensors are exact, the motors respond at once, and nothing touches the robot.
    The network starts out random.
    """)


@app.cell
def _(mo):
    train1_button = mo.ui.run_button(label="Train phase 1")
    train1_button
    return (train1_button,)


@app.cell
def _(get_phase, train1_button):
    phase1, _note = get_phase(1, "ideal", train1_button)
    _note
    return (phase1,)


@app.cell
def _(phase1, plot_training):
    plot_training(1, phase1["history"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A trained robot standing still looks like a photo, so we give it three light shoves:
    forward, backward, forward. The arrow shows each one. The robot on the left has its
    motors off.
    """)


@app.cell
def _(film, motors_off, phase1, show_film):
    _, _gif = film(
        {"motors off": motors_off, "phase 1": phase1["act"]},
        seconds=6,
        pushes=[(1.5, 0.08), (3.0, -0.08), (4.5, 0.08)],
    )
    show_film(_gif)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In our run, phase 1 stands for the full 50 seconds every time we test it. Yet the
    second shove knocks it over. Standing still and being hard to knock over are
    different skills, and only the first one earns points here.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Phase 2: imperfect senses

    Real sensors are noisy and real motors take a moment to respond. Phase 2 continues
    from the phase 1 policy and adds:

    - **Noise** on every sensor reading. For the lean it is typically about 0.6°.
    - **Delay:** each command arrives 0, 5 or 10 milliseconds late.

    Training in a varied, imperfect simulation is called **domain randomization**. The
    hope is that a policy that copes with many simulated worlds also copes with the real
    one.
    """)


@app.cell
def _(mo):
    train2_button = mo.ui.run_button(label="Train phase 2")
    train2_button
    return (train2_button,)


@app.cell
def _(get_phase, phase1, train2_button):
    phase1  # wait for phase 1
    phase2, _note = get_phase(2, "noisy", train2_button)
    _note
    return (phase2,)


@app.cell
def _(phase2, plot_training):
    plot_training(2, phase2["history"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In our run this was a bumpy ride. The phase 1 policy coped with the noise from the
    start, but later updates made it worse several times, and about half the attempts
    near the end still fell. That is common in reinforcement learning. The trainer saves
    a copy of the policy twice along the way, and we keep the better of those two
    instead of the last one.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Phase 3: an imperfect world

    Phase 3 keeps the noise and delay, and also changes the world itself:

    - **The robot and floor** differ in every attempt: body weight by up to 20%, floor
      grip, and motors with only 60% to 100% of their strength.
    - **Random pushes**, about once a second. They are weak: at most 0.3 N
      forward or back and 0.3 N sideways, for 5 milliseconds.

    One detail: the floor grip is set to vary from 50% to 150%. But MuJoCo uses the
    larger of the floor's and the wheel's grip, and the wheel's doesn't change. So the
    grip is never below normal, and the robot never meets a slippery floor.
    """)


@app.cell
def _(mo):
    train3_button = mo.ui.run_button(label="Train phase 3")
    train3_button
    return (train3_button,)


@app.cell
def _(get_phase, phase2, train3_button):
    phase2  # wait for phase 2
    phase3, _note = get_phase(3, "pushed", train3_button)
    _note
    return (phase3,)


@app.cell
def _(phase3, plot_training):
    plot_training(3, phase3["history"])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In our run most attempts fell at first: 26 of the first 34. In the last 1.2 million
    steps, none did.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Part 3: Testing

    ## 8. Push it yourself

    All three policies get exactly the same push, for 0.1 seconds. That is much harder
    than anything in training: even a 0.1 N push delivers over 6 times the strongest
    forward shove in phase 3.

    The **realistic** world has the noise, delay and changes of phase 3, without its
    random pushes. A different attempt number gives a different robot and floor.
    """)


@app.cell
def _(mo):
    push_slider = mo.ui.slider(
        -0.3, 0.3, step=0.025, value=0.15, label="Push in newtons (+ forward, - backward)",
        show_value=True, debounce=True,
    )
    world_pick = mo.ui.dropdown(["ideal", "realistic"], value="ideal", label="World")
    attempt_pick = mo.ui.number(start=0, stop=39, value=0, label="Attempt")
    mo.vstack([push_slider, mo.hstack([world_pick, attempt_pick], justify="start")])
    return attempt_pick, push_slider, world_pick


@app.cell
def _(
    attempt_pick,
    film,
    mo,
    phase1,
    phase2,
    phase3,
    push_slider,
    show_film,
    world_pick,
):
    _results, _gif = film(
        {"phase 1": phase1["act"], "phase 2": phase2["act"], "phase 3": phase3["act"]},
        world=world_pick.value,
        seed=attempt_pick.value,
        seconds=4,
        pushes=[(1.0, push_slider.value)],
    )
    mo.vstack(
        [
            show_film(_gif),
            mo.ui.table(
                [
                    {
                        "policy": name,
                        "result": "stayed up" if r["up"] else f"fell after {r['seconds']:.2f} s",
                        "largest lean before any fall": f"{r['lean']:.1f}°",
                    }
                    for name, r in _results.items()
                ],
                selection=None,
            ),
        ]
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. The full test

    One push proves little, so `measure.py` repeats the test many times. It gives every
    policy the same attempts, in both worlds:

    - **Standing:** 20 attempts of 50 seconds, with no push.
    - **Pushing:** 40 attempts at each of 11 strengths, in both directions.
    - **One change at a time:** 20 attempts of 10 seconds for each of 11 changes.

    It takes about a minute, using several CPU cores.
    """)


@app.cell
def _(mo):
    measure_button = mo.ui.run_button(label="Run the full test")
    measure_button
    return (measure_button,)


@app.cell
def _(
    can_train,
    json,
    measure_button,
    mo,
    phase1,
    phase2,
    phase3,
    run_dir,
    subprocess,
    sys,
):
    phase1, phase2, phase3  # wait for all three
    _path = run_dir / "measurements.json"
    if measure_button.value:
        with mo.status.spinner(title="Testing all three policies"):
            _done = subprocess.run(
                [sys.executable, str(mo.notebook_dir() / "measure.py"), str(run_dir)],
                capture_output=True, text=True,
            )
        mo.stop(_done.returncode != 0, mo.callout(mo.plain_text(_done.stderr[-2000:]), kind="danger"))
    mo.stop(not _path.exists(), mo.md("No results yet. Press **Run the full test**."))
    measured = json.loads(_path.read_text())
    mo.stop(
        not any(r["test"] == "change" for r in measured),
        mo.md("These results are from an older test. Press **Run the full test**."),
    )
    _newest = max((run_dir / "policies" / f"phase-{p}.pt").stat().st_mtime for p in (1, 2, 3))
    (
        mo.callout("A policy was retrained after this test. Run it again to match.", kind="warn")
        if can_train and _newest > _path.stat().st_mtime
        else mo.md(f"Using the results in `{_path.relative_to(mo.notebook_dir())}`.")
    )
    return (measured,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Standing still

    **Average motor use** is the share of full power the policy used. **Average drift**
    is how far the robot ended from where it started.
    """)


@app.cell
def _(measured, mo):
    mo.ui.table(
        [
            {
                "world": r["world"],
                "policy": f"phase {r['phase']}" if r["phase"] else "motors off",
                "stayed up 50 s": f"{r['survived']} of {r['attempts']}",
                "average score": round(r["total"]),
                "average motor use": f"{100 * r['effort']:.1f}%",
                "average drift": f"{r['drift_cm']:.1f} cm",
            }
            for r in sorted(measured, key=lambda r: (r["world"], r["phase"]))
            if r["test"] == "stand"
        ],
        selection=None,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In the ideal world the three policies look the same: all of them stay up every time,
    and their scores are within 7 points of each other. In the realistic world, phase 2
    falls in half of its attempts, **without being pushed**. Phase 1 had never met the
    noise or the changes, and it never falls.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Taking a push

    Each line shows how often a policy stayed up. Wider is tougher.
    """)


@app.cell
def _(measured, plt):
    _fig, _axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for _ax, _world in zip(_axes, ("ideal", "realistic")):
        for _phase, _marker in ((1, "o"), (2, "s"), (3, "^")):
            _rows = sorted(
                (r for r in measured if (r["test"], r["world"], r["phase"]) == ("push", _world, _phase)),
                key=lambda r: r["force"],
            )
            _ax.plot(
                [r["force"] for r in _rows],
                [100 * r["survived"] / r["attempts"] for r in _rows],
                marker=_marker, markersize=4, label=f"phase {_phase}",
            )
        _ax.set(title=f"{_world} world", xlabel="push (newtons, + is forward)")
        _ax.grid(alpha=0.3)
    _axes[0].set_ylabel("% of attempts that stayed up")
    _axes[1].legend()
    _fig.tight_layout()
    _fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Phase 3 is the toughest in both directions and in both worlds. In the ideal world it
    survives every push up to 0.2 N forward and 0.225 N backward. Phase 1 manages 0.1 and
    0.075 N, and phase 2 only 0.05 N.

    ### Why does phase 2 fall?

    The realistic world changes several things at once. So we make **one change at a
    time**, on top of phase 2's own noise and delay, and count how often each policy stays
    up for 10 seconds.
    """)


@app.cell
def _(measured, mo):
    _rows = [r for r in measured if r["test"] == "change"]
    mo.ui.table(
        [
            {"change": c}
            | {
                f"phase {r['phase']}": f"{r['survived']} of {r['attempts']}"
                for r in _rows
                if r["change"] == c
            }
            for c in dict.fromkeys(r["change"] for r in _rows)
        ],
        selection=None,
        page_size=11,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    It's the **motors**. Phase 2 handles every other change, but it falls when the motors
    are much weaker than the ones it trained with. Phase 1 copes with the same weak motors.

    We can't see inside the network, but one explanation fits. With noise, phase 2
    uses 1.5% of full motor power on average, and phase 1 uses 2.7%. Reacting gently to noisy readings is a good
    habit, until the motors are weak and the same gentle command is no longer enough.

    ## 10. Takeaways

    - **A perfect score can hide a weak policy.** All three score over 9,980 out of 10,000
      in the ideal world. Only harder tests tell them apart.
    - **Training for one problem can make another worse.** Phase 2 practiced with noise
      and delay, and lost the ability to cope with weak motors.
    - **Practice what you need.** Phase 3 trained with weak motors and light pushes. It
      handles both, including pushes far stronger than the ones it practiced with.
    - **Change one thing at a time.** "It falls in the realistic world" is a symptom. One
      change at a time found the cause.

    Two limits to keep in mind. This is one training run per phase, and another run could
    turn out differently, even with the same settings. And everything here is simulated:
    Shawn Hymel's
    [repository](https://github.com/ShawnHymel/make-reinforcement-learning-for-robotics)
    shows how to put a trained policy on a real robot.
    """)


if __name__ == "__main__":
    app.run()
