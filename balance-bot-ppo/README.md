# Three robots that stand perfectly still, and the one you should trust

[![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/pankajksingh/spark/blob/main/balance-bot-ppo/balance_bot.py)

Here are three small robots. Each is balancing on two wheels, and each scored over 9,980
out of 10,000 at standing still.

Then we put them in a slightly more realistic world: noisy sensors, slower reactions, and
weaker motors. Nobody touches them.

![Three robots side by side. After about two and a half seconds the middle one falls over, while the other two stay up](images/realistic-no-push.gif)

The middle one falls. It isn't the beginner of the three. It had *more* training than the
robot on its left, and that training was meant to prepare it for the real world.

Everything here comes from one marimo notebook, [`balance_bot.py`](balance_bot.py). Each
section below points to the matching notebook section, so you can read the story first and
explore the details when you want them.

## What we're doing

With its motors off, this robot falls over in about half a second. We train a small
neural network, the **policy**, to keep it upright. Nobody tells it how. It tries things,
gets a score, and learns from the difference. This is **reinforcement learning**.

The setup:

- **Robot:** a simulated M5Stack Bala2-Fire, 161 grams on two wheels
- **Simulator:** [MuJoCo](https://github.com/google-deepmind/mujoco)
- **Policy:** two hidden layers of 32 neurons, 1,282 numbers in total
- **Method:** PPO, a popular reinforcement learning algorithm
- **Hardware:** a small desktop computer (Intel Core 3 100U), with no graphics card. Each of the three training
  phases took between 5 and 6 minutes.

200 times a second, the policy reads 4 numbers: how far the robot leans, how fast that
lean is changing, and the speed of each wheel. It answers with 2: a command for each
motor.

**This tutorial stands on other people's work.** The robot, its environment, the reward,
the settings and the three phases come from Shawn Hymel's
[Reinforcement Learning for Robotics](https://github.com/ShawnHymel/make-reinforcement-learning-for-robotics),
which also shows how to run the policy on the real robot. His PPO code is adapted from
[CleanRL](https://github.com/vwxyzjn/cleanrl). What we added is the testing, and this
notebook.

→ *Notebook sections 1–2*

## Learning from a score

At every step, the robot gets one point for being upright, minus small penalties:

```text
reward = 1                                            for staying up
       - 0.5   · pitch²                               leaning
       - 0.01  · (left_motor² + right_motor²)         using the motors
       - 0.001 · distance_from_start²                 wandering off
       - 20    · robot_speed²                         moving
       - 0.1   · |yaw_rate|                           turning on the spot
```

An attempt ends when the robot leans more than 30°, or after 50 seconds. That is 10,000
steps, so 10,000 is the best possible total. Falling early gives up all the points that
were still to come.

PPO then repeats two steps:

1. **Collect.** 8 simulated robots run for about 10 seconds each. The policy adds some
   randomness to its commands, so the robots try slightly different things.
2. **Learn.** A second network predicts how many points each moment should lead to.
   Commands that turned out better than it predicted become more likely, and those that
   turned out worse become less likely.

→ *Notebook sections 3–4*

## Three phases, three worlds

Each phase continues from the policy before it, in a less perfect world:

| Phase | What's new |
|---|---|
| **1** | A perfect world: exact sensors, instant motors |
| **2** | Noise on every sensor, and commands that arrive up to 10 milliseconds late |
| **3** | Body weight, floor grip and motor strength that change with every attempt, and light random pushes |

Changing the world at random like this is called **domain randomization**. The hope is
that a policy that copes with many simulated worlds also copes with the real one.

Phase 1 starts from nothing. At first every attempt ends in a fall. Then, a little over a
minute in, it gets it:

![Phase 1 training: attempts last around a second or less at first, then jump to the full 50 seconds after about 0.5 million steps](images/training-phase-1.png)

→ *Notebook sections 5–7*

## All three look perfect

We let each policy stand for 50 seconds, 20 times, in the perfect world of phase 1:

| | Stayed up | Average score |
|---|---|---|
| Motors off | 0 of 20 | 93 |
| Phase 1 | 20 of 20 | 9,989 |
| Phase 2 | 20 of 20 | 9,995 |
| Phase 3 | 20 of 20 | 9,995 |

If we had stopped here, we would have said that any of them will do.

→ *Notebook section 9*

## The same test, in a realistic world

Next we switched on everything from phase 3 except the pushes: noise, delay, and a
different robot and floor in every attempt.

| | Stayed up | Average score | Average drift |
|---|---|---|---|
| Phase 1 | 20 of 20 | 9,967 | 8.8 cm |
| **Phase 2** | **10 of 20** | **5,204** | 5.6 cm |
| Phase 3 | 20 of 20 | 9,978 | 0.7 cm |

Phase 2 fell in half of its attempts. Phase 1 never did, although it had never met noise,
delay or a different robot before.

→ *Notebook section 9*

## Push it

Standing still is one skill. Staying up after a shove is another, and only the first one
earned points in phases 1 and 2. So we pushed all three robots, for a tenth of a second,
with exactly the same force:

![The same forward push of 0.15 newtons: phases 1 and 2 fall, phase 3 leans and recovers](images/push-forward.gif)

Then we did it again, 40 times at each of 11 strengths, in both directions:

![Share of attempts that stayed up, by push strength. Phase 3 is the widest in both worlds, and phase 2 the narrowest](images/push-test.png)

This time there is a clear winner. These are the hardest pushes each policy survived every
time in the perfect world:

| | Forward | Backward |
|---|---|---|
| Phase 1 | 0.1 N | 0.075 N |
| Phase 2 | 0.05 N | 0.05 N |
| **Phase 3** | **0.2 N** | **0.225 N** |

For a 161-gram robot, 0.2 N is about an eighth of its own weight. It delivers more than 13
times the strongest forward push that phase 3 trained with.

→ *Notebook sections 8–9*

## Why did phase 2 fall?

"It falls in the realistic world" is a symptom. That world changes several things at once,
so we made **one change at a time**, on top of the noise and delay that phase 2 already
knew:

| Stayed up 10 seconds | Phase 1 | Phase 2 | Phase 3 |
|---|---|---|---|
| Body 20% lighter or heavier, more grip, or motor noise | 20 of 20 | 20 of 20 | 20 of 20 |
| Motors at 80% | 20 of 20 | 20 of 20 | 20 of 20 |
| Motors at 70% | 20 of 20 | **8 of 20** | 20 of 20 |
| Motors at 60% | 20 of 20 | **0 of 20** | 20 of 20 |

It's the motors, and nothing else we tried. In the film at the top they have 73% of their
usual strength.

Phase 1 copes with the same weak motors, so phase 2 *lost* something. We can't see inside
the network, but one explanation fits. With noisy sensors, phase 2 uses 1.5% of full motor
power on average, and phase 1 uses 2.7%. Reacting gently to readings you can't trust is a
good habit, until the motors are weak and the same gentle command is no longer enough.

Phase 3 trained with motors between 60% and 100%, and it stayed up every time even at 40%.

→ *Notebook section 9*

## Takeaways

- **A perfect score can hide a weak policy.** In the perfect world, our most and least
  reliable robots were 0.3 points apart out of 10,000.
- **Training for one problem can make another worse.** Phase 2 practiced with noise and
  delay, and lost the ability to cope with weak motors.
- **Practice what you need.** Phase 3 met weak motors and light pushes in training, and
  handles both, well beyond what it practiced.
- **Change one thing at a time.** That is how we found the cause, instead of guessing.
- **You don't need a GPU to start.** Training all three phases took about 16 minutes on a
  small desktop computer.

Two limits to keep in mind. This is one training run per phase, and another run could turn
out differently, even with the same settings. And everything here is simulated, so we don't
know how these three would do on a real floor.

## Try it yourself

The quickest way in is the **Open in molab** badge at the top: it shows the notebook with
our saved outputs, no installation needed.

To push the robots yourself or train your own, clone this repository and use
[uv](https://docs.astral.sh/uv/). The lock file installs exactly the versions we used:

```bash
git clone https://github.com/pankajksingh/spark.git
cd spark/balance-bot-ppo
uv run marimo edit balance_bot.py
```

The notebook opens with our results from [`results/`](results/). To train, choose a run
size in section 4 and press the **Train** buttons in order:

| Mode | What it does | Time per phase |
|---|---|---|
| **Quick** | Smoke test. The robot will still fall. | under a minute |
| **Full** | The story above | 5 to 6 minutes |

Your robots will probably not match ours exactly: tiny rounding differences between
computers grow during training. Run the full test in section 9 on yours and see whether
phase 2 has the same weakness.

## Credits and licenses

The files in [`third_party/`](third_party/) are unchanged copies of other people's work,
and keep their own licenses:

- **[Shawn Hymel](https://github.com/ShawnHymel/make-reinforcement-learning-for-robotics)**
  (Apache-2.0): the robot model, its environment and the PPO trainer
- **[CleanRL](https://github.com/vwxyzjn/cleanrl)** (MIT): the PPO implementation that the
  trainer is adapted from

Thank you to both. Details are in [`third_party/README.md`](third_party/README.md).
