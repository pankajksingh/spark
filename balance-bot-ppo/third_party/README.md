# Third-party files

This folder holds other people's work, copied here so that the tutorial is
self-contained. The files are unchanged. Thank you to their authors.

## Shawn Hymel: reinforcement learning for robotics

- **Source:** <https://github.com/ShawnHymel/make-reinforcement-learning-for-robotics>,
  commit `92d3389c5c0d08470dd0832139517c4e4da70f19`
- **License:** [Apache-2.0](LICENSE-APACHE-2.0.txt)

| File here | File in the original repository |
|---|---|
| `balance_bot_env.py` | `software/balance_bot_env.py` |
| `ppo_trainer.py` | `software/rl/ppo_trainer.py` |
| `robot/bala2-fire-simplified.xml` | `mechanical/bala2-fire/bala2-fire-simplified.xml` |
| `robot/meshes/*.stl` | `mechanical/bala2-fire/meshes/*.stl` |

The training settings, rewards and three phases in our notebook also follow his
notebook, `make_rl_train_balance_bot.ipynb`. His repository goes further than this
tutorial: it also shows how to run the trained policy on a real robot.

## CleanRL: the PPO implementation

- **Source:** <https://github.com/vwxyzjn/cleanrl>
- **License:** [MIT](LICENSE-CLEANRL.txt), Copyright (c) 2019 CleanRL developers

`ppo_trainer.py` is Shawn Hymel's adaptation of CleanRL's `ppo_continuous_action.py`,
originally written by Costa Huang. The top of the file lists what was changed.
