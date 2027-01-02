# spark

Hands-on tutorials on training models, from fine-tuning language models to
reinforcement learning for a robot. Some were worked through on an NVIDIA DGX
Spark, and some need only an ordinary CPU.

Each tutorial is a self-contained folder with:

- a **write-up** (`README.md`) you can read on its own,
- a **[marimo](https://marimo.io) notebook** that runs top to bottom and
  reproduces everything in the write-up,
- the **saved outputs of our run**, so you can see the results, and compare
  your own run against them, without running anything.

The **Open in molab** badges open a notebook in your browser with those saved
outputs; from there you can start it or copy it into your own workspace.

## Tutorials

### [Teaching a base model to chat: SFT with LoRA, and the bug it can't fix](sft-lora-stop-token/)

[![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/pankajksingh/spark/blob/main/sft-lora-stop-token/sft.py)

Fine-tune `Qwen2.5-0.5B` on chat conversations with LoRA. The loss looks
healthy, but the model never learns to stop. We debug why (LoRA can't change
the output-layer row of the end-of-turn token) and fix it with 1,792 extra
trainable parameters.

*Topics: supervised fine-tuning, LoRA, chat templates, special tokens, TRL, PEFT.*

### [Can a model teach itself? SDPO, and what it really learned](sdpo-self-distillation/)

[![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/pankajksingh/spark/blob/main/sdpo-self-distillation/sdpo.py)

Train `Qwen3-1.7B` to spell words backward by learning from its own correct
answers, with no stronger teacher. Accuracy on unseen words rises from 45% to
61%. Then we read the responses, and find that it mostly learned to use the
answer tag. The training run takes about 16 hours, so this notebook explores
our saved results instead of retraining.

*Topics: self-distillation, on-policy training, KL divergence, verifiers, evaluation.*

### [The judge was right, but the model didn't improve: rejection sampling with a reward model](rejection-sampling/)

[![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/pankajksingh/spark/blob/main/rejection-sampling/rejection_sampling.py)

Let `Qwen3-1.7B` answer 1,000 math questions 8 times each, keep the answers a
reward model likes best, and train on them. The reward model is a good judge:
given a real choice, it picks a right answer 93% of the time. But the trained
models only tie with the original, and with controls trained on randomly chosen
answers. The notebook explores our saved results, so it doesn't need a GPU.

*Topics: rejection sampling, reward models, best-of-N, controls, evaluation.*

### [Three robots that stand perfectly still, and the one you should trust](balance-bot-ppo/)

[![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/pankajksingh/spark/blob/main/balance-bot-ppo/balance_bot.py)

Teach a simulated two-wheeled robot to balance, in three phases of about 5 minutes
each on a CPU. All three policies score almost perfectly, but one falls over as soon
as its motors get weaker, and only the last is hard to knock over. Based on Shawn
Hymel's
[Reinforcement Learning for Robotics](https://github.com/ShawnHymel/make-reinforcement-learning-for-robotics).

*Topics: reinforcement learning, PPO, MuJoCo, domain randomization, robustness testing.*

## License

[MIT](LICENSE), except for files in `third_party/` folders, which keep their own
licenses.
