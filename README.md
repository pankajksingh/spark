# spark

Hands-on tutorials on fine-tuning language models, worked through on an NVIDIA
DGX Spark.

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

## License

[MIT](LICENSE)
