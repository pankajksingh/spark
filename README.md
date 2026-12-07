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

## License

[MIT](LICENSE)
