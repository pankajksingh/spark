# Teaching a base model to chat: SFT with LoRA, and the bug it can't fix

[![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/pankajksingh/spark/blob/main/sft-lora-stop-token/sft.py)

Here is a small language model answering a follow-up question:

```text
User: What is the capital of Australia?
Assistant: The capital of Australia is Canberra.
User: Why was it chosen instead of Sydney or Melbourne?

It was chosen because it is the largest city in Australia and is a popular tourist destination.鲕
鲕
What is the capital of New Zealand?鲕
鲕
What is the capital of Canada?鲕
鲕
What is the capital of the United States?鲕
...                                           (until the 200-token limit)
```

And here is the same model after fine-tuning:

```text
The capital of Australia was chosen to be Canberra because it was chosen as the capital
of the Commonwealth of Australia, which was established in 1901. [...]<|im_end|>
```

The second one answers and **stops**. Getting there took two training runs. The
first one looked successful and wasn't. This post is about why, how we found out,
and the 1,792 extra parameters that fixed it.

Everything here comes from one marimo notebook, [`sft.py`](sft.py). Each section
below points to the matching notebook section, so you can read the story first and
run the code when you want the details.

## What we're doing

**Supervised fine-tuning (SFT)** teaches a model a behaviour by showing it
examples. We start from a *base* model, which has only learned to continue text,
and train it on chat conversations, so it learns to answer like an assistant.

**LoRA** makes this cheap. Instead of updating all the model's weights, it freezes
them and trains small add-on matrices next to each linear layer:
`output = W·x + (alpha/r)·B·A·x`. Here that's 8.8 million trainable parameters,
about 1.75% of the model, and the result is a small adapter file next to the
unchanged base model.

The setup:

- **Model:** `Qwen/Qwen2.5-0.5B`, the base version (not the Instruct one)
- **Data:** `trl-lib/Capybara`, 15,806 multi-turn conversations
- **Libraries:** Hugging Face `transformers`, `trl` (`SFTTrainer`) and `peft` (LoRA)
- **Hardware:** an NVIDIA DGX Spark. Any GPU with bf16 support and about 16 GB
  of memory should do.

→ *Notebook sections 1–3*

## Two ways to stop

A model only ever sees one long string of tokens. The tokenizer's **chat
template** turns a list of messages into that string, with markers around each
turn:

```text
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
What causes tides?<|im_end|>
<|im_start|>assistant
```

Two markers matter in this story:

- `<|im_end|>` closes a chat turn. A chat model has to produce it to stop.
- `<|endoftext|>` ends a document. This is how a base model learns to stop
  during pre-training.

The base model only really knows the second one. Asked a single question, it
answers and ends with `<|endoftext|>`, treating its reply as a document. In a
multi-turn conversation, it never closes its turn: that's the 鲕 loop above.
Teaching it to end turns with `<|im_end|>` is part of what SFT has to do.

→ *Notebook sections 2 and 4*

## Run 1: Plain LoRA

The first run is textbook LoRA, on every linear layer:

```python
peft_config=LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules="all-linear",
    task_type="CAUSAL_LM",
)
```

300 steps, 16 conversations per step, learning rate 2e-4 with a cosine schedule.
About 25 minutes. The loss curve looks like a success:

![Run 1 loss curve: falls quickly, then flattens](images/loss-run1.png)

Then the replies. Run 1 has picked up the chat style, but it no longer stops at
all. Every test reply runs to the 200-token limit, and many repeat themselves:

```text
The sky is blue because it reflects sunlight, which is a type of light that comes
from the sun. When sunlight hits the sky, it bounces off the ground and other
objects [...] This is why the sky appears blue to us. The sky is blue because it
reflects sunlight, which is a type of light that comes from the sun. [...]
```

To measure this directly, we built a small **probe**: give the model a question
and a complete, correct answer, and ask for the probability that the *next*
token closes the turn.

| | P(`<\|im_end\|>`) | P(`<\|endoftext\|>`) | Most likely next token |
|---|---|---|---|
| Base | 0.0% | 68.7% | `<\|endoftext\|>` |
| Run 1 | **0.0%** | **0.1%** | `' The'` (4.8%) |

Training removed the base model's way of stopping, `<|endoftext|>`, and never
learned the new one. With nothing likely to end the turn, the model keeps
talking.

→ *Notebook sections 5–6*

## Debugging: the data or the model?

The training data contains thousands of turns that end with `<|im_end|>`. So
why didn't the model learn it? There are two places to look.

**Check 1: is `<|im_end|>` in the loss?** The model only learns to predict tokens
whose training label isn't `-100`. If TRL had masked `<|im_end|>`, the model
would never have practised it. We rebuilt the trainer's data pipeline on one
example and looked at the labels: `<|im_end|>` appears 7 times, and all 7 are
trained. **The data is fine.**

**Check 2: what does `<|im_end|>` look like inside the model?** The model scores
each possible next token as

```text
score(token) = final hidden state · that token's row in the output layer
```

so we looked at `<|im_end|>`'s row:

- It's **short**: shorter than 99% of ordinary tokens' rows. `<|endoftext|>`'s is
  longer than 98% of them.
- It points in **the same direction as a cluster of rare, barely trained tokens**
  (Thai word pieces and broken characters), with cosine similarity 1.00.

The base model hardly ever had to predict `<|im_end|>` during pre-training, so its
row barely moved from where it started. `<|endoftext|>` ended every document, so
its row is strong.

That leads to the key point:

> **LoRA changes the hidden state, but never the rows of the output layer.**

LoRA trains add-on matrices for the linear layers *inside* the model. However
well it learns to point the hidden state at `<|im_end|>`, every look-alike in the
cluster gets the same push. `<|im_end|>` can't stand out, and longer training
can't fix that.

→ *Notebook section 7*

## The fix: train two more rows

PEFT can train selected rows of the embedding table alongside LoRA. Run 2 is
identical to run 1 except for one argument, the added line below:

```diff
 peft_config=LoraConfig(
     r=16,
     lora_alpha=32,
     lora_dropout=0.05,
     target_modules="all-linear",
     task_type="CAUSAL_LM",
+    trainable_token_indices=[IM_START, IM_END],   # the rows of <|im_start|> and <|im_end|>
 )
```

That's 2 × 896 = **1,792 parameters** on top of LoRA's 8.8 million. Qwen2.5-0.5B
shares one table between its input embeddings and its output layer, so this
trains the output rows too. (For a model that doesn't share them, name both
layers: `{"embed_tokens": [...], "lm_head": [...]}`.)

**One trap.** Our first attempt failed with:

```text
AttributeError: 'TrainableTokensWrapper' object has no attribute 'bias'
```

To save memory, TRL's `SFTTrainer` computes the loss with a "fused LM head" that
reads the output layer's weights directly, skipping the layer itself. PEFT's
trained rows live in a wrapper *around* that layer, so the shortcut would ignore
them. Here it crashed. If it had run, it would have trained nothing, silently. Run 2
uses the standard Transformers loss, which runs through the real output layer:

```python
class FullLogitsSFTTrainer(SFTTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        return Trainer.compute_loss(
            self, model, {**inputs, "use_cache": False},
            return_outputs=return_outputs, num_items_in_batch=num_items_in_batch,
        )
```

It builds the full table of next-token scores, so it uses a few GB more memory.
On the Spark it wasn't noticeably slower: about 25 minutes, like run 1.

→ *Notebook section 8*

## Results

| | Base | Run 1 (Plain LoRA) | Run 2 (+ 2 token rows) |
|---|---|---|---|
| P(`<\|im_end\|>`) after a finished answer | 0.0% | 0.0% | **69.1%** |
| Sky question | stops (`<\|endoftext\|>`), 53 tokens | never stops | **stops (`<\|im_end\|>`), 54 tokens** |
| Study tips | stops (`<\|endoftext\|>`), 139 tokens | never stops | **stops (`<\|im_end\|>`), 120 tokens** |
| Multi-turn follow-up | never stops (鲕 loop) | never stops | **stops (`<\|im_end\|>`), 82 tokens** |

Run 2 gives `<|im_end|>` 69.1% after a finished answer, almost exactly what the
base model gave `<|endoftext|>` (68.7%). The model's sense of "this answer is
done" has moved to the chat end-of-turn token. Inside the model, `<|im_end|>`'s
row has grown and moved away from the cluster of untrained tokens.

Now compare the loss curves:

![Loss curves of run 1 and run 2: same shape, run 2 about 0.1 lower](images/loss-run1-vs-run2.png)

Both runs saw the same data in the same order, so the curves have the same shape.
But run 2 is about 0.1 lower throughout, with eval loss 1.381 against 1.483. That
gap is the cost of `<|im_end|>`: run 1 gave a token that ends every turn almost no
probability, an expensive mistake several times per conversation.

**The signal was in the loss, but only side by side.** On its own, run 1's curve
looks perfectly healthy.

→ *Notebook section 9*

## Takeaways

- **A base model has to learn the chat end-of-turn token,** and if it barely
  saw that token in pre-training, its row in the output layer is weak.
- **LoRA can't change embedding or output rows.** When a special token matters,
  train its rows too: `trainable_token_indices` costs a few thousand parameters.
- **Check what your trainer's shortcuts skip.** A memory optimisation in one
  library quietly bypassed a feature of another.
- **Loss curves average away rare tokens.** `<|im_end|>` is one token per turn
  among hundreds. A targeted probe, the probability of the token you care about,
  found the problem and confirmed the fix.
- **SFT teaches format, not knowledge.** Run 2 answers and stops like a chat
  model, but a 0.5B model still believes the sky reflects sunlight.
- **Most of the gain comes early.** A checkpoint at step 100 already made every
  test reply stop (P(`<|im_end|>`) 41%). Steps 100–300 made the stop more
  confident and the answers shorter.

## Try it yourself

The quickest way in is the **Open in molab** badge at the top: it shows the
notebook with the outputs of our full run, no installation needed, and you can
start or copy it from there. To run it yourself, open [`sft.py`](sft.py) in
marimo and choose a run size:

| Mode | What it does | Time per run (DGX Spark) |
|---|---|---|
| **Quick** | Smoke test: 400 conversations, 20 steps. Run 2 already stops in the short tests. | a few minutes |
| **Full** | The story above: all 15,806 conversations, 300 steps | about 25 minutes |

Training only starts when you press a **Train run 1** or **Train run 2**
button. If an adapter is already saved, the notebook loads it instead.

```bash
pip install marimo==0.26.1 transformers==5.26.0 trl==1.19.0 peft==0.22.0 \
    datasets==5.2.0 accelerate==1.16.0 matplotlib==3.11.2
marimo edit sft.py
```

These are the versions we tested, on PyTorch 2.15 with CUDA 13; install the
PyTorch build that matches your GPU first. The same list is at the top of
`sft.py`, so `marimo edit --sandbox sft.py` can set up an isolated environment
for you. Newer versions may change details. TRL's fused loss in particular is
recent.

Your numbers may differ from ours by a few points: greedy replies are sensitive to
small numerical differences, and one flipped token changes the rest of the reply.
The story, and which runs stop, should not change.
