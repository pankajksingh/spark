# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo==0.26.1",
#     "transformers==5.26.0",
#     "trl==1.19.0",
#     "peft==0.22.0",
#     "datasets==5.2.0",
#     "accelerate==1.16.0",
#     "matplotlib==3.11.2",
#     "numpy",
#     "torch",
# ]
# ///
# Versions validated on 2026-12-06. torch is left unpinned: we ran NVIDIA's own
# build (2.15.0a0, CUDA 13), which isn't on PyPI; use the build that matches your GPU.

import marimo

app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        """
        # Teaching a base model to chat: SFT with LoRA, and a bug it can't fix

        We fine-tune a **base** language model (`Qwen/Qwen2.5-0.5B`) on chat
        conversations (`trl-lib/Capybara`) with LoRA, so that it answers like a
        chat assistant and then **stops**.

        The story has four parts:

        1. **Setup:** the model, its chat template and the data. The base model
           can't hold a chat: it ends documents, not turns.
        2. **Run 1, Plain LoRA:** the loss curve looks healthy, but the model
           still doesn't stop.
        3. **Debugging:** is it the data or the model? Two checks find the cause.
        4. **Run 2, LoRA plus two token rows:** a 1,792-parameter change, and the
           model stops.

        **How to run.** Training only happens when you press a **Train**
        button; if an adapter from an earlier run is saved, the notebook uses it.
        **Quick** mode is a smoke test (a few minutes per run) that checks the
        code works. It shows the first signs of the fix (run 2 stops in the short
        tests); **full** mode shows it completely (about 25 minutes per run on a
        DGX Spark).
        """
    )
    return


@app.cell
def _():
    import json
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer
    from trl import SFTConfig, SFTTrainer
    return (
        AutoModelForCausalLM,
        AutoTokenizer,
        LoraConfig,
        Path,
        PeftModel,
        SFTConfig,
        SFTTrainer,
        Trainer,
        json,
        load_dataset,
        np,
        plt,
        torch,
    )


@app.cell
def _():
    MODEL_ID = "Qwen/Qwen2.5-0.5B"
    DATASET_ID = "trl-lib/Capybara"
    return DATASET_ID, MODEL_ID


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        """
        # Part 1: Setup

        ## 1. Settings

        **Quick** (smoke test): 400 conversations, sequences cut at 512 tokens,
        20 steps. **Full**: all 15,806 conversations, sequences up to 2,048
        tokens, 300 steps. Each run and mode saves to its own folder.
        """
    )
    return


@app.cell
def _(mo):
    mode = mo.ui.radio(options=["quick", "full"], value="quick", label="Run size")
    mode
    return (mode,)


@app.cell
def _(Path, mo, mode):
    _quick = mode.value == "quick"
    cfg = {
        "train_examples": 400 if _quick else None,  # None = all 15,806
        "eval_examples": 40 if _quick else 200,
        "max_length": 512 if _quick else 2048,
        "max_steps": 20 if _quick else 300,
        "logging_steps": 2 if _quick else 10,
        "eval_steps": 10 if _quick else 100,
        "batch_size": 4,
        "grad_accum": 4,
        "learning_rate": 2e-4,
        "lora_r": 16,
        "lora_alpha": 32,
    }

    _outputs = Path(mo.notebook_dir() or ".") / "outputs"
    _suffix = "-quick" if _quick else ""
    run1_dir = _outputs / f"qwen0.5b-capybara-lora{_suffix}"          # plain LoRA
    run2_dir = _outputs / f"qwen0.5b-capybara-lora{_suffix}-tokens"   # LoRA + token rows

    _table = "| Setting | Value |\n|---|---|\n" + "\n".join(
        f"| `{_k}` | {_v if _v is not None else 'all'} |" for _k, _v in cfg.items()
    )
    mo.vstack(
        [
            mo.md(_table),
            mo.md(
                f"Effective batch: {cfg['batch_size']} × {cfg['grad_accum']} = "
                f"**{cfg['batch_size'] * cfg['grad_accum']} conversations per step**.\n\n"
                f"Run 1 folder: `{run1_dir}`  \nRun 2 folder: `{run2_dir}`"
            ),
        ]
    )
    return cfg, run1_dir, run2_dir


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        """
        ## 2. Tokenizer and chat template

        The model only sees one long string of tokens. The **chat template**
        (shipped with the tokenizer) turns a list of messages into that string,
        with special markers around each turn. Two markers matter in this story:

        - `<|im_end|>` closes a chat turn. A chat model must produce it to stop.
        - `<|endoftext|>` ends a document. This is how the base model learned to
          stop during pre-training.
        """
    )
    return


@app.cell
def _(AutoTokenizer, MODEL_ID, mo):
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    IM_START = tok.convert_tokens_to_ids("<|im_start|>")   # chat: start of turn
    IM_END = tok.convert_tokens_to_ids("<|im_end|>")       # chat: end of turn
    ENDOFTEXT = tok.convert_tokens_to_ids("<|endoftext|>")  # pre-training: end of document

    _demo = tok.apply_chat_template(
        [{"role": "user", "content": "What causes tides?"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    mo.vstack(
        [
            mo.md("What the model receives for a one-line question:"),
            mo.plain_text(_demo),
            mo.md(f"`<|im_end|>` is token {IM_END}; `<|endoftext|>` is token {ENDOFTEXT}."),
        ]
    )
    return ENDOFTEXT, IM_END, IM_START, tok


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        """
        ## 3. Dataset

        Each row of Capybara is a conversation: a list of `{role, content}`
        messages. `SFTTrainer` uses the `messages` column and applies the chat
        template itself.
        """
    )
    return


@app.cell
def _(DATASET_ID, cfg, load_dataset, mo, tok):
    capybara = load_dataset(DATASET_ID)

    train_ds = capybara["train"]
    if cfg["train_examples"] is not None:
        train_ds = train_ds.shuffle(seed=42).select(range(cfg["train_examples"]))
    eval_ds = capybara["test"].select(range(cfg["eval_examples"]))

    _example = tok.apply_chat_template(train_ds[0]["messages"], tokenize=False)
    mo.vstack(
        [
            mo.md(
                f"Full dataset: **{len(capybara['train']):,}** train / "
                f"**{len(capybara['test'])}** test conversations. "
                f"Using **{len(train_ds):,}** for training and **{len(eval_ds)}** for evaluation."
            ),
            mo.md("First training conversation, as the model sees it (first 1,500 characters):"),
            mo.plain_text(_example[:1500]),
        ]
    )
    return capybara, eval_ds, train_ds


@app.cell
def _(capybara, mo, np, tok):
    # Token lengths decide max_length. Format to text first, then tokenize:
    # apply_chat_template(tokenize=True) returns a dict, and len() of a dict
    # counts its keys (the "every conversation is 2 tokens" bug).
    _sample = capybara["train"].select(range(500))
    _lengths = [
        len(tok(tok.apply_chat_template(_r["messages"], tokenize=False))["input_ids"])
        for _r in _sample
    ]
    mo.md(
        f"""
        **Token lengths** (first 500 training conversations):
        median {int(np.median(_lengths))} · 90th percentile {int(np.percentile(_lengths, 90))} ·
        99th percentile {int(np.percentile(_lengths, 99))} · max {max(_lengths)}.
        Conversations longer than `max_length` are cut off, losing their final answer
        and its closing `<|im_end|>`.
        """
    )
    return


@app.cell
def _(ENDOFTEXT, IM_END, mo, tok, torch):
    # Test prompts, reused for every model. The multi-turn one is the hard case.
    TESTS = {
        "single-turn: sky": [
            {"role": "user", "content": "Explain in two sentences why the sky is blue."},
        ],
        "single-turn: study tips": [
            {"role": "user", "content": "Give me three tips for staying focused while studying."},
        ],
        "multi-turn: follow-up": [
            {"role": "user", "content": "What is the capital of Australia?"},
            {"role": "assistant", "content": "The capital of Australia is Canberra."},
            {"role": "user", "content": "Why was it chosen instead of Sydney or Melbourne?"},
        ],
    }


    def generate(model, messages, max_new_tokens=200):
        """Chat-format the messages, generate a greedy reply, report how it ended."""
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,                   # greedy: always the most likely token
                eos_token_id=[IM_END, ENDOFTEXT],  # stop at either marker
                pad_token_id=tok.pad_token_id,
            )
        new = out[0][inputs["input_ids"].shape[1]:]
        last = new[-1].item()
        if last == IM_END:
            ending = "<|im_end|> (chat end-of-turn)"
        elif last == ENDOFTEXT:
            ending = "<|endoftext|> (end-of-document)"
        else:
            ending = f"none: hit the {max_new_tokens}-token limit"
        return {"reply": tok.decode(new), "tokens": len(new), "ending": ending}


    def render(result, title):
        return mo.vstack(
            [
                mo.md(f"**{title}** · {result['tokens']} tokens · ended with: `{result['ending']}`"),
                mo.plain_text(result["reply"]),
            ]
        )


    def compare(columns):
        """Side-by-side replies. columns: {model name: {test name: result}}."""
        sections = []
        for name, messages in TESTS.items():
            sections.append(
                mo.vstack(
                    [
                        mo.md(f"### {name}\n**Last user message:** {messages[-1]['content']}"),
                        mo.hstack(
                            [render(results[name], title) for title, results in columns.items()],
                            widths="equal",
                            gap=2,
                            align="start",
                        ),
                    ]
                )
            )
        return mo.vstack(sections, gap=2)
    return TESTS, compare, generate, render


@app.cell
def _(ENDOFTEXT, IM_END, mo, tok, torch):
    # The stop-token probe: give a model a complete answer and ask for the
    # probability that the NEXT token closes the turn (or ends the document).
    def stop_probs(model):
        question = [{"role": "user", "content": "Explain in two sentences why the sky is blue."}]
        answer = (
            "The sky looks blue because molecules in the air scatter short, blue wavelengths "
            "of sunlight much more strongly than longer, red ones. This effect is called "
            "Rayleigh scattering."
        )
        text = tok.apply_chat_template(question, tokenize=False, add_generation_prompt=True) + answer
        inputs = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            probs = torch.softmax(model(**inputs).logits[0, -1].float(), dim=-1)
        top = torch.topk(probs, 5)
        return {
            "im_end": probs[IM_END].item(),
            "endoftext": probs[ENDOFTEXT].item(),
            "top5": ", ".join(
                f"{tok.decode([i])!r} {p:.1%}"
                for p, i in zip(top.values.tolist(), top.indices.tolist())
            ),
        }


    def probe_table(results):
        """results: {model name: stop_probs(...)}. | is escaped for the markdown table."""
        bar = "|"
        escaped = "\\|"
        rows = "\n".join(
            f"| **{name}** | {r['im_end']:.1%} | {r['endoftext']:.1%} | {r['top5'].replace(bar, escaped)} |"
            for name, r in results.items()
        )
        return mo.md(
            "| | P(<\\|im_end\\|>) | P(<\\|endoftext\\|>) | Top 5 next tokens |\n"
            "|---|---|---|---|\n" + rows
        )


    def row_report(model, title):
        """How <|im_end|>'s row in the output layer compares with other tokens' rows."""
        W = model.get_output_embeddings().weight.detach().float()   # [vocab, 896]
        norms = W.norm(dim=1)
        regular = norms[: tok.vocab_size]   # ordinary tokens only, no special tokens

        def pct(i):
            return 100 * (regular < norms[i]).float().mean().item()

        # Rows pointing the same way as im_end's (cosine similarity), im_end itself excluded
        unit = W / norms[:, None].clamp_min(1e-8)
        sims = unit @ unit[IM_END]
        sims[IM_END] = -1
        near = sims.topk(6)
        neighbours = ", ".join(
            f"`{tok.decode([i])!r}` {s:.2f}" for s, i in zip(near.values.tolist(), near.indices.tolist())
        )
        return mo.md(
            f"**{title}**\n\n"
            f"- Typical row length (median): **{regular.median().item():.3f}**\n"
            f"- `<|im_end|>` row length: **{norms[IM_END].item():.3f}** "
            f"(longer than {pct(IM_END):.0f}% of ordinary rows)\n"
            f"- `<|endoftext|>` row length: **{norms[ENDOFTEXT].item():.3f}** "
            f"(longer than {pct(ENDOFTEXT):.0f}% of ordinary rows)\n"
            f"- Rows most similar to `<|im_end|>`: {neighbours}\n"
        )
    return probe_table, row_report, stop_probs


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        """
        ## 4. Baseline: the base model before training

        Greedy decoding (always the most likely next token), so the output is
        the same every run. Watch which marker each reply ends with, and what
        happens in the multi-turn test: this is the example we come back to.
        """
    )
    return


@app.cell
def _(AutoModelForCausalLM, MODEL_ID, TESTS, generate, mo, render, stop_probs, torch):
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    base_model.eval()
    base_results = {_name: generate(base_model, _messages) for _name, _messages in TESTS.items()}
    base_probe = stop_probs(base_model)
    mo.vstack([render(_r, _name) for _name, _r in base_results.items()], gap=1.5)
    return base_model, base_probe, base_results


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        """
        The base model ends single answers with `<|endoftext|>`: it treats each
        reply as a document. In the multi-turn test it never closes its turn,
        and it invents new questions until it hits the length limit.
        """
    )
    return


@app.cell
def _(AutoModelForCausalLM, MODEL_ID, PeftModel, SFTConfig, cfg, json, mo, plt, tok, torch):
    # Helpers shared by both training runs.

    def sft_args(output_dir):
        """Training settings, identical for run 1 and run 2."""
        return SFTConfig(
            output_dir=str(output_dir),
            max_steps=cfg["max_steps"],
            per_device_train_batch_size=cfg["batch_size"],
            gradient_accumulation_steps=cfg["grad_accum"],
            per_device_eval_batch_size=cfg["batch_size"],
            max_length=cfg["max_length"],
            learning_rate=cfg["learning_rate"],
            lr_scheduler_type="cosine",
            warmup_steps=max(1, cfg["max_steps"] // 30),
            bf16=True,
            gradient_checkpointing=False,
            logging_steps=cfg["logging_steps"],
            eval_strategy="steps",
            eval_steps=cfg["eval_steps"],
            save_strategy="steps",
            save_steps=cfg["eval_steps"],
            save_total_limit=3,
            prediction_loss_only=True,   # evaluation needs only the loss
            report_to="none",
            seed=42,
        )

    def train_and_save(trainer, output_dir):
        """Train, evaluate, save the adapter and the loss history."""
        final = output_dir / "final"
        trainable, total = trainer.model.get_nb_trainable_parameters()
        trainer.train()
        metrics = trainer.evaluate()
        trainer.save_model(str(final))
        tok.save_pretrained(str(final))
        history = trainer.state.log_history
        (final / "log_history.json").write_text(json.dumps(history))
        status = mo.md(
            f"**Trained now.** Trainable parameters: {trainable:,} of {total:,} "
            f"({100 * trainable / total:.2f}%). Final eval loss: **{metrics['eval_loss']:.3f}**. "
            f"Adapter saved to `{final}`."
        )
        return history, status

    def saved_history(output_dir):
        """Loss history of an earlier run, or None if no adapter is saved there."""
        final = output_dir / "final"
        if not (final / "adapter_config.json").exists():
            return None
        if (final / "log_history.json").exists():
            return json.loads((final / "log_history.json").read_text())
        ckpts = sorted(output_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        if ckpts and (ckpts[-1] / "trainer_state.json").exists():
            return json.loads((ckpts[-1] / "trainer_state.json").read_text())["log_history"]
        return []

    def load_finetuned(output_dir):
        """A fresh copy of the base model with a saved adapter on top."""
        base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
        model = PeftModel.from_pretrained(base, str(output_dir / "final"))
        model.eval()
        return model

    def plot_losses(histories):
        """histories: {run name: log history}. Training loss solid, eval loss dashed."""
        fig, ax = plt.subplots(figsize=(8, 4))
        for n, (name, history) in enumerate(histories.items()):
            train = [(e["step"], float(e["loss"])) for e in history if "loss" in e]
            evals = [(e["step"], float(e["eval_loss"])) for e in history if "eval_loss" in e]
            if train:
                ax.plot(*zip(*train), color=f"C{n}", marker=".", label=f"{name}: training loss")
            if evals:
                ax.plot(*zip(*evals), color=f"C{n}", marker="o", linestyle="--",
                        label=f"{name}: eval loss")
        ax.set_xlabel("step")
        ax.set_ylabel("loss")
        ax.set_title("Loss during training")
        ax.grid(alpha=0.3)
        ax.legend()
        return fig
    return load_finetuned, plot_losses, saved_history, sft_args, train_and_save


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        """
        # Part 2: Run 1, Plain LoRA

        ## 5. Train run 1

        LoRA freezes the base weights and trains small add-on matrices in every
        linear layer: `output = W·x + (alpha/r)·B·A·x`. Only about 1–2% of the
        parameters train, and the saved adapter is tens of MB.
        """
    )
    return


@app.cell
def _(mo):
    train1_button = mo.ui.run_button(label="Train run 1")
    train1_button
    return (train1_button,)


@app.cell
def _(
    AutoModelForCausalLM,
    LoraConfig,
    MODEL_ID,
    SFTTrainer,
    cfg,
    eval_ds,
    mo,
    run1_dir,
    saved_history,
    sft_args,
    tok,
    torch,
    train1_button,
    train_and_save,
    train_ds,
):
    if train1_button.value:
        _model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
        _trainer = SFTTrainer(
            model=_model,
            args=sft_args(run1_dir),
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            processing_class=tok,
            peft_config=LoraConfig(
                r=cfg["lora_r"],
                lora_alpha=cfg["lora_alpha"],
                lora_dropout=0.05,
                target_modules="all-linear",   # LoRA on every linear layer
                task_type="CAUSAL_LM",
            ),
        )
        run1_history, _status = train_and_save(_trainer, run1_dir)
        del _trainer, _model
        torch.cuda.empty_cache()
    else:
        run1_history = saved_history(run1_dir)
        mo.stop(
            run1_history is None,
            mo.md(f"No run 1 adapter in `{run1_dir}` yet. Press **Train run 1** to start."),
        )
        _status = mo.md(f"Using the run 1 adapter saved in `{run1_dir / 'final'}`.")
    _status
    return (run1_history,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        """
        ## 6. Run 1 results

        First the loss curve. It falls quickly and then flattens, which looks
        like a successful run.
        """
    )
    return


@app.cell
def _(plot_losses, run1_history):
    plot_losses({"run 1": run1_history})
    return


@app.cell
def _(TESTS, generate, load_finetuned, run1_dir, run1_history, stop_probs, torch):
    run1_history  # wait for run 1 to train or load
    _model = load_finetuned(run1_dir)
    run1_results = {_name: generate(_model, _messages) for _name, _messages in TESTS.items()}
    run1_probe = stop_probs(_model)
    del _model
    torch.cuda.empty_cache()
    return run1_probe, run1_results


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        """
        Now the replies. In full mode, run 1 answers in a chat style, but it
        no longer ends with `<|endoftext|>`, and it doesn't end with `<|im_end|>`
        either: it keeps going, often repeating itself, until the length limit.
        """
    )
    return


@app.cell
def _(base_results, compare, run1_results):
    compare({"Base": base_results, "Run 1 (Plain LoRA)": run1_results})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        """
        To measure this directly, give each model a complete, correct answer and
        ask for the probability that the **next** token closes the turn.
        """
    )
    return


@app.cell
def _(base_probe, probe_table, run1_probe):
    probe_table({"Base": base_probe, "Run 1": run1_probe})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        """
        In our full run: the base model gives `<|endoftext|>` about 69% and
        `<|im_end|>` 0.0%. Run 1 gives `<|endoftext|>` about 0.1% and
        `<|im_end|>` still 0.0%. Training removed the old way of stopping and
        never learned the new one, so nothing makes the model stop. (Your
        numbers may differ by a few points.)
        """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        """
        # Part 3: Debugging

        ## 7. Why doesn't run 1 learn to stop?

        The model was trained on thousands of turns that end with `<|im_end|>`,
        so it should have learned it. Two places the problem could be:

        1. **The data:** maybe `<|im_end|>` never counted in the loss. The model
           only learns to predict tokens whose training label isn't `-100`.
        2. **The model:** maybe something stops LoRA from raising
           `<|im_end|>`'s probability.

        ### Check 1: is `<|im_end|>` in the training labels?

        Build a trainer with the same data settings, take one processed
        example, and look at its labels. No training.
        """
    )
    return


@app.cell
def _(IM_END, MODEL_ID, SFTConfig, SFTTrainer, cfg, mo, tok, train_ds):
    import tempfile as _tempfile

    _args = SFTConfig(output_dir=_tempfile.mkdtemp(), max_length=cfg["max_length"], report_to="none")
    _trainer = SFTTrainer(
        model=MODEL_ID, args=_args, train_dataset=train_ds.select(range(2)), processing_class=tok
    )

    # One processed example; the collator turns it into the batch the model sees
    _batch = _trainer.data_collator([_trainer.train_dataset[0]])
    _ids = _batch["input_ids"][0].tolist()
    _labels = _batch["labels"][0].tolist()       # -100 = "don't train on this token"
    del _trainer

    _im_end_pos = [_i for _i, _t in enumerate(_ids) if _t == IM_END]
    _trained = [_i for _i in _im_end_pos if _labels[_i] != -100]
    mo.md(
        f"In one training example, `<|im_end|>` appears **{len(_im_end_pos)}** times, "
        f"and **{len(_trained)}** of them are trained (label kept). "
        f"TRL setting: `assistant_only_loss={_args.assistant_only_loss}`, so every token counts."
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        """
        The data is fine: every `<|im_end|>` is in the loss. In full mode the
        model practised predicting it thousands of times and still gives it 0%.

        ### Check 2: what does `<|im_end|>` look like inside the model?

        The model scores each possible next token as **(final hidden state) ·
        (that token's row in the output layer)**. A short row, or one that
        points the same way as many other rows, is hard to pick out.
        """
    )
    return


@app.cell
def _(base_model, row_report):
    row_report(base_model, "Base model output layer (run 1 uses the same rows)")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        """
        `<|im_end|>`'s row is short (bottom few percent), and it points almost
        exactly the same way as a cluster of rare, barely trained tokens: the
        base model hardly ever had to predict it during pre-training. Compare
        `<|endoftext|>`, which it predicted at the end of every document: its row
        is among the longest.

        **This is the cause.** LoRA trains add-on matrices for the linear layers
        inside the model, so it changes the hidden state, but it **never changes
        the rows of the output layer**. Whatever direction the hidden state
        points, `<|im_end|>` can't stand out from its look-alikes. Longer
        training can't fix that.
        """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        """
        # Part 4: Run 2, LoRA plus two token rows

        ## 8. The fix

        PEFT can train selected rows of the embedding table alongside LoRA:
        `trainable_token_indices`. We add the rows of `<|im_start|>` and
        `<|im_end|>`: 2 × 896 = 1,792 numbers on top of LoRA's 8.8 million.
        Qwen2.5-0.5B shares one table between the input embeddings and the
        output layer, so this trains the output rows too.

        **One trap.** To save memory, TRL's `SFTTrainer` computes the loss with
        a "fused LM head" that reads the output layer's weights directly,
        skipping the layer itself. PEFT's trained rows live in a wrapper around
        that layer, so the shortcut would ignore them (in TRL 1.19 it fails
        with `'TrainableTokensWrapper' object has no attribute 'bias'`). Run 2
        uses the standard Transformers loss instead: a little slower, but it
        goes through the real output layer.

        Everything else is identical to run 1.
        """
    )
    return


@app.cell
def _(mo):
    train2_button = mo.ui.run_button(label="Train run 2")
    train2_button
    return (train2_button,)


@app.cell
def _(
    AutoModelForCausalLM,
    IM_END,
    IM_START,
    LoraConfig,
    MODEL_ID,
    SFTTrainer,
    Trainer,
    cfg,
    eval_ds,
    mo,
    run2_dir,
    saved_history,
    sft_args,
    tok,
    torch,
    train2_button,
    train_and_save,
    train_ds,
):
    # Standard Transformers loss: a normal forward pass through the real output layer,
    # so PEFT's trained token rows take part (TRL's fused shortcut would skip them).
    class FullLogitsSFTTrainer(SFTTrainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            return Trainer.compute_loss(
                self,
                model,
                {**inputs, "use_cache": False},
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
            )


    if train2_button.value:
        _model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
        _trainer = FullLogitsSFTTrainer(                 # change 1: the loss path
            model=_model,
            args=sft_args(run2_dir),
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            processing_class=tok,
            peft_config=LoraConfig(
                r=cfg["lora_r"],
                lora_alpha=cfg["lora_alpha"],
                lora_dropout=0.05,
                target_modules="all-linear",
                task_type="CAUSAL_LM",
                # change 2: also train these two rows. For a model whose input and
                # output tables are not shared, name both:
                # {"embed_tokens": [...], "lm_head": [...]}
                trainable_token_indices=[IM_START, IM_END],
            ),
        )
        run2_history, _status = train_and_save(_trainer, run2_dir)
        del _trainer, _model
        torch.cuda.empty_cache()
    else:
        run2_history = saved_history(run2_dir)
        mo.stop(
            run2_history is None,
            mo.md(f"No run 2 adapter in `{run2_dir}` yet. Press **Train run 2** to start."),
        )
        _status = mo.md(f"Using the run 2 adapter saved in `{run2_dir / 'final'}`.")
    _status
    return (run2_history,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        """
        ## 9. Run 2 results

        Both runs see the same data in the same order (seed 42), so their
        curves have the same shape. But run 2 is consistently lower, by about
        0.1 in our full run (eval loss 1.38 vs 1.48). That gap is the cost of
        `<|im_end|>`: run 1 gives a token that ends every turn almost no
        probability, an expensive mistake several times per conversation, and
        run 2 predicts it easily.

        The signal was in the loss, but only side by side. On its own, run 1's
        curve looks perfectly healthy.
        """
    )
    return


@app.cell
def _(plot_losses, run1_history, run2_history):
    plot_losses({"run 1": run1_history, "run 2": run2_history})
    return


@app.cell
def _(TESTS, generate, load_finetuned, row_report, run2_dir, run2_history, stop_probs, torch):
    run2_history  # wait for run 2 to train or load
    _model = load_finetuned(run2_dir)
    run2_results = {_name: generate(_model, _messages) for _name, _messages in TESTS.items()}
    run2_probe = stop_probs(_model)
    run2_rows = row_report(_model, "Run 2 output layer (the adapter's trained rows included)")
    del _model
    torch.cuda.empty_cache()
    return run2_probe, run2_results, run2_rows


@app.cell
def _(base_probe, probe_table, run1_probe, run2_probe):
    probe_table({"Base": base_probe, "Run 1": run1_probe, "Run 2": run2_probe})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        """
        In our full run, run 2 gives `<|im_end|>` about 70%: now the most likely
        next token after a finished answer, just as `<|endoftext|>` was for the
        base model. The replies show the difference:
        """
    )
    return


@app.cell
def _(base_results, compare, run1_results, run2_results):
    compare({"Base": base_results, "Run 1": run1_results, "Run 2": run2_results})
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        """
        And inside the model, `<|im_end|>`'s row has grown and moved away from
        the cluster of untrained tokens:
        """
    )
    return


@app.cell
def _(run2_rows):
    run2_rows
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        """
        ## 10. Takeaways

        - **A base model has to learn the chat end-of-turn token.** Here it had
          barely seen `<|im_end|>`, and its row in the output layer was weak.
        - **LoRA can't change embedding or output rows.** Adding just those rows
          with `trainable_token_indices` (1,792 parameters) fixed stopping.
        - **Check the trainer's shortcuts.** TRL's fused loss would have skipped
          the new rows; the standard loss path trains them.
        - **The loss curve hid the bug.** `<|im_end|>` is one token per turn
          among hundreds, so it barely moves the average loss. A targeted probe,
          the next-token probability, found the problem and confirmed the fix.
        - **SFT teaches format, not knowledge.** Run 2 answers and stops like a
          chat model, but a 0.5B model still gets facts wrong (the sky is blue
          because of scattering, not reflection).
        - **Most of the gain comes early.** In our run, 100 steps already made
          every test reply stop; steps 100–300 made the stop more confident and
          the answers shorter.
        """
    )
    return


if __name__ == "__main__":
    app.run()
