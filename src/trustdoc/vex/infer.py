"""The five passes of VEX: requests, batched resumable generation, token log-probabilities and samples."""

import json
from pathlib import Path
import time

from trustdoc.dicl.data import load_image
from trustdoc.dicl.demos import PLAIN_SYSTEM, request
from trustdoc.dicl.evaluate import done
from trustdoc.dicl.fields import DESCRIPTIONS

AMOUNTS = {
    "total": DESCRIPTIONS["total"],
    "subtotal": "the amount printed as subtotal, if any",
    "tax": "the tax or VAT amount printed, if any",
    "cash": "the amount tendered (cash or card), if printed",
    "change": "the change returned, if printed",
}
# pass: (model key, image cap, request kind, decoding)
PASSES = {
    "small": ("small", 524_288, "standard", "greedy+scores"),
    "amounts": ("small", 524_288, "amounts", "greedy"),
    "sample": ("small", 524_288, "standard", "sample"),
    "sharp": ("small", 1_200_000, "standard", "greedy"),
    "large": ("large", 524_288, "standard", "greedy"),
}
SAMPLES = 3


def amounts_request():
    names = list(AMOUNTS)
    listing = "\n".join(f"- {name}: {AMOUNTS[name]}" for name in names)
    text = ("Read the document in the image and report these amounts:\n" + listing
            + "\nCopy every amount exactly as printed. Answer with one JSON object whose keys are exactly "
            + ", ".join(names) + ". Write each value as a quoted string, or null if the image does not show it. "
            "Do not add other keys or any explanation.")
    return [{"role": "system", "content": [{"type": "text", "text": PLAIN_SYSTEM}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]


def messages(row, kind):
    return amounts_request() if kind == "amounts" else request(row["schema"], [])


def schema(row, kind):
    return list(AMOUNTS) if kind == "amounts" else row["schema"]


def token_ends(tokenizer, tokens):
    """Character end of every token in the decoded answer (prefix decoding, so multi-byte text stays aligned)."""
    ends, text = [], ""
    for number in range(len(tokens)):
        text = tokenizer.decode(tokens[:number + 1], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        ends.append(len(text))
    return ends


def generate(qwen, batch_messages, decoding, max_new_tokens):
    """Results per message: raw text, truncation, token log-probabilities and ends, or samples."""
    torch = qwen.torch
    batch = qwen.encode(batch_messages).to("cuda")
    length = batch["input_ids"].shape[1]
    arguments = {"max_new_tokens": max_new_tokens, "use_cache": True}
    if decoding == "sample":
        arguments.update(do_sample=True, temperature=0.7, top_p=0.95, top_k=0, num_return_sequences=SAMPLES)
    else:
        arguments.update(do_sample=False, num_beams=1)
    if decoding == "greedy+scores":
        arguments.update(output_scores=True, return_dict_in_generate=True)
    with torch.inference_mode():
        output = qwen.model.generate(**batch, **arguments)
    sequences = output.sequences if decoding == "greedy+scores" else output
    scores = None
    if decoding == "greedy+scores":
        scores = qwen.model.compute_transition_scores(output.sequences, output.scores, normalize_logits=True)
    eos = qwen.model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos)
    decoded = []
    for row, tokens in enumerate(sequences[:, length:].tolist()):
        end = next((i for i, t in enumerate(tokens) if t in eos), None)
        kept = tokens if end is None else tokens[:end]
        item = {"raw": qwen.tokenizer.decode(kept, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                "truncated": end is None and len(tokens) >= max_new_tokens, "output_tokens": len(kept)}
        if scores is not None:
            item["logprobs"] = [round(float(v), 4) for v in scores[row, :len(kept)].tolist()]
            item["ends"] = token_ends(qwen.tokenizer, kept)
        decoded.append(item)
    if decoding == "sample":
        grouped = []
        for start in range(0, len(decoded), SAMPLES):
            group = decoded[start:start + SAMPLES]
            grouped.append({"samples": [g["raw"] for g in group], "truncated": any(g["truncated"] for g in group),
                            "output_tokens": sum(g["output_tokens"] for g in group)})
        decoded = grouped
    return decoded


def run(settings, rows, pass_name, out, *, deadline=None):
    """Answer every row for one pass. Returns False if the time budget ended it early (resumable)."""
    model_key, pixels, kind, decoding = PASSES[pass_name]
    finished = done(out)
    pending = [r for r in rows if f"{r['id']}|{pass_name}" not in finished]
    print(f"{pass_name}: {len(rows)} documents, {len(rows) - len(pending)} cached", flush=True)
    if not pending:
        return True
    from trustdoc.dicl.model import Qwen

    config = {**settings, **settings["models"][model_key], "max_pixels": pixels}
    qwen = Qwen(config)
    size = config["batch"] if decoding != "sample" and pixels <= 524_288 else max(1, config["batch"] // 2)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a", encoding="utf-8") as sink:
        for start in range(0, len(pending), size):
            if deadline and time.monotonic() > deadline:
                print(f"{pass_name}: time budget reached after {start}/{len(pending)}; rerun to resume", flush=True)
                return False
            batch = pending[start:start + size]
            chats = []
            for row in batch:
                chat = messages(row, kind)
                chat[1]["content"][0]["image"] = load_image(row["image"])
                chats.append(chat)
            began = time.monotonic()
            results = generate(qwen, chats, decoding, config["max_new_tokens"])
            seconds = (time.monotonic() - began) / len(batch)
            for row, result in zip(batch, results, strict=True):
                sink.write(json.dumps({"id": f"{row['id']}|{pass_name}", "seconds": round(seconds, 4), **result},
                                      ensure_ascii=False) + "\n")
            sink.flush()
            if (start // size) % 25 == 0:
                print(f"  {pass_name}: {start + len(batch)}/{len(pending)} ({seconds:.2f} s per document)", flush=True)
    print(f"{pass_name}: peak memory {qwen.torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    del qwen
    import torch

    torch.cuda.empty_cache()
    return True
