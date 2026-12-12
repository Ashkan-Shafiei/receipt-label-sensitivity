"""One runner for every model family: the same request text, image size, decoding and answer format."""

import json
import os
from pathlib import Path
import time

from PIL import Image

from trustdoc.conv.rules import rules_request
from trustdoc.dicl.data import load_image
from trustdoc.dicl.demos import request
from trustdoc.dicl.evaluate import done
from trustdoc.pipeline import correctness


def snapshot(spec):
    path = Path.home() / f".cache/huggingface/hub/models--{spec['repo'].replace('/', '--')}/snapshots/{spec['revision']}"
    correctness(path.is_dir(), f"{spec['name']}: pinned revision {spec['revision']} is not in the local cache")
    return path


def capped(image, max_pixels):
    """Resize to at most ``max_pixels`` (aspect kept) so every model sees the same image."""
    area = image.width * image.height
    if area <= max_pixels:
        return image
    scale = (max_pixels / area) ** 0.5
    return image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))), Image.Resampling.LANCZOS)


def user_turn(schema, card):
    """The earlier request (standard) or a convention card, as one user turn: system text first, then the task."""
    chat = request(schema, []) if card is None else rules_request(schema, card)
    return chat[0]["content"][0]["text"] + "\n\n" + chat[1]["content"][1]["text"]


def compute_dtype(torch):
    name = os.environ.get("TD_DTYPE", "bfloat16")
    correctness(name in ("bfloat16", "float16"), f"TD_DTYPE must be bfloat16 or float16, not {name!r}")
    return getattr(torch, name)


class Model:
    def __init__(self, spec, max_new_tokens):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        correctness(torch.cuda.is_available(), "no CUDA device")
        self.torch, self.spec, self.max_new_tokens = torch, spec, max_new_tokens
        # BF16 everywhere by default (the STYLES setting). TD_DTYPE=float16 is for GPUs without BF16 units (RTX 2080 Ti,
        # protocol-lsens.md amendment 2); it also switches the compute type of 4-bit layers.
        self.dtype = compute_dtype(torch)
        path = snapshot(spec)
        arguments = {"dtype": self.dtype, "device_map": {"": 0}, "local_files_only": True}
        if spec.get("quantize") == "nf4":
            arguments["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=self.dtype)
        self.model = AutoModelForImageTextToText.from_pretrained(path, **arguments).eval()
        for module in self.model.modules():   # pre-quantized checkpoints carry their own compute type in their config
            if getattr(module, "compute_dtype", None) not in (None, self.dtype):
                module.compute_dtype = self.dtype
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.processor.tokenizer.padding_side = "left"
        if self.processor.tokenizer.pad_token_id is None:
            self.processor.tokenizer.pad_token = self.processor.tokenizer.eos_token

    def answer(self, images, texts):
        torch = self.torch
        conversations = [[{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}]
                         for image, text in zip(images, texts)]
        batch = self.processor.apply_chat_template(conversations, add_generation_prompt=True, tokenize=True,
                                                   return_dict=True, return_tensors="pt", padding=True)
        batch = {k: (v.to("cuda", dtype=self.dtype) if torch.is_floating_point(v) else v.to("cuda"))
                 for k, v in batch.items()}
        length = batch["input_ids"].shape[1]
        with torch.inference_mode():
            output = self.model.generate(**batch, max_new_tokens=self.max_new_tokens, do_sample=False, num_beams=1)
        new = output[:, length:]
        pad = self.processor.tokenizer.pad_token_id
        texts_out = self.processor.batch_decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        produced = [int((row != pad).sum()) for row in new]
        return [{"raw": t.strip(), "truncated": n >= self.max_new_tokens, "output_tokens": n, "input_tokens": length}
                for t, n in zip(texts_out, produced)]


def answer_batch(model, images, texts):
    """Answer a batch. A batch that runs out of GPU memory (a receipt that splits into many image tiles) is retried one
    request at a time with the same settings; those rows carry ``batch_fallback: true``. A single request that still
    does not fit raises, and the caller records the model as not fitting (protocol-lsens.md, amendment 3)."""
    try:
        return model.answer(images, texts)
    except model.torch.cuda.OutOfMemoryError:
        pass                                   # leave the except block so the failed batch's memory can be freed
    model.torch.cuda.empty_cache()
    results = []
    for image, text in zip(images, texts):
        results.append({**model.answer([image], [text])[0], "batch_fallback": True})
        model.torch.cuda.empty_cache()
    return results


def run(model, tasks, out, max_pixels, *, deadline=None):
    """``tasks``: dicts with id, image, schema and card (None = standard). Resumable. False if time ran out."""
    finished = done(out)
    pending = [t for t in tasks if t["id"] not in finished]
    print(f"{model.spec['name']}: {len(tasks)} requests, {len(tasks) - len(pending)} cached", flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    size = model.spec["batch"]
    with open(out, "a", encoding="utf-8") as sink:
        for start in range(0, len(pending), size):
            if deadline and time.monotonic() > deadline:
                print(f"time budget reached after {start}/{len(pending)}; rerun to resume", flush=True)
                return False
            batch = pending[start:start + size]
            images = [capped(load_image(t["image"]), max_pixels) for t in batch]
            began = time.monotonic()
            texts = [user_turn(t["schema"], t["card"]) for t in batch]
            results = answer_batch(model, images, texts)
            seconds = (time.monotonic() - began) / len(batch)
            for task, result in zip(batch, results, strict=True):
                sink.write(json.dumps({"id": task["id"], "seconds": round(seconds, 4), **result}, ensure_ascii=False)
                           + "\n")
            sink.flush()
            if (start // size) % 25 == 0:
                print(f"  {model.spec['name']}: {start + len(batch)}/{len(pending)} ({seconds:.2f} s per request)",
                      flush=True)
    return True
