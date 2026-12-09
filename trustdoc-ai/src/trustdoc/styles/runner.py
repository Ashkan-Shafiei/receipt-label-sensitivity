"""One runner for every model family: the same request text, image size, decoding and answer format."""

import json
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


class Model:
    def __init__(self, spec, max_new_tokens):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        correctness(torch.cuda.is_available(), "no CUDA device")
        self.torch, self.spec, self.max_new_tokens = torch, spec, max_new_tokens
        path = snapshot(spec)
        arguments = {"dtype": torch.bfloat16, "device_map": {"": 0}, "local_files_only": True}
        if spec.get("quantize") == "nf4":
            arguments["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        self.model = AutoModelForImageTextToText.from_pretrained(path, **arguments).eval()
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
        batch = {k: (v.to("cuda", dtype=torch.bfloat16) if torch.is_floating_point(v) else v.to("cuda"))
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
            results = model.answer(images, [user_turn(t["schema"], t["card"]) for t in batch])
            seconds = (time.monotonic() - began) / len(batch)
            for task, result in zip(batch, results, strict=True):
                sink.write(json.dumps({"id": task["id"], "seconds": round(seconds, 4), **result}, ensure_ascii=False)
                           + "\n")
            sink.flush()
            if (start // size) % 25 == 0:
                print(f"  {model.spec['name']}: {start + len(batch)}/{len(pending)} ({seconds:.2f} s per request)",
                      flush=True)
    return True
