"""Qwen3-VL loading, batched generation, LoRA attachment and per-value log-probabilities."""

import json
import os
from pathlib import Path

from trustdoc.dicl.data import load_image
from trustdoc.dicl.demos import request
from trustdoc.pipeline import correctness

TARGETS = r"(?:.*\.)?language_model\.layers\.\d+\.(?:self_attn\.[qkvo]_proj|mlp\.(?:gate|up|down)_proj)"
END = "<|im_end|>"


def snapshot(config):
    name = config["model"].replace("/", "--")
    # HF_HUB_CACHE lets a container mount the weights anywhere; the default is the user's Hugging Face cache.
    cache = Path(os.environ.get("HF_HUB_CACHE") or Path.home() / ".cache/huggingface/hub")
    path = cache / f"models--{name}/snapshots/{config['revision']}"
    correctness(path.is_dir(), f"pinned model revision {config['revision']} is not in the local cache")
    return str(path)


def answer_with_spans(schema, values):
    """The JSON answer and, for each string value, the characters of its content and closing quote."""
    text, spans = "{", {}
    for number, field in enumerate(schema):
        text += (", " if number else "") + json.dumps(field) + ": "
        literal = json.dumps(values.get(field), ensure_ascii=False)
        if values.get(field) is not None:
            spans[field] = (len(text) + 1, len(text) + len(literal))
        text += literal
    return text + "}", spans


class Qwen:
    def __init__(self, config, adapter=None):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        correctness(torch.cuda.is_available() and torch.cuda.device_count() == 1,
                    "expected exactly one scheduler-visible CUDA device")
        self.torch, self.config = torch, config
        path = snapshot(config)
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.tokenizer = self.processor.tokenizer
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(
            path, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa", local_files_only=True)
        if adapter:
            from peft import PeftModel

            peft = PeftModel.from_pretrained(self.model, str(adapter))
            weights = [p for n, p in peft.named_parameters() if "lora_B" in n]
            correctness(weights and any(float(p.abs().sum()) > 0 for p in weights), f"{adapter}: adapter is empty")
            self.model = peft.merge_and_unload()
        self.model.eval()

    def attach_lora(self):
        from peft import LoraConfig, get_peft_model

        spec = self.config["lora"]
        self.model = get_peft_model(self.model, LoraConfig(
            r=spec["r"], lora_alpha=spec["alpha"], lora_dropout=spec["dropout"], bias="none", target_modules=TARGETS))
        trainable = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        correctness(len(trainable) == 28 * 7 * 2, f"unexpected number of trainable tensors: {len(trainable)}")
        correctness(all("language_model" in n and "lora_" in n for n, _ in trainable),
                    "a parameter outside the language-layer adapters is trainable")
        self.model.config.use_cache = False
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.train()
        counts = {"trainable": sum(p.numel() for _, p in trainable),
                  "frozen": sum(p.numel() for p in self.model.parameters() if not p.requires_grad)}
        return [p for _, p in trainable], counts

    def prompt(self, schema, shown, image_path, authority=False):
        messages = request(schema, shown, authority=authority)
        messages[1]["content"][0]["image"] = load_image(image_path)
        return messages

    def encode(self, messages_list):
        # The processor consumes this dictionary, so it must be new for every call.
        size = {"shortest_edge": 4096, "longest_edge": self.config["max_pixels"]}
        batch = self.processor.apply_chat_template(
            messages_list, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
            padding=True, images_kwargs={"size": size})
        pixels = batch["image_grid_thw"].prod(dim=1) * self.processor.image_processor.patch_size ** 2
        correctness(int(pixels.max()) <= self.config["max_pixels"], "an image exceeded the pixel cap")
        return batch

    def generate(self, messages_list):
        torch = self.torch
        batch = self.encode(messages_list).to("cuda")
        length = batch["input_ids"].shape[1]
        limit = self.config["max_new_tokens"]
        with torch.inference_mode():
            output = self.model.generate(**batch, max_new_tokens=limit, do_sample=False, num_beams=1, use_cache=True)
        eos = self.model.generation_config.eos_token_id
        eos = {eos} if isinstance(eos, int) else set(eos)
        results = []
        for row, tokens in enumerate(output[:, length:].tolist()):
            end = next((i for i, t in enumerate(tokens) if t in eos), None)
            kept = tokens if end is None else tokens[:end]
            results.append({"raw": self.tokenizer.decode(kept, skip_special_tokens=True,
                                                         clean_up_tokenization_spaces=False),
                            "truncated": end is None and len(tokens) >= limit,
                            "input_tokens": int(batch["attention_mask"][row].sum()), "output_tokens": len(kept)})
        return results

    def example(self, batch, answer):
        """An encoded prompt plus an answer as one sequence; only answer tokens are ever scored."""
        torch = self.torch
        tokens = self.tokenizer(answer + END, add_special_tokens=False, return_offsets_mapping=True)
        prompt = batch["input_ids"][0]
        ids = torch.cat([prompt, torch.tensor(tokens["input_ids"])]).unsqueeze(0)
        return {"input_ids": ids.to("cuda"), "attention_mask": torch.ones_like(ids).to("cuda"),
                "pixel_values": batch["pixel_values"].to("cuda"),
                "image_grid_thw": batch["image_grid_thw"].to("cuda")}, len(prompt), tokens["offset_mapping"]

    def log_probabilities(self, inputs, prompt_length):
        """Log-probability of every answer token given everything before it."""
        torch = self.torch
        total = inputs["input_ids"].shape[1]
        keep = torch.arange(prompt_length - 1, total - 1, device="cuda")
        logits = self.model(**inputs, use_cache=False, logits_to_keep=keep).logits[0].float()
        targets = inputs["input_ids"][0, prompt_length:]
        return logits.log_softmax(-1).gather(1, targets.unsqueeze(1)).squeeze(1)

    def score(self, batch, schema, values, field=None):
        """``(cross-entropy of the whole answer, mean log-probability of the field's value or None)``.

        ``batch`` is ``encode([messages])``; reuse it for every alternative answer to the same prompt.
        """
        answer, spans = answer_with_spans(schema, values)
        inputs, prompt_length, offsets = self.example(batch, answer)
        log_p = self.log_probabilities(inputs, prompt_length)
        value = None
        if field is not None:
            start, end = spans[field]
            chosen = [i for i, (left, right) in enumerate(offsets[:len(log_p)]) if right > start and left < end]
            correctness(chosen, f"no tokens found for the value of {field}")
            value = log_p[chosen].mean()
        return -log_p.mean(), value
