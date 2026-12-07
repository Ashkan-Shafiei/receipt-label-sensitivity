"""Frozen Qwen3-VL extraction, with explicit single-device CUDA placement."""

import json
import time
from dataclasses import asdict

from trustdoc.schema import parse


def conversation(system, image, fields, ocr=None, examples=None):
    task = {"requested_fields": list(fields)}
    if ocr is not None:
        task["current_document_ocr"] = ocr
    if examples is not None:
        task["other_document_examples"] = examples
    return [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": json.dumps(task, ensure_ascii=False)},
        ]},
    ]


class Qwen:
    def __init__(self, path, config):
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("expected exactly one scheduler-visible CUDA device")
        self.torch = torch
        self.device = torch.device("cuda:0")
        self.config = config
        dtype = getattr(torch, config["compute_dtype_preference"][0])
        quant = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type=config["quantization"],
            bnb_4bit_use_double_quant=config["double_quantization"], bnb_4bit_compute_dtype=dtype,
        )
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            path, dtype=dtype, device_map={"": 0}, attn_implementation=config["attention_implementation"],
            quantization_config=quant, local_files_only=True,
        ).eval()
        self.model.requires_grad_(False)
        if not self.model.is_loaded_in_4bit or any(p.device.type != "cuda" for p in self.model.parameters()):
            raise RuntimeError("frozen checkpoint failed NF4 or CUDA placement verification")

    def score_candidate(self, image, field, candidate):
        """Score only the fixed answer continuation, with no OCR or reference context."""
        from trustdoc.evidence import gather_log_probability

        if not candidate or not candidate.strip():
            return None
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": f"Read the receipt field {field}. Return only the value visible in the image."},
        ]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        kwargs = {"add_special_tokens": False, "return_tensors": "pt", "images_kwargs": {
            "size": {"shortest_edge": 4096, "longest_edge": self.config["primary_max_image_pixels"]},
        }}
        torch = self.torch
        torch.cuda.synchronize()
        start = time.monotonic()
        prefix = self.processor(text=[prompt], images=[image], **kwargs)["input_ids"][0]
        inputs = self.processor(text=[prompt + candidate], images=[image], **kwargs)
        combined = inputs["input_ids"][0]
        if prefix.numel() >= combined.numel() or not torch.equal(prefix, combined[:prefix.numel()]):
            return None
        targets = combined[prefix.numel():]
        tokenizer = self.processor.tokenizer
        if (set(targets.tolist()) & set(tokenizer.all_special_ids)
                or tokenizer.decode(targets, clean_up_tokenization_spaces=False) != candidate):
            return None
        positions = torch.arange(prefix.numel() - 1, combined.numel() - 1, device=self.device)
        inputs = inputs.to(self.device)
        with torch.inference_mode():
            output = self.model(**inputs, use_cache=False, logits_to_keep=positions)
            score = gather_log_probability(output.logits[0], targets.to(self.device)).mean().item()
        torch.cuda.synchronize()
        return {"mean_answer_log_probability": score, "answer_tokens": targets.numel(),
                "elapsed_seconds": time.monotonic() - start, "forward_calls": 1}

    def extract(self, system, image, fields, *, ocr=None, examples=None, stop_on_object=False, output_prefix=""):
        torch = self.torch
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        messages = conversation(system, image, fields, ocr, examples)
        if output_prefix:
            messages.append({"role": "assistant", "content": [{"type": "text", "text": output_prefix}]})
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=not output_prefix, return_dict=True,
            return_tensors="pt", images_kwargs={
                "size": {"shortest_edge": 4096, "longest_edge": self.config["primary_max_image_pixels"]},
            },
            **({"continue_final_message": True} if output_prefix else {}),
        ).to(self.device)
        prepared = time.monotonic()
        generation_options = {}
        boundary = None
        if stop_on_object:
            from transformers import StoppingCriteria, StoppingCriteriaList
            from trustdoc.schemas import complete_object

            prompt_size = inputs["input_ids"].shape[1]
            processor = self.processor

            class ObjectBoundary(StoppingCriteria):
                matched = False

                def __call__(self, input_ids, scores, **kwargs):
                    content = output_prefix + processor.decode(input_ids[0, prompt_size:], skip_special_tokens=True)
                    self.matched = complete_object(content)
                    return self.matched

            boundary = ObjectBoundary()
            generation_options["stopping_criteria"] = StoppingCriteriaList([boundary])
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs, max_new_tokens=self.config["max_new_tokens"], do_sample=False,
                num_beams=1, use_cache=True, return_dict_in_generate=True, output_scores=True,
                **generation_options,
            )
        torch.cuda.synchronize()
        finished = time.monotonic()
        tokens = generated.sequences[0, inputs["input_ids"].shape[1]:]
        eos = self.model.generation_config.eos_token_id
        if isinstance(eos, int):
            eos = [eos]
        truncated = len(tokens) == self.config["max_new_tokens"] and int(tokens[-1]) not in (eos or [])
        if boundary is not None and boundary.matched:
            truncated = False
        raw = output_prefix + self.processor.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        logp, margins = [], []
        for token, score in zip(tokens.tolist(), generated.scores):
            values = score[0].float().log_softmax(dim=-1)
            top = values.topk(2).values.exp()
            logp.append(float(values[token]))
            margins.append(float(top[0] - top[1]))
        torch.cuda.synchronize()
        return {
            **asdict(parse(raw, truncated=truncated)),
            **({"object_stop": boundary.matched} if boundary is not None else {}),
            **({"output_prefix": output_prefix} if output_prefix else {}),
            "input_tokens": inputs["input_ids"].shape[1], "generated_tokens": len(tokens),
            "preprocess_seconds": prepared - started, "generation_seconds": finished - prepared,
            "elapsed_seconds": time.monotonic() - started,
            "gpu_peak_allocated": torch.cuda.max_memory_allocated(),
            "gpu_peak_reserved": torch.cuda.max_memory_reserved(),
            "mean_token_log_probability": sum(logp) / len(logp) if logp else None,
            "mean_token_probability_margin": sum(margins) / len(margins) if margins else None,
        }
