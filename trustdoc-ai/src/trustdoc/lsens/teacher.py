"""Teacher-forced log-probabilities of candidate field values (protocol-anomaly.md, S2 and S3). GPU job only.

The prompt (image plus the STYLES user turn) is run once per document; each candidate continuation
``{"field": "value"`` is scored on that cached prefix, which is then cropped back for the next candidate.
"""

import inspect
import json


def continuation(field, value):
    """Text of the continuation and the character span [start, end) that covers the value and its closing quote."""
    head = "{" + json.dumps(field) + ': "'
    body = json.dumps(value, ensure_ascii=False)[1:-1]
    return head + body + '"', (len(head), len(head) + len(body) + 1)


def covered(offsets, span):
    """Indices of tokens whose character span overlaps ``span``."""
    start, end = span
    return [i for i, (a, b) in enumerate(offsets) if b > start and a < end]


def mean_logprob(token_logprobs, indices):
    chosen = [token_logprobs[i] for i in indices]
    return sum(chosen) / len(chosen) if chosen else None


class Scorer:
    def __init__(self, model):
        self.model, self.torch = model, model.torch
        self.processor, self.tokenizer = model.processor, model.processor.tokenizer
        parameters = inspect.signature(model.model.forward).parameters
        self.keep = {"logits_to_keep": 1} if "logits_to_keep" in parameters else {}
        self.device = next(model.model.parameters()).device
        # Same as the STYLES runner on the GPU (BF16 inputs); the model's own dtype elsewhere (CPU tests).
        self.dtype = getattr(model, "dtype", None) or (self.torch.bfloat16 if self.device.type == "cuda"
                                                        else model.model.dtype)

    def prefix(self, image, text):
        torch = self.torch
        conversation = [[{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": text}]}]]
        batch = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=True,
                                                   return_dict=True, return_tensors="pt")
        batch = {k: (v.to(self.device, dtype=self.dtype) if torch.is_floating_point(v) else v.to(self.device))
                 for k, v in batch.items()}
        with torch.inference_mode():
            out = self.model.model(**batch, use_cache=True, **self.keep)
        return {"cache": out.past_key_values, "length": batch["input_ids"].shape[1],
                "last": torch.log_softmax(out.logits[0, -1].float(), dim=-1)}

    def token_logprobs(self, state, text):
        """Log-probability of every token of ``text`` after the cached prefix, with the tokens' character offsets."""
        torch = self.torch
        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded["input_ids"]
        length = state["length"]
        tensor = torch.tensor([ids], device=self.device)
        with torch.inference_mode():
            out = self.model.model(input_ids=tensor, past_key_values=state["cache"],
                                   attention_mask=torch.ones((1, length + len(ids)), dtype=torch.long, device=self.device),
                                   cache_position=torch.arange(length, length + len(ids), device=self.device),
                                   use_cache=True)
            logits = torch.log_softmax(out.logits[0].float(), dim=-1)
        state["cache"].crop(length)
        values, argmax = [], []
        for i, token in enumerate(ids):
            row = state["last"] if i == 0 else logits[i - 1]
            values.append(float(row[token]))
            argmax.append(int(row.argmax()) == token)
        return values, argmax, encoded["offset_mapping"]

    def candidate(self, state, field, value):
        text, span = continuation(field, value)
        values, _, offsets = self.token_logprobs(state, text)
        indices = covered(offsets, span)
        return {"logprob": mean_logprob(values, indices), "tokens": len(indices)}

    def argmax_share(self, state, raw):
        """Share of the model's own stored answer tokens that are the argmax when the answer is scored in full."""
        _, argmax, _ = self.token_logprobs(state, raw)
        return sum(argmax) / len(argmax) if argmax else None
