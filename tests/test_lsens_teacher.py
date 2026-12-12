"""Teacher-forced scoring on a cached prompt must equal scoring in one uncached forward pass.

Tiny randomly initialised models are built from the real configs of the STYLES families (shrunk), with the real
cached processors, and run on the CPU. This checks the cache reuse, the cache crop between candidates and, for
Qwen3-VL, the multimodal rotary positions of the continuation. Skipped when the processors are not cached (CI).
"""

import importlib.util
import json
from pathlib import Path
import unittest

from PIL import Image

HUB = Path.home() / ".cache/huggingface/hub"
FAMILIES = {
    "qwen3vl": ("Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203"),
    "smolvlm2": ("HuggingFaceTB/SmolVLM2-2.2B-Instruct", "be92141c8d0ceb98596a923c308ac2bbb4a7c466"),
    "internvl": ("OpenGVLab/InternVL2_5-2B-MPO-hf", "7118a7ea7e78f25376c64f977ef81d8f48be64d5"),
    "llava_ov": ("llava-hf/llava-onevision-qwen2-7b-ov-hf", "0d50680527681998e456c7b78950205bedd8a068"),
}


def snapshot(repo, revision):
    path = HUB / f"models--{repo.replace('/', '--')}/snapshots/{revision}"
    return path if (path / "config.json").is_file() else None


def shrink(config):
    """Two layers, width 64, everything else as in the real config (vocabulary and special tokens unchanged)."""
    text = getattr(config, "text_config", None)
    for part in [p for p in (text, getattr(config, "vision_config", None)) if p is not None]:
        for name, value in (("num_hidden_layers", 2), ("depth", 2), ("hidden_size", 64), ("intermediate_size", 128),
                            ("num_attention_heads", 4), ("num_heads", 4), ("num_key_value_heads", 2),
                            ("head_dim", 16)):
            if hasattr(part, name):
                setattr(part, name, value)
    if text is not None and getattr(text, "rope_scaling", None) and "mrope_section" in text.rope_scaling:
        text.rope_scaling = dict(text.rope_scaling, mrope_section=[2, 3, 3])   # sums to head_dim / 2
    vision = getattr(config, "vision_config", None)
    if vision is not None:
        for name in ("out_hidden_size",):
            if hasattr(vision, name):
                setattr(vision, name, 64)
        if hasattr(vision, "deepstack_visual_indexes"):
            vision.deepstack_visual_indexes = [0]
        if hasattr(vision, "layer_types"):
            vision.layer_types = ["full_attention"] * 2
    if text is not None and hasattr(text, "layer_types"):
        text.layer_types = ["full_attention"] * 2
    if hasattr(config, "projector_hidden_act") and hasattr(config, "vision_feature_layer"):
        config.vision_feature_layer = -1
    return config


class Wrapper:
    """The attributes of trustdoc.styles.runner.Model that the Scorer uses."""

    def __init__(self, model, processor):
        import torch

        self.torch, self.model, self.processor = torch, model, processor


def build(repo, revision):
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    path = snapshot(repo, revision)
    config = shrink(AutoConfig.from_pretrained(path, local_files_only=True))
    for part in (config, getattr(config, "text_config", None), getattr(config, "vision_config", None)):
        if part is not None:
            part.torch_dtype = "float64"
            part.dtype = "float64"
    torch.manual_seed(0)
    model = AutoModelForImageTextToText.from_config(config).to(torch.float64).eval()
    for parameter in model.parameters():      # larger random weights make the output depend strongly on positions
        parameter.data.mul_(8.0)
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    return Wrapper(model, processor)


def reference(wrapper, image, prompt_text, continuation):
    """Log-probabilities of the continuation tokens from one forward pass over prompt + continuation, no cache."""
    import torch

    conversation = [[{"role": "user", "content": [{"type": "image", "image": image},
                                                   {"type": "text", "text": prompt_text}]}]]
    batch = wrapper.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=True,
                                                  return_dict=True, return_tensors="pt")
    batch = {k: (v.to(torch.float64) if torch.is_floating_point(v) else v) for k, v in batch.items()}
    ids = wrapper.processor.tokenizer(continuation, add_special_tokens=False)["input_ids"]
    length = batch["input_ids"].shape[1]
    batch["input_ids"] = torch.cat([batch["input_ids"], torch.tensor([ids])], dim=1)
    batch["attention_mask"] = torch.ones_like(batch["input_ids"])
    with torch.inference_mode():
        logits = wrapper.model(**batch).logits[0].log_softmax(-1)
    return [float(logits[length - 1 + i, token]) for i, token in enumerate(ids)]


class TeacherForcedTest(unittest.TestCase):
    def check(self, family):
        if importlib.util.find_spec("transformers") is None:
            self.skipTest("transformers not installed")
        repo, revision = FAMILIES[family]
        if snapshot(repo, revision) is None:
            self.skipTest(f"{repo} not cached")
        from trustdoc.lsens.teacher import Scorer, continuation

        wrapper = build(repo, revision)
        scorer = Scorer(wrapper)
        image = Image.new("RGB", (96, 128), "white")
        prompt = "Read the receipt and answer with JSON."
        state = scorer.prefix(image, prompt)
        for value in ("KFC Ltd", "2018-04-13", "KFC Ltd"):          # the repeat checks that the crop left no trace
            text, _ = continuation("company", value)
            cached, _, _ = scorer.token_logprobs(state, text)
            expected = reference(wrapper, image, prompt, text)
            self.assertEqual(len(cached), len(expected))
            for a, b in zip(cached, expected):
                self.assertAlmostEqual(a, b, places=4, msg=f"{family}: {value}")
        self.assertEqual(state["cache"].get_seq_length(), state["length"])
        # Negative control: the comparison must be able to fail. Shifting the continuation by one position
        # (prefix length off by one) must change the log-probabilities clearly.
        text, _ = continuation("company", "KFC Ltd")
        shifted = dict(state, length=state["length"] - 1)
        state["cache"].crop(state["length"] - 1)
        wrong, _, _ = scorer.token_logprobs(shifted, text)
        expected = reference(wrapper, image, prompt, text)
        self.assertGreater(max(abs(a - b) for a, b in zip(wrong, expected)), 1.0, f"{family}: test is insensitive")

    def test_qwen3vl(self):
        self.check("qwen3vl")

    def test_smolvlm2(self):
        self.check("smolvlm2")

    def test_internvl(self):
        self.check("internvl")

    def test_llava_onevision(self):
        self.check("llava_ov")


if __name__ == "__main__":
    unittest.main()
