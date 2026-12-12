"""在 CUDA 上验证投机解码的整段接受、拒绝回退和终止条件。"""

import os
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from generate import generate


class NumberTokenizer:
    eos_token_id = 9

    def encode(self, text, return_tensors):
        return torch.tensor([[int(x) for x in text.split()]], dtype=torch.long)

    def decode(self, ids, skip_special_tokens):
        return " ".join(map(str, ids))


class HistoryCache:
    def __init__(self):
        self.tokens = []

    def get_seq_length(self):
        return len(self.tokens)

    def crop(self, length):
        del self.tokens[length:]


class ScriptedModel(torch.nn.Module):
    """完整前缀正确才预测下一个数字；残留的错误草稿会改变预测。"""

    def __init__(self, overrides=None):
        super().__init__()
        self.embedding = torch.nn.Embedding(10, 1, device="cuda")
        self.generation_config = SimpleNamespace(eos_token_id=9)
        self.next_token = {tuple(range(i)): i for i in range(1, 7)}
        self.next_token.update(overrides or {})
        self.calls = []

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids, past_key_values, use_cache, logits_to_keep):
        cache = past_key_values if past_key_values is not None else HistoryCache()
        ids = input_ids[0].tolist()
        self.calls.append((tuple(cache.tokens), tuple(ids)))
        predictions = []
        for token_id in ids:
            cache.tokens.append(token_id)
            predictions.append(self.next_token.get(tuple(cache.tokens), 9))
        chosen = input_ids.new_tensor(predictions[-logits_to_keep:]).view(1, -1, 1)
        logits = torch.full((1, chosen.shape[1], 10), -torch.inf, device=input_ids.device)
        logits.scatter_(-1, chosen, 0.0)
        return SimpleNamespace(logits=logits, past_key_values=cache)


class SpeculativeTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = NumberTokenizer()
        self.target = ScriptedModel()

    def test_full_match_verifies_a_block_and_emits_bonus(self):
        text = generate(self.target, self.tokenizer, "0", 6, draft_model=ScriptedModel(), draft_tokens=2)
        self.assertEqual(text, "1 2 3 4 5 6")
        self.assertEqual(self.target.calls, [((), (0, 1, 2)), ((0, 1, 2), (3, 4, 5))])

    def test_rejection_discards_stale_cache_and_continues(self):
        draft = ScriptedModel({(0, 1): 7, (0, 1, 2, 3, 4): 8})
        text = generate(self.target, self.tokenizer, "0", 6, draft_model=draft, draft_tokens=3)
        self.assertEqual(text, "1 2 3 4 5 6")
        self.assertEqual(self.target.calls[1], ((0, 1), (2, 3, 4, 8)))
        self.assertIn(((0, 1), (2,)), draft.calls)

    def test_target_eos_stops_inside_a_block(self):
        target = ScriptedModel({(0, 1): 9})
        text = generate(target, self.tokenizer, "0", 8, draft_model=ScriptedModel(), draft_tokens=3)
        self.assertEqual(text, "1")
        self.assertEqual(len(target.calls), 1)

    def test_rejected_draft_eos_does_not_terminate_sampling(self):
        draft = ScriptedModel({(0,): 9})
        text = generate(self.target, self.tokenizer, "0", 4, draft_model=draft, temperature=1.0, seed=42)
        self.assertEqual(text, "1 2 3 4")

    def test_single_remaining_token_needs_only_target(self):
        draft = ScriptedModel()
        self.assertEqual(generate(self.target, self.tokenizer, "0", 1, draft_model=draft), "1")
        self.assertEqual(draft.calls, [])


class QwenSentenceTests(unittest.TestCase):
    def test_generates_the_sky_is_blue(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_dir = Path(os.environ.get(
            "TINYINFER_MODEL_DIR", "/root/autodl-tmp/01模型权重/01Qwen2.5-Math-7B"
        ))
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, dtype="auto", local_files_only=True
        ).to("cuda")
        prompt = (
            "Copy each sentence exactly.\n"
            "Input: Birds can fly.\nOutput: Birds can fly.\n"
            "Input: Fish can swim.\nOutput: Fish can swim.\n"
            "Input: The sky is blue.\nOutput:"
        )
        expected = "The sky is blue."
        budget = len(tokenizer.encode(" " + expected, add_special_tokens=False))
        # 功能测试复用一份 7B 权重，两次前向各自维护 KV Cache。
        actual = generate(model, tokenizer, prompt, budget, draft_model=model, draft_tokens=2)
        print(prompt + actual)
        self.assertEqual(actual.strip(), expected)


if __name__ == "__main__":
    unittest.main()
