"""在 CUDA GPU 上测试生成循环，使用结果可预期的小模型。"""

import unittest
from types import SimpleNamespace

import torch

from generate import generate


class NumberTokenizer:
    """直接用空格分隔的数字表示 token，0 是 EOS。"""

    eos_token_id = 0

    def encode(self, text, return_tensors):
        return torch.tensor([[int(token) for token in text.split()]], dtype=torch.long)

    def decode(self, token_ids, skip_special_tokens):
        return " ".join(str(i) for i in token_ids if not skip_special_tokens or i != 0)


class CountingModel(torch.nn.Module):
    """每个位置的下一个 token 都遵循 0 → 1 → 2 → 3 → 4 → 0。"""

    def __init__(self):
        super().__init__()
        scores = torch.eye(5, device="cuda").roll(shifts=1, dims=1)
        self.transitions = torch.nn.Embedding.from_pretrained(scores)
        self.generation_config = SimpleNamespace(eos_token_id=None)
        self.calls = []
        self.input_devices = []

    def forward(self, input_ids, use_cache):
        self.calls.append((input_ids[0].tolist(), use_cache))
        self.input_devices.append(input_ids.device)
        return SimpleNamespace(logits=self.transitions(input_ids))


class GenerateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise RuntimeError("这些单测需要 CUDA，请在 GPU 服务器上运行。")

    def setUp(self):
        self.model = CountingModel()
        self.tokenizer = NumberTokenizer()

    def test_generates_only_new_tokens_and_recomputes_prefix(self):
        text = generate(self.model, self.tokenizer, "1 2", max_new_tokens=8)
        self.assertEqual(text, "3 4")
        device = self.model.transitions.weight.device
        self.assertEqual(device.type, "cuda")
        self.assertEqual(self.model.input_devices, [device] * 3)
        self.assertEqual(self.model.calls, [
            ([1, 2], False),
            ([1, 2, 3], False),
            ([1, 2, 3, 4], False),
        ])

    def test_length_limit_stops_generation_before_eos(self):
        text = generate(self.model, self.tokenizer, "1", max_new_tokens=2)
        self.assertEqual(text, "2 3")
        self.assertEqual(len(self.model.calls), 2)

    def test_immediate_eos_returns_empty_text(self):
        self.assertEqual(generate(self.model, self.tokenizer, "4"), "")
        self.assertEqual(len(self.model.calls), 1)

    def test_respects_multiple_model_stop_ids(self):
        self.model.generation_config.eos_token_id = [0, 3]
        self.assertEqual(generate(self.model, self.tokenizer, "1"), "2")

    def test_zero_budget_skips_model(self):
        self.assertEqual(generate(self.model, self.tokenizer, "1", max_new_tokens=0), "")
        self.assertEqual(self.model.calls, [])

    def test_rejects_negative_budget_and_empty_input(self):
        with self.assertRaises(ValueError):
            generate(self.model, self.tokenizer, "1", max_new_tokens=-1)
        with self.assertRaises(ValueError):
            generate(self.model, self.tokenizer, "")


if __name__ == "__main__":
    unittest.main()
