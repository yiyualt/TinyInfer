"""在 CUDA 上验证固定批次、逐行结束和 Qwen 批量生成结果。"""

import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from generate import generate, generate_batch


class NumberTokenizer:
    eos_token_id = 9
    pad_token_id = None

    def encode(self, text):
        return [int(token) for token in text.split()]

    def decode(self, ids, skip_special_tokens):
        return " ".join(map(str, ids))


class CountingModel(torch.nn.Module):
    """每个 token 预测下一个数字，9 之后回到 0。记录实际收到的批次。"""

    def __init__(self):
        super().__init__()
        scores = torch.eye(10, device="cuda").roll(shifts=1, dims=1)
        self.transitions = torch.nn.Embedding.from_pretrained(scores)
        self.generation_config = SimpleNamespace(eos_token_id=[9, 7])
        self.calls = []

    def forward(self, input_ids, attention_mask, position_ids, past_key_values,
                use_cache, logits_to_keep):
        self.calls.append((
            input_ids.tolist(), attention_mask.tolist(), position_ids.tolist(), past_key_values,
        ))
        width = (past_key_values or 0) + input_ids.shape[1]
        return SimpleNamespace(
            logits=self.transitions(input_ids[:, -logits_to_keep:]),
            past_key_values=width if use_cache else None,
        )


class StaticBatchTests(unittest.TestCase):
    def setUp(self):
        self.model = CountingModel()
        self.tokenizer = NumberTokenizer()

    def test_mixed_lengths_and_independent_eos(self):
        answers = generate_batch(self.model, self.tokenizer, ["8", "9 0 4"], 8)
        self.assertEqual(answers, ["", "5 6"])
        # 第一行第一步遇到 EOS，后两步仍占同一行。第二行开头的 9 是真实输入。
        self.assertEqual(self.model.calls, [
            ([[9, 9, 8], [9, 0, 4]], [[0, 0, 1], [1, 1, 1]], [[0, 0, 0], [0, 1, 2]], None),
            ([[9], [5]], [[0, 0, 1, 1], [1, 1, 1, 1]], [[1], [3]], 3),
            ([[9], [6]], [[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], [[2], [4]], 4),
        ])

    def test_short_row_continues_until_budget(self):
        self.assertEqual(generate_batch(self.model, self.tokenizer, ["1", "0 8"], 2), ["2 3", ""])
        self.assertEqual(generate(self.model, self.tokenizer, "1", 2), "2 3")

    def test_empty_batch_and_zero_budget_skip_forward(self):
        self.assertEqual(generate_batch(self.model, self.tokenizer, [], 2), [])
        self.assertEqual(generate_batch(self.model, self.tokenizer, ["1", "2"], 0), ["", ""])
        self.assertEqual(self.model.calls, [])

    def test_invalid_budget_or_empty_token_sequence(self):
        with self.assertRaises(ValueError):
            generate_batch(self.model, self.tokenizer, ["1"], -1)
        with self.assertRaises(ValueError):
            generate_batch(self.model, self.tokenizer, ["1", ""], 2)


class QwenBatchTests(unittest.TestCase):
    @torch.inference_mode()
    def test_matches_individual_greedy_token_ids(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        model_dir = Path(os.environ.get(
            "TINYINFER_MODEL_DIR", "/root/autodl-tmp/01模型权重/01Qwen2.5-Math-7B"
        ))
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, dtype="auto", local_files_only=True
        ).to("cuda").eval()
        prompts = [
            "1 + 1 =",
            "Copy exactly.\nInput: Fish can swim.\nOutput: Fish can swim.\nInput: The sky is blue.\nOutput:",
        ]
        # 逐条调用 Transformers 的贪心生成，在解码为字符串之前比较新增 token ID。
        eos_ids = model.generation_config.eos_token_id
        if eos_ids is None:
            eos_ids = tokenizer.eos_token_id
        stop_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or [])
        config = GenerationConfig(
            do_sample=False, max_new_tokens=6, eos_token_id=eos_ids,
            pad_token_id=tokenizer.pad_token_id,
        )
        expected_ids = []
        for prompt in prompts:
            inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
            output = model.generate(**inputs, generation_config=config)
            new_ids = output[0, inputs.input_ids.shape[1]:].tolist()
            if new_ids and new_ids[-1] in stop_ids:
                new_ids.pop()
            expected_ids.append(new_ids)

        with patch.object(tokenizer, "decode", wraps=tokenizer.decode) as decode:
            answers = generate_batch(model, tokenizer, prompts, config.max_new_tokens)
        self.assertEqual([call.args[0] for call in decode.call_args_list], expected_ids)
        self.assertEqual(answers, [tokenizer.decode(ids, skip_special_tokens=True) for ids in expected_ids])


if __name__ == "__main__":
    unittest.main()
