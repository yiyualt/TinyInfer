"""在 CUDA 上用 Qwen 验证生成结果和每步传入的 KV Cache。"""

import os
import unittest
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from generate import generate


class QwenKVCacheTests(unittest.TestCase):
    def test_sentence_with_incremental_decode(self):
        self.assertTrue(torch.cuda.is_available(), "这条测试需要 CUDA GPU")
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
        prompt_length = len(tokenizer.encode(prompt))
        budget = len(tokenizer.encode(" " + expected, add_special_tokens=False))

        # 每次前向开始前，记录 (本轮输入长度, 已缓存的前缀长度)。
        steps = []

        def record_step(module, args, kwargs):
            cache = kwargs["past_key_values"]
            cached_length = 0 if cache is None else int(cache.get_seq_length())
            steps.append((kwargs["input_ids"].shape[1], cached_length))

        with model.register_forward_pre_hook(record_step, with_kwargs=True):
            actual = generate(model, tokenizer, prompt, max_new_tokens=budget).strip()

        print(f"\n预期句子：{expected}\n实际生成：{actual}")
        self.assertEqual(actual, expected)
        expected_steps = [(prompt_length, 0)]
        for i in range(budget - 1):
            expected_steps.append((1, prompt_length + i))
        self.assertEqual(steps, expected_steps)


if __name__ == "__main__":
    unittest.main()
