"""在 CUDA 上用 Qwen 验证多回答采样。"""

import os
import unittest
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from generate import generate_many


class QwenSamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model_dir = Path(os.environ.get(
            "TINYINFER_MODEL_DIR", "/root/autodl-tmp/01模型权重/01Qwen2.5-Math-7B"
        ))
        cls.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        cls.model = AutoModelForCausalLM.from_pretrained(
            model_dir, dtype="auto", local_files_only=True
        ).to("cuda").eval()

    @torch.inference_mode()
    def test_draws_multiple_answers_from_one_seeded_stream(self):
        prompt = "A good name for a cat is"
        temperature = 1.2
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to("cuda")
        logits = self.model(input_ids=input_ids, use_cache=True).logits[:, -1, :]
        probs = torch.softmax(logits.float() / temperature, dim=-1)
        rng = torch.Generator(device=input_ids.device).manual_seed(42)
        expected = []
        for _ in range(4):
            token_id = torch.multinomial(probs, num_samples=1, generator=rng).item()
            expected.append(self.tokenizer.decode([token_id], skip_special_tokens=True))

        actual = generate_many(
            self.model, self.tokenizer, prompt, max_new_tokens=1,
            num_return_sequences=4, temperature=temperature, seed=42,
        )
        self.assertEqual(actual, expected)

    def test_each_answer_starts_from_the_original_prompt(self):
        prompt = (
            "Copy each sentence exactly.\n"
            "Input: Birds can fly.\nOutput: Birds can fly.\n"
            "Input: Fish can swim.\nOutput: Fish can swim.\n"
            "Input: The sky is blue.\nOutput:"
        )
        expected = "The sky is blue."
        budget = len(self.tokenizer.encode(" " + expected, add_special_tokens=False))
        answers = generate_many(
            self.model, self.tokenizer, prompt, max_new_tokens=budget,
            num_return_sequences=2, temperature=0,
        )
        self.assertEqual([answer.strip() for answer in answers], [expected, expected])


if __name__ == "__main__":
    unittest.main()
