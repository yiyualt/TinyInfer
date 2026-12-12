"""在 CUDA 服务器上验证逐轮准入、KV 历史和真实模型的生成结果。"""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from generate import generate_batch
from scheduler import Scheduler


class NumberTokenizer:
    eos_token_id = 9
    pad_token_id = None

    def encode(self, text):
        return [int(value) for value in text.split()]

    def decode(self, ids, skip_special_tokens):
        return " ".join(map(str, ids))


class CountingModel(torch.nn.Module):
    """预测下一个数字，并记录每行实际读到的 KV 历史。"""

    def __init__(self):
        super().__init__()
        self.scores = torch.nn.Embedding.from_pretrained(torch.eye(10, device="cuda").roll(1, dims=1))
        self.generation_config = SimpleNamespace(eos_token_id=[9, 7])
        self.calls = []

    def forward(self, input_ids, attention_mask, position_ids, past_key_values, use_cache, logits_to_keep):
        phase = "decode" if past_key_values.get_seq_length() else "prefill"
        keys = input_ids[:, None, :, None]
        values = (2 * input_ids + position_ids)[:, None, :, None]
        keys, values = past_key_values.update(keys, values, 0)
        histories = []
        for row, valid in enumerate(attention_mask.bool()):
            history = keys[row, 0, valid, 0]
            positions = torch.arange(len(history), device=history.device)
            torch.testing.assert_close(values[row, 0, valid, 0], 2 * history + positions)
            histories.append(history.tolist())
        self.calls.append((phase, input_ids.shape[1], histories))
        return SimpleNamespace(logits=self.scores(input_ids[:, -logits_to_keep:]), past_key_values=past_key_values)


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.model = CountingModel()
        self.tokenizer = NumberTokenizer()
        self.engine = Scheduler(self.model, self.tokenizer, max_batch_size=2)

    def test_arrival_between_steps_and_cache_after_row_moves(self):
        a = self.engine.add_request("8")       # 第一步即遇到 EOS
        b = self.engine.add_request("9 1", 3)
        self.assertEqual(self.engine.step(), {a: ""})
        c = self.engine.add_request("3", 2)    # B 还在运行时提交 C
        self.assertEqual(self.engine.step(), {})
        self.assertEqual(self.engine.step(), {b: "2 3 4", c: "4 5"})
        self.assertFalse(self.engine.has_work)
        self.assertEqual(self.model.calls, [
            ("prefill", 2, [[8], [9, 1]]),
            ("decode", 1, [[9, 1, 2]]),
            ("prefill", 1, [[3]]),
            ("decode", 1, [[9, 1, 2, 3], [3, 4]]),
        ])

    def test_capacity_fifo_and_ordered_return(self):
        answers = generate_batch(self.model, self.tokenizer, ["1", "6", "3", "8"], 3,
                                 max_batch_size=2)
        self.assertEqual(answers, ["2 3 4", "", "4 5 6", ""])
        prefills = [histories for phase, _, histories in self.model.calls if phase == "prefill"]
        self.assertEqual(prefills, [[[1], [6]], [[3]], [[8]]])

    def test_idle_zero_budget_and_invalid_input(self):
        self.assertEqual(self.engine.step(), {})
        empty = self.engine.add_request("", 0)
        self.assertEqual(self.engine.step(), {empty: ""})
        self.assertEqual(self.model.calls, [])
        with self.assertRaises(ValueError):
            self.engine.add_request("", 1)
        with self.assertRaises(ValueError):
            self.engine.add_request("1", -1)
        with self.assertRaises(ValueError):
            Scheduler(self.model, self.tokenizer, 0)

    def test_retry_keeps_running_cache_and_waiting_request(self):
        b = self.engine.add_request("1", 3)
        self.engine.step()
        c = self.engine.add_request("8")
        with patch.object(self.tokenizer, "decode", side_effect=RuntimeError("解码失败")):
            with self.assertRaisesRegex(RuntimeError, "解码失败"):
                self.engine.step()
        self.assertEqual(self.engine.step(), {c: ""})
        self.assertEqual(self.engine.step(), {b: "2 3 4"})
        self.assertFalse(self.engine.has_work)


class QwenTests(unittest.TestCase):
    @torch.inference_mode()
    def test_matches_individual_greedy_generation(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        path = os.environ.get("TINYINFER_MODEL_DIR", "/root/autodl-tmp/01模型权重/01Qwen2.5-Math-7B")
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(path, dtype="auto", local_files_only=True).to("cuda").eval()
        engine = Scheduler(model, tokenizer, max_batch_size=2)
        prompts = ["2 + 2 =", "The capital of France is", "1 + 1 ="]
        budgets = [1, 5, 3]
        ids = [engine.add_request(text, budget) for text, budget in zip(prompts, budgets)]
        answers = {}
        while engine.has_work:
            answers.update(engine.step())
        for request_id, text, budget in zip(ids, prompts, budgets):
            inputs = tokenizer(text, return_tensors="pt").to("cuda")
            config = GenerationConfig(do_sample=False, max_new_tokens=budget,
                                      eos_token_id=sorted(engine.stop_ids), pad_token_id=engine.pad_id)
            output = model.generate(**inputs, generation_config=config)
            new_ids = output[0, inputs.input_ids.shape[1]:].tolist()
            if new_ids and new_ids[-1] in engine.stop_ids:
                new_ids.pop()
            self.assertEqual(answers[request_id], tokenizer.decode(new_ids, skip_special_tokens=True))


if __name__ == "__main__":
    unittest.main()
