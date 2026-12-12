"""CUDA 服务器测试。使用数字模型和小型 Qwen2，均无需下载权重。"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from generate import Scheduler, generate_batch


class NumberTokenizer:
    eos_token_id = 9
    pad_token_id = None

    def encode(self, text):
        return [int(word) for word in text.split()]

    def decode(self, ids, skip_special_tokens):
        return " ".join(map(str, ids))


class CountingModel(torch.nn.Module):
    """两层分别写入可辨认的 K、V，并记录注意力实际读到的 token。"""

    def __init__(self):
        super().__init__()
        self.scores = torch.nn.Embedding.from_pretrained(torch.eye(10, device="cuda").roll(1, dims=1))
        self.config = SimpleNamespace(num_hidden_layers=2, hidden_size=1,
                                      num_attention_heads=1, num_key_value_heads=1)
        self.generation_config = SimpleNamespace(eos_token_id=9)
        self.histories = []

    def forward(self, input_ids, attention_mask, position_ids, past_key_values, use_cache, logits_to_keep):
        for layer in range(2):
            keys = (input_ids + 10 * layer).float()[:, None, :, None]
            values = (2 * input_ids + position_ids + 20 * layer).float()[:, None, :, None]
            keys, values = past_key_values.update(keys, values, layer)
            histories = []
            for row, valid in enumerate(attention_mask):
                tokens = keys[row, 0, valid, 0] - 10 * layer
                positions = torch.arange(len(tokens), device=tokens.device)
                torch.testing.assert_close(values[row, 0, valid, 0], 2 * tokens + positions + 20 * layer)
                histories.append(tokens.int().tolist())
            if layer == 0:
                self.histories.append(histories)
            else:
                assert self.histories[-1] == histories
        return SimpleNamespace(logits=self.scores(input_ids[:, -logits_to_keep:]))


class BlockTests(unittest.TestCase):
    def setUp(self):
        self.model = CountingModel()
        self.tokenizer = NumberTokenizer()

    def scheduler(self, blocks):
        return Scheduler(self.model, self.tokenizer, max_batch_size=2, block_size=2, num_blocks=blocks)

    def test_noncontiguous_blocks_reuse_and_real_kv(self):
        engine = self.scheduler(6)
        pool = engine.pool
        address = pool.storage.data_ptr()
        a = engine.add_request("1", 5)
        b = engine.add_request("5", 3)
        self.assertEqual(engine.step(), {})
        self.assertEqual((pool.block_table(a), pool.block_table(b)), ((0,), (1,)))
        self.assertEqual(engine.step(), {})
        self.assertEqual(pool.num_free_blocks, 4)  # 每条序列的第二个 token 写入原块。
        self.assertEqual(engine.step(), {b: "6 7 8"})
        self.assertEqual(pool.block_table(a), (0, 2))
        self.assertEqual(pool.block_table(b), ())
        c = engine.add_request("4", 2)
        self.assertEqual(engine.step(), {})
        self.assertEqual(pool.block_table(c), (1,))  # B 归还的块在 A 仍运行时交给 C。
        self.assertEqual(engine.step(), {a: "2 3 4 5 6", c: "5 6"})
        self.assertEqual(self.model.histories[-1], [[1, 2, 3, 4, 5], [4, 5]])
        self.assertEqual(pool.num_free_blocks, 6)
        self.assertEqual(pool.storage.data_ptr(), address)

    def test_capacity_wait_and_eos_release(self):
        engine = self.scheduler(2)
        a = engine.add_request("1 2", 3)
        b = engine.add_request("8", 2)
        self.assertEqual(engine.step(), {})
        self.assertEqual(engine.pool.block_table(b), ())  # 有空行，块预算仍需留给 A。
        self.assertEqual(engine.step(), {})
        self.assertEqual(engine.step(), {a: "3 4 5"})
        self.assertEqual(engine.step(), {b: ""})
        self.assertFalse(engine.has_work)
        self.assertEqual(engine.pool.num_free_blocks, 2)

    def test_failed_step_rolls_back_new_blocks_and_can_retry(self):
        engine = self.scheduler(3)
        a = engine.add_request("1 2", 3)
        self.assertEqual(engine.step(), {})
        before = engine.pool.storage[:, :, 0].clone()
        b = engine.add_request("8", 1)
        with patch.object(self.tokenizer, "decode", side_effect=RuntimeError("重试")):
            with self.assertRaisesRegex(RuntimeError, "重试"):
                engine.step()
        self.assertEqual(engine.pool.num_free_blocks, 2)
        self.assertEqual((engine.pool.block_table(a), engine.pool.block_table(b)), ((0,), ()))
        torch.testing.assert_close(engine.pool.storage[:, :, 0], before)
        self.assertEqual(engine.step(), {b: ""})
        self.assertEqual(engine.step(), {a: "3 4 5"})
        self.assertEqual(engine.pool.num_free_blocks, 3)

    def test_reject_oversize_and_zero_budget(self):
        engine = self.scheduler(1)
        with self.assertRaisesRegex(ValueError, "容量"):
            engine.add_request("1 2", 2)
        empty = engine.add_request("", 0)
        self.assertEqual(engine.step(), {empty: ""})
        self.assertFalse(self.model.histories)
        self.assertEqual(engine.pool.num_free_blocks, 1)

    def test_exhausted_pool_keeps_existing_owners(self):
        pool = self.scheduler(2).pool
        with pool.reserve_step({10: 2}):
            pass
        with self.assertRaises(MemoryError):
            with pool.reserve_step({11: 2, 12: 2}):
                self.fail("块数不足时应在前向之前报告")
        self.assertEqual(pool.block_table(10), (0,))
        self.assertEqual((pool.block_table(11), pool.block_table(12)), ((), ()))
        self.assertEqual(pool.num_free_blocks, 1)


class QwenTests(unittest.TestCase):
    @torch.inference_mode()
    def test_matches_transformers_greedy_token_ids(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM

        torch.manual_seed(11)
        config = Qwen2Config(vocab_size=32, hidden_size=32, intermediate_size=64,
                             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                             eos_token_id=None, pad_token_id=0, bos_token_id=1)
        model = Qwen2ForCausalLM(config).to("cuda").eval()
        tokenizer = NumberTokenizer()
        tokenizer.eos_token_id = None
        prompts = ["1 2 3", "4", "6 7"]
        actual = generate_batch(model, tokenizer, prompts, 5, max_batch_size=2, block_size=2, num_blocks=8)
        expected = []
        for prompt in prompts:
            ids = torch.tensor([tokenizer.encode(prompt)], device="cuda")
            result = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=5, do_sample=False)
            expected.append(tokenizer.decode(result[0, ids.shape[1]:].tolist(), skip_special_tokens=True))
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
