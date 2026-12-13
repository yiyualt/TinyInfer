"""用 torchrun 启动；各 rank 对比同一份完整注意力和单卡 Qwen2 参考结果。"""

import os
import unittest

import torch
import torch.distributed as dist
from transformers import Qwen2Config, Qwen2ForCausalLM

from generate import ContextParallel, cuda_group, decode_attention, generate, prefill_attention


class NumberTokenizer:
    eos_token_id = None

    def encode(self, text):
        return list(map(int, text.split()))

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(map(str, ids))


@unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA")
class ContextParallelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.group = cuda_group()
        cls.device = cls.group.__enter__()
        cls.addClassCleanup(cls.group.__exit__, None, None, None)
        cls.world = dist.get_world_size() if dist.is_initialized() else 1
        cls.rank = dist.get_rank() if dist.is_initialized() else 0
        if int(os.environ.get("WORLD_SIZE", "1")) != cls.world:
            raise RuntimeError("CP 进程组没有按 torchrun 配置启动")
        torch.manual_seed(13)
        cfg = Qwen2Config(vocab_size=64, hidden_size=64, intermediate_size=96,
                          num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                          eos_token_id=None, max_position_embeddings=2048)
        cfg._attn_implementation = "eager"
        cls.model = Qwen2ForCausalLM(cfg).to(cls.device).eval()
        cls.tok = NumberTokenizer()

    def test_prefill_matches_dense_causal_attention(self):
        # 不同位置/头使用不同数据，检查交换顺序、GQA 分组和跨卡因果遮罩。
        n = 6
        rng = torch.Generator().manual_seed(17)
        q, k, v = [torch.randn(n, h, 8, generator=rng).to(self.device) for h in (4, 2, 2)]
        width = n // self.world
        local = slice(self.rank * width, (self.rank + 1) * width)
        actual = prefill_attention(q[local], k[local], v[local], 8 ** -0.5, self.world)
        scores = q.transpose(0, 1) @ k.repeat_interleave(2, dim=1).permute(1, 2, 0) * (8 ** -0.5)
        future = torch.ones(n, n, dtype=torch.bool, device=self.device).triu(1)
        weights = scores.masked_fill(future, -torch.inf).softmax(-1)
        expected = (weights @ v.repeat_interleave(2, dim=1).transpose(0, 1)).transpose(0, 1)
        torch.testing.assert_close(actual, expected[local], rtol=2e-5, atol=2e-5)

    def test_global_softmax_and_empty_decode_shard(self):
        # 所有 score 都在 1000 左右；直接 exp 或平均各卡局部 softmax 会算错。
        q = torch.tensor([[[1000., 1.], [1000., -1.]]], device=self.device)
        k = torch.tensor([[[1., -2.], [1., 1.], [1., 2.]]], device=self.device)
        v = torch.tensor([[[0., 9.], [3., 1.], [7., 2.]]], device=self.device)
        for n in (1, 3):
            local_k = k[:, self.rank:n:self.world]
            local_v = v[:, self.rank:n:self.world]
            actual = decode_attention(q, local_k, local_v, 1.0, self.world)
            expected = (q @ k[:, :n].transpose(1, 2)).softmax(-1) @ v[:, :n]
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    @torch.inference_mode()
    def test_sharded_kv_logits_and_generated_tokens_match_qwen(self):
        for n in (1, 7, 1025):
            with self.subTest(prompt_tokens=n):
                prompt = [(i * 7 + 1) % 64 for i in range(n)]
                engine = ContextParallel(self.model, n, max_new_tokens=4)
                local_logits = engine.prefill(prompt)
                ids = torch.tensor([prompt], device=self.device)
                ref = self.model(input_ids=ids, use_cache=True, logits_to_keep=1)
                for step in range(4):
                    expected = ref.logits[0, -1]
                    # 生产代码只广播选中的 token；测试才广播完整 logits 做数值比较。
                    actual = local_logits if local_logits is not None else torch.empty_like(expected)
                    if self.world > 1:
                        dist.broadcast(actual, src=engine.logits_rank)
                    torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-5)
                    token = engine.greedy_token(local_logits)
                    self.assertEqual(token, expected.argmax().item())

                    # 统计各卡实际写入和分配的槽，全局每个位置都只占一份 KV。
                    counts = torch.tensor([engine.used, engine.kv.size(3)], device=self.device)
                    if self.world > 1:
                        dist.all_reduce(counts)
                    self.assertEqual(counts.tolist(), [n + step, n + 3])
                    extra = sum(i % self.world == self.rank for i in range(step))
                    layout_ok = torch.tensor(int(engine.used == engine.prompt_count + extra), device=self.device)
                    if self.world > 1:
                        dist.all_reduce(layout_ok, op=dist.ReduceOp.MIN)
                    self.assertEqual(layout_ok.item(), 1)
                    if step < 3:
                        local_logits = engine.decode(token)
                        ref = self.model(input_ids=torch.tensor([[token]], device=self.device),
                                         past_key_values=ref.past_key_values, use_cache=True, logits_to_keep=1)

    @torch.inference_mode()
    def test_generate_eos_and_context_limit(self):
        prompt = "2 3 5"
        ids = torch.tensor([self.tok.encode(prompt)], device=self.device)
        expected = self.model.generate(ids, attention_mask=torch.ones_like(ids),
                                       do_sample=False, max_new_tokens=4)[0, 3:].tolist()
        self.assertEqual(generate(self.model, self.tok, prompt, 4), self.tok.decode(expected))
        self.assertEqual(generate(self.model, self.tok, prompt, 1), self.tok.decode(expected[:1]))
        self.assertEqual(generate(self.model, self.tok, "", 0), "")
        with self.assertRaises(ValueError):
            generate(self.model, self.tok, "", 1)
        with self.assertRaisesRegex(ValueError, "上下文上限"):
            generate(self.model, self.tok, prompt, self.model.config.max_position_embeddings)
        old_eos = self.model.generation_config.eos_token_id
        try:
            self.model.generation_config.eos_token_id = expected[0]
            self.assertEqual(generate(self.model, self.tok, prompt, 4), "")
        finally:
            self.model.generation_config.eos_token_id = old_eos


if __name__ == "__main__":
    unittest.main()
