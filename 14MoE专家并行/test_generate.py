"""python -m unittest -v。在双 GPU 上使用 NCCL，在 CPU 上使用双进程 Gloo。"""

import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from transformers import Qwen2Config, Qwen2MoeConfig, Qwen2MoeForCausalLM

from generate import ExpertParallelMoE, generate, load_model


class NumberTokenizer:
    eos_token_id = None

    def encode(self, prompt, return_tensors):
        return torch.tensor([[int(word) for word in prompt.split()]], dtype=torch.long)

    def decode(self, ids, skip_special_tokens):
        return " ".join(map(str, ids))


def check_two_ranks(rank, checkpoint, rendezvous, backend):
    torch.set_num_threads(1)
    device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
    if backend == "nccl":
        torch.cuda.set_device(device)
    dist.init_process_group(backend, init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=90))
    try:
        with torch.inference_mode():
            check_experts_and_generation(rank, checkpoint, device)
    finally:
        dist.destroy_process_group()


def check_experts_and_generation(rank, checkpoint, device):
    reference = Qwen2MoeForCausalLM.from_pretrained(checkpoint).to(device).eval()
    model = load_model(checkpoint, device)
    check = unittest.TestCase()

    # 五个专家按全局编号交错分给两卡。逐个核对本 rank 实际加载的参数。
    ref_weights = dict(reference.named_parameters())
    expected_keys = {
        key for key in ref_weights
        if ".experts." not in key or int(key.split(".experts.")[1].split(".")[0]) % 2 == rank
    }
    check.assertEqual(set(dict(model.named_parameters())), expected_keys)
    for key, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, ref_weights[key], rtol=0, atol=0)
    check.assertIsInstance(model.model.layers[0].mlp, ExpertParallelMoE)
    check.assertNotIsInstance(model.model.layers[1].mlp, ExpertParallelMoE)

    block, original = model.model.layers[0].mlp, reference.model.layers[0].mlp
    for normalize in (False, True):
        block.norm_topk_prob = original.norm_topk_prob = normalize
        # 第一组只命中 rank 0 的两个专家，第二组让同一 token 同时命中两卡。
        for scores in ([5, 0, 4, 1, 2], [5, 4, 3, 2, 1]):
            for gate in (block.gate, original.gate):
                gate.weight.zero_()
                gate.weight[:, 0] = gate.weight.new_tensor(scores)
            hidden = block.gate.weight.new_ones(1, 3, model.config.hidden_size)
            actual, actual_router = block(hidden)
            expected, expected_router = original(hidden)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
            torch.testing.assert_close(actual_router, expected_router)

    tokenizer = NumberTokenizer()
    prompt = "1 2 3 4"
    ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    past = ref_past = None
    expected_ids = []
    for _ in range(4):
        out = model(input_ids=ids, use_cache=True, past_key_values=past)
        ref = reference(input_ids=ids, use_cache=True, past_key_values=ref_past)
        torch.testing.assert_close(out.logits, ref.logits, rtol=1e-4, atol=1e-6)
        past, ref_past = out.past_key_values, ref.past_key_values
        ids = ref.logits[:, -1].argmax(dim=-1, keepdim=True)
        expected_ids.append(ids.item())
    check.assertEqual(generate(model, tokenizer, prompt, 4), tokenizer.decode(expected_ids, True))
    model.generation_config.eos_token_id = [expected_ids[0], model.config.vocab_size - 1]
    check.assertEqual(generate(model, tokenizer, prompt, 4), "")
    check.assertEqual(generate(model, tokenizer, prompt, 0), "")


class ExpertParallelTests(unittest.TestCase):
    def test_checkpoint_routing_and_cached_decode_on_two_ranks(self):
        torch.manual_seed(2026)
        config = Qwen2MoeConfig(
            vocab_size=32, hidden_size=32, intermediate_size=48, num_hidden_layers=3,
            num_attention_heads=4, num_key_value_heads=2, num_experts=5,
            num_experts_per_tok=2, moe_intermediate_size=16, shared_expert_intermediate_size=24,
            mlp_only_layers=[1], max_position_embeddings=64, eos_token_id=None,
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "01测试权重"
            Qwen2MoeForCausalLM(config).save_pretrained(checkpoint, max_shard_size="64KB")
            rendezvous = (Path(directory) / "进程组").as_uri()
            backend = "nccl" if torch.cuda.device_count() >= 2 else "gloo"
            mp.spawn(check_two_ranks, args=(checkpoint, rendezvous, backend), nprocs=2)

    def test_rejects_dense_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            Qwen2Config().save_pretrained(directory)
            with self.assertRaisesRegex(ValueError, "qwen2_moe"):
                load_model(directory, "cpu")


if __name__ == "__main__":
    unittest.main()
