"""TinyInfer 第 14 步，在多张 GPU 上按专家拆分 Qwen2MoE 的推理。

使用 Transformers 4.57.x 和 Qwen2MoE 的 safetensors 权重，例如 Qwen1.5-MoE：
python -m torch.distributed.run --standalone --nproc-per-node=2 generate.py --model 模型目录 --prompt '你好'
同一进程组的所有 rank 共同处理同一条请求。直接用 python 启动时使用单卡。
"""

import argparse
import os

import torch
import torch.distributed as dist
from torch import nn
from transformers import AutoConfig, AutoTokenizer, Qwen2MoeForCausalLM
from transformers.models.qwen2_moe.modeling_qwen2_moe import Qwen2MoeSparseMoeBlock


class ExpertParallelMoE(nn.Module):
    def __init__(self, block, rank, world_size):
        super().__init__()
        self.gate = block.gate
        self.top_k = block.top_k
        self.norm_topk_prob = block.norm_topk_prob
        self.shared_expert = block.shared_expert
        self.shared_expert_gate = block.shared_expert_gate
        self.world_size = world_size
        # 保留全局专家编号，使本卡参数名与原始 checkpoint 一致。
        self.experts = nn.ModuleDict({
            str(i): block.experts[i] for i in range(rank, block.num_experts, world_size)
        })

    def forward(self, hidden_states):
        tokens = hidden_states.reshape(-1, hidden_states.shape[-1])
        router_logits = self.gate(tokens)
        probs = router_logits.softmax(dim=-1, dtype=torch.float32)
        weights, selected = probs.topk(self.top_k, dim=-1)
        if self.norm_topk_prob:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        weights = weights.to(tokens.dtype)

        routed = torch.zeros_like(tokens)
        for expert_id in selected.unique().tolist():
            key = str(expert_id)
            if key in self.experts:
                rows, slots = torch.where(selected == expert_id)
                output = self.experts[key](tokens[rows])
                routed.index_add_(0, rows, output * weights[rows, slots, None])

        # 即使本卡没有命中任何专家，也必须参与本层归约。
        if self.world_size > 1:
            dist.all_reduce(routed, op=dist.ReduceOp.SUM)
        shared = self.shared_expert(tokens) * self.shared_expert_gate(tokens).sigmoid()
        return (routed + shared).reshape_as(hidden_states), router_logits


class ExpertParallelQwen2Moe(Qwen2MoeForCausalLM):
    # Transformers 会跳过其他 rank 的专家权重。省略这些预期的额外键提示。
    _keys_to_ignore_on_load_unexpected = [r"\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)\.weight$"]

    def __init__(self, config):
        rank = dist.get_rank() if dist.is_initialized() else 0
        size = dist.get_world_size() if dist.is_initialized() else 1
        if not 1 <= config.num_experts_per_tok <= config.num_experts:
            raise ValueError("每个 token 选择的专家数必须在 1 到总专家数之间")
        if size > config.num_experts:
            raise ValueError("EP 进程数不能超过路由专家数")
        super().__init__(config)
        sparse_layers = [layer for layer in self.model.layers if isinstance(layer.mlp, Qwen2MoeSparseMoeBlock)]
        if not sparse_layers:
            raise ValueError("模型至少需要一层稀疏 MoE")
        # from_pretrained 在实际读取权重前调用构造函数，此时即可确定本卡需要的键。
        for layer in sparse_layers:
            layer.mlp = ExpertParallelMoE(layer.mlp, rank, size)


def load_model(model_path, device):
    config = AutoConfig.from_pretrained(model_path)
    if config.model_type != "qwen2_moe":
        raise ValueError(f"需要 qwen2_moe 权重，当前模型类型是 {config.model_type}")
    return ExpertParallelQwen2Moe.from_pretrained(
        model_path, config=config, dtype="auto", use_safetensors=True,
    ).to(device).eval()


@torch.inference_mode()
def generate(model, tokenizer, prompt: str, max_new_tokens: int = 32) -> str:
    """所有 rank 传入相同的提示词和长度预算，返回同一个贪心续写。"""
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens 必须非负")
    if max_new_tokens == 0:
        return ""
    device = model.get_input_embeddings().weight.device
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    if input_ids.shape[1] == 0:
        raise ValueError("prompt 编码后至少需要一个 token")
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    stop_ids = {eos} if isinstance(eos, int) else set(eos or [])

    model.eval()
    cache = None
    generated = []
    for _ in range(max_new_tokens):
        out = model(input_ids=input_ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        input_ids = out.logits[:, -1].argmax(dim=-1, keepdim=True)
        if dist.is_initialized() and dist.get_world_size() > 1:
            # 所有 rank 同时更新 KV 并在同一步遇到 EOS。
            dist.broadcast(input_ids, src=0)
        token_id = input_ids.item()
        if token_id in stop_ids:
            break
        generated.append(token_id)
    return tokenizer.decode(generated, skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.exit(1, "请在配有 CUDA GPU 的环境中运行。\n")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        dist.init_process_group("nccl")
    try:
        model = load_model(args.model, device)
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        answer = generate(model, tokenizer, args.prompt, args.max_new_tokens)
        if not dist.is_initialized() or dist.get_rank() == 0:
            print(answer)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
