"""TinyInfer 第一步：单 GPU 贪心解码，每轮都计算完整前缀。"""

import argparse

import torch


@torch.inference_mode()
def generate(model, tokenizer, prompt: str, max_new_tokens: int = 32) -> str:
    """用已放到一张 CUDA GPU 的因果语言模型生成续写。"""
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens 必须大于或等于 0")
    if max_new_tokens == 0:
        return ""

    device = next(model.parameters()).device
    if device.type != "cuda":
        raise ValueError("generate 需要 CUDA 上的模型，请先调用 model.to('cuda')")
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    prompt_length = input_ids.shape[1]
    if prompt_length == 0:
        raise ValueError("prompt 编码后至少需要一个 token")

    eos_ids = model.generation_config.eos_token_id
    if eos_ids is None:
        eos_ids = tokenizer.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    stop_ids = set(eos_ids or [])

    model.eval()
    for _ in range(max_new_tokens):
        # 最后一个位置的 logits 是模型对下一个 token 的打分。
        logits = model(input_ids=input_ids, use_cache=False).logits
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        if next_id.item() in stop_ids:
            break
        input_ids = torch.cat([input_ids, next_id], dim=1)

    new_ids = input_ids[0, prompt_length:].tolist()
    return tokenizer.decode(new_ids, skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="模型目录或 Hugging Face 模型名")
    parser.add_argument("--prompt", required=True, help="输入给基础模型的原始文本")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        parser.exit(1, "TinyInfer 需要 CUDA。请在配有 NVIDIA GPU 和 CUDA 版 PyTorch 的环境中运行。\n")
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype="auto").to(device)
    print(generate(model, tokenizer, args.prompt, args.max_new_tokens))


if __name__ == "__main__":
    main()
