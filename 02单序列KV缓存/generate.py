"""TinyInfer 第二步：单 GPU 贪心解码，复用当前序列的 KV Cache。"""

import argparse

import torch


@torch.inference_mode()
def generate(model, tokenizer, prompt: str, max_new_tokens: int = 32) -> str:
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens 必须大于或等于 0")
    if max_new_tokens == 0:
        return ""

    device = next(model.parameters()).device
    if device.type != "cuda":
        raise ValueError("generate 需要 CUDA 上的模型，请先调用 model.to('cuda')")
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    if input_ids.shape[1] == 0:
        raise ValueError("prompt 编码后至少需要一个 token")

    eos_ids = model.generation_config.eos_token_id
    if eos_ids is None:
        eos_ids = tokenizer.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    stop_ids = set(eos_ids or [])

    model.eval()
    past_key_values = None
    generated_ids = []
    for _ in range(max_new_tokens):
        # 首轮传入完整 prompt；后续只传入新 token 和之前各层的 K、V。
        output = model(input_ids=input_ids, past_key_values=past_key_values, use_cache=True)
        past_key_values = output.past_key_values
        if past_key_values is None:
            raise RuntimeError("模型开启 use_cache 后需要返回 past_key_values")
        next_id = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        del output

        token_id = next_id.item()
        if token_id in stop_ids:
            break
        generated_ids.append(token_id)
        input_ids = next_id

    return tokenizer.decode(generated_ids, skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="模型目录或 Hugging Face 模型名")
    parser.add_argument("--prompt", required=True, help="输入给基础模型的原始文本")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        parser.exit(1, "TinyInfer 需要 CUDA。请在配有 NVIDIA GPU 和 CUDA 版 PyTorch 的环境中运行。\n")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto").to("cuda")
    print(generate(model, tokenizer, args.prompt, args.max_new_tokens))


if __name__ == "__main__":
    main()
