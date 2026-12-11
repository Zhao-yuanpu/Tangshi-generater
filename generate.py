from contextlib import nullcontext
import os
import random
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import torch
from main import CKPT_FILE, GPTConfig, MiniTransformer, UNK_ID, decode_ids, encode_text


PUNCT_CHARS = {"，", "。", "\n", "？", "！", "；", "：", "、", "□"}
DEFAULT_STARTERS = ["春", "秋", "明", "江", "山", "风", "月", "云", "孤", "夜", "长", "青", "白", "客"]


def load_trained_model(ckpt_path: str = CKPT_FILE):
    if not os.path.exists(ckpt_path):
        print(f"未找到训练好的权重文件：{ckpt_path}")
        print("请先运行同目录下的 main.py 训练生成 best.pt 后再使用本脚本。")
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = (device == "cuda") and torch.cuda.is_bf16_supported()
    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16
        else nullcontext()
    )

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = GPTConfig(**ckpt["config"])
    model = MiniTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    stoi: dict[str, int] = ckpt["stoi"]
    itos: dict[int, str] = ckpt["itos"]
    step = ckpt.get("step", "?")
    val_loss = ckpt.get("val_loss", float("nan"))
    return model, stoi, itos, device, autocast_ctx, step, val_loss


@torch.no_grad()
def sample_next_token(
    model: MiniTransformer,
    cur: torch.Tensor,
    temperature: float,
    top_k: int,
    banned_ids: list[int] | None = None,
) -> torch.Tensor:
    cut = cur[:, -model.config.block_size:]
    logits, _ = model(cut)
    last_logit = logits[:, -1, :model.config.vocab_size] / max(temperature, 1e-5)
    last_logit[:, UNK_ID] = float("-inf")
    if banned_ids:
        last_logit[:, banned_ids] = float("-inf")

    if top_k is not None and top_k > 0:
        k = min(top_k, last_logit.size(-1))
        v, _ = torch.topk(last_logit, k)
        last_logit = last_logit.masked_fill(last_logit < v[:, [-1]], float("-inf"))

    probs = torch.softmax(last_logit, dim=-1)
    return torch.multinomial(probs, num_samples=1)


@torch.no_grad()
def generate_poem(
    model: MiniTransformer,
    prompt: str,
    stoi: dict[str, int],
    itos: dict[int, str],
    device: str,
    autocast_ctx,
    max_len: int = 160,
    temperature: float = 0.75,
    top_k: int = 35,
    stop_on_poem_end: bool = True,
) -> str:
    start_ids = encode_text(prompt, stoi)
    if not start_ids:
        seed_ch = random.choice(DEFAULT_STARTERS)
        start_ids = [stoi.get(seed_ch, 1)]

    nl_id = stoi.get("\n", -1)
    # 在开头补上双换行 "\n\n" 上下文锚点，明确告诉模型用户输入的是“一首新诗的第 1 句”，避免被误判为末句提前句号收尾
    prefix_ids = [nl_id, nl_id] if nl_id >= 0 else []
    full_start_ids = prefix_ids + start_ids

    period_ids = {stoi[c] for c in ("。", "？", "！") if c in stoi}
    cur = torch.tensor(full_start_ids, dtype=torch.long, device=device).unsqueeze(0)
    sentence_ends = sum(1 for tid in start_ids if tid in period_ids)

    with autocast_ctx:
        for _ in range(max_len):
            nxt = sample_next_token(model, cur, temperature=temperature, top_k=top_k)
            tok_id = nxt.item()

            # 单首模式下：至少写满两联（>=2 个句号，即至少一首完整四句绝句）且遇到双换行（\n\n）时自然收笔
            if stop_on_poem_end and sentence_ends >= 2 and tok_id == nl_id and cur[0, -1].item() == nl_id:
                break

            if tok_id in period_ids:
                sentence_ends += 1
            cur = torch.cat([cur, nxt], dim=1)

    text = decode_ids(cur[0].tolist(), itos).strip()
    # 若在长文模式下末尾未写完一整句，截断到最后一个句末标点保持完整美观
    if not stop_on_poem_end:
        last_p = max(text.rfind("。"), text.rfind("？"), text.rfind("！"))
        if last_p > len(prompt):
            text = text[: last_p + 1]
    return text


@torch.no_grad()
def generate_acrostic(
    model: MiniTransformer,
    heads: str,
    stoi: dict[str, int],
    itos: dict[int, str],
    device: str,
    autocast_ctx,
    chars_per_line: int = 7,
    temperature: float = 0.72,
    top_k: int = 30,
) -> str:
    """
    藏头诗生成：强制每句首字为指定藏头字，句中严格采样汉字（屏蔽标点与换行以严守五言/七言字数），
    上句配逗号、下句配句号与换行，由 Transformer 全程保持上下句意象对仗与隔句押韵。
    """
    clean_heads = [ch for ch in heads.strip() if not ch.isspace()]
    if not clean_heads:
        return "请提供藏头文字，例如：/ct 春花秋月"

    missing = [ch for ch in clean_heads if ch not in stoi or stoi[ch] == UNK_ID]
    if missing:
        return f"以下字符不在古诗词表中，无法作为藏头字：{''.join(missing)}"

    banned_punct_ids = [stoi[ch] for ch in PUNCT_CHARS if ch in stoi]
    comma_id = stoi["，"]
    period_id = stoi["。"]
    nl_id = stoi["\n"]

    cur_ids: list[int] = [nl_id, nl_id]
    with autocast_ctx:
        for idx, head_ch in enumerate(clean_heads):
            cur_ids.append(stoi[head_ch])
            cur_tensor = torch.tensor(cur_ids, dtype=torch.long, device=device).unsqueeze(0)

            for _ in range(chars_per_line - 1):
                nxt = sample_next_token(
                    model,
                    cur_tensor,
                    temperature=temperature,
                    top_k=top_k,
                    banned_ids=banned_punct_ids,
                )
                cur_ids.append(nxt.item())
                cur_tensor = torch.cat([cur_tensor, nxt], dim=1)

            # 最后一句或偶数句（第 2、4、6... 句）以句号收尾，奇数句以逗号收尾
            is_last_line = idx == len(clean_heads) - 1
            if idx % 2 == 1 or is_last_line:
                cur_ids.append(period_id)
                if not is_last_line:
                    cur_ids.append(nl_id)
            else:
                cur_ids.append(comma_id)

    return decode_ids(cur_ids, itos).strip()


def print_help(temperature: float, top_k: int):
    print("=" * 56)
    print("  唐诗生成交互终端 | 指令说明")
    print("  1. 直接输入开头（如：春风 / 明月松间） -> 续写一首完整唐诗")
    print("  2. 直接按回车                          -> 随机意象起笔作诗")
    print("  3. /ct 藏头词   (默认七言，如 /ct 鹏程万里)")
    print("  4. /ct5 藏头词  (五言藏头，如 /ct5 山水清音)")
    print("  5. /ct7 藏头词  (七言藏头，如 /ct7 春江花月)")
    print("  6. /long 开头   (连写多首长卷模式)")
    print(f"  7. /t 数值      (调节温度，当前 temperature={temperature:.2f}, top_k={top_k})")
    print("  8. q 或 exit    (退出程序)")
    print("=" * 56)


def interactive_cli():
    version_name = os.path.basename(BASE_DIR)
    model, stoi, itos, device, autocast_ctx, step, val_loss = load_trained_model()
    print(f"\n[{version_name}] 最佳模型加载成功！设备：{device} | 训练步数：{step} | 验证集 Loss：{val_loss:.4f}")

    temperature = 0.75
    top_k = 35
    print_help(temperature, top_k)

    while True:
        try:
            raw = input("\n请输入诗句开头或指令 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break

        if raw.lower() in {"q", "quit", "exit"}:
            print("已退出。")
            break

        if raw.lower() in {"h", "help", "/h", "/help", "?"}:
            print_help(temperature, top_k)
            continue

        if raw.startswith("/t "):
            try:
                val = float(raw[3:].strip())
                if not (0.1 <= val <= 2.0):
                    raise ValueError
                temperature = val
                print(f"已更新创意温度 temperature = {temperature:.2f}（越低越工整稳健，越高越飘逸多变）")
            except ValueError:
                print("温度格式错误，请输入 0.1 ~ 2.0 之间的数字，例如：/t 0.7")
            continue

        if raw.startswith("/ct5 "):
            poem = generate_acrostic(
                model, raw[5:], stoi, itos, device, autocast_ctx, chars_per_line=5, temperature=temperature, top_k=top_k
            )
        elif raw.startswith("/ct7 "):
            poem = generate_acrostic(
                model, raw[5:], stoi, itos, device, autocast_ctx, chars_per_line=7, temperature=temperature, top_k=top_k
            )
        elif raw.startswith("/ct "):
            poem = generate_acrostic(
                model, raw[4:], stoi, itos, device, autocast_ctx, chars_per_line=7, temperature=temperature, top_k=top_k
            )
        elif raw.startswith("/long"):
            sub_prompt = raw[5:].strip()
            poem = generate_poem(
                model,
                sub_prompt,
                stoi,
                itos,
                device,
                autocast_ctx,
                max_len=200,
                temperature=temperature,
                top_k=top_k,
                stop_on_poem_end=False,
            )
        else:
            poem = generate_poem(
                model,
                raw,
                stoi,
                itos,
                device,
                autocast_ctx,
                max_len=160,
                temperature=temperature,
                top_k=top_k,
                stop_on_poem_end=True,
            )

        print("-" * 44)
        print(poem)
        print("-" * 44)


if __name__ == "__main__":
    interactive_cli()
