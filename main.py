from contextlib import nullcontext
from dataclasses import dataclass, asdict
from collections import Counter
import inspect
import math
import os
import random
import re
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


# ===================== 路径与全局常量 =====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "tang.txt")
CACHE_FILE = os.path.join(BASE_DIR, "data_cache.pt")
CKPT_FILE = os.path.join(BASE_DIR, "best.pt")

CACHE_VERSION = 2
UNK_CHAR = "□"
UNK_ID = 0
SEED = 42


# ===================== 超参与模型配置（针对抗过拟合 + RTX 5060 深度优化） =====================
@dataclass
class GPTConfig:
    block_size: int = 256          # 上下文长度 256（配合按轮动态重排诗歌，不再产生跨诗死记硬背）
    vocab_size: int = 5120         # 实际有效词表大小（运行时自动校准）
    padded_vocab_size: int = 5120  # 对齐 64 的整数倍，贴合 Tensor Core 分块
    n_embed: int = 320             # 收紧至 320（5 * 64），抑制 293 万字小语料上的容量过剩
    n_heads: int = 5               # 5 头 -> head_dim = 64（FlashAttention 最佳硬件对齐维度）
    n_layers: int = 6              # 6 层现代 RoPE + RMSNorm Transformer Block
    dropout: float = 0.2           # 提升至 0.2，强力抑制 FFN 与 Attention 死记硬背原诗
    rope_theta: float = 10000.0    # RoPE 旋转位置编码基频
    unk_id: int = UNK_ID


@dataclass
class TrainConfig:
    max_vocab_size: int = 5120     # 80 * 64
    batch_size: int = 128          # 每步 128 * 256 = 32768 tokens（约 90 步遍历完 1 轮全唐诗）
    reshuffle_interval: int = 90   # 每 90 步（约 1 个 Epoch）在显存内动态重排一次全部训练诗歌顺序
    max_iters: int = 6000          # 匹配实际收敛窗口，让余弦退火在 2500~6000 步充分降速精细收敛
    eval_interval: int = 250       # 每 250 步精细评估一次，精准捕捉最低 val_loss
    eval_iters: int = 30           # 每次评估采样 30 个 batch，降低评估波动
    max_lr: float = 3e-4           # 更稳健的峰值学习率，避免窄谷上方大步震荡
    min_lr: float = 2e-5           # 余弦退火终点学习率（Cooldown 充分沉底）
    warmup_iters: int = 300        # 300 步线性预热
    weight_decay: float = 0.1      # 仅作用于 2D 权重矩阵
    grad_clip: float = 1.0         # 梯度裁剪阈值
    early_stop_patience: int = 10  # 连续 10 次评估（2500 步）未刷新最佳值则早停


def setup_hardware():
    random.seed(SEED)
    torch.manual_seed(SEED)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = False

    print(f"当前使用的设备：{device}")
    if device == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"显卡型号：{gpu_name} ({vram_gb:.1f} GB VRAM)")

        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        use_bf16 = torch.cuda.is_bf16_supported()
        print(f"硬件加速：TF32 = 已开启 | BF16 混合精度 = {'已开启' if use_bf16 else '不支持，回退 FP32'}")

    return device, use_bf16


# ===================== 语料清洗与单诗级数据集构建 =====================
def clean_and_split_poems(raw_text: str) -> list[str]:
    """
    结构化清洗《全唐诗》：
    1. 剔除白话序言、HTML 标签、分卷标题、“◎卷.xx【诗题】作者”、括号校勘注及联句“--作者”署名；
    2. 将双字母缺字码与 PUA 私用区字符替换为单字占位符 '□'，严守五言/七言格律字数；
    3. 兼容普通无卷标纯文本唐诗（自动回退为按空行分段）。
    """
    lines = raw_text.splitlines()
    has_volume_marker = any(line.lstrip().startswith("◎卷.") for line in lines[:500])

    vol_title_re = re.compile(r"^\s*第[一二三四五六七八九十百千零〇0-9]+卷.*$")
    note_re = re.compile(r"（[^）]*）|\([^)]*\)|【[^】]*】")
    lianju_author_re = re.compile(r"-{2,}[^\n]*")
    html_re = re.compile(r"<[^>]+>")
    gbk_missing_re = re.compile(r"[a-zA-Z]{2}|[\ue000-\uf8ff]")
    noise_chars_re = re.compile(r'[a-zA-Z0-9<>/_=#".“”…（]+')
    multi_space_re = re.compile(r"[ \t\u3000]+")

    poems: list[str] = []
    cur_lines: list[str] = []
    started = not has_volume_marker

    def flush_poem(buf: list[str]):
        if not buf:
            return
        poem = "\n".join(buf)
        poem = html_re.sub("", poem)
        poem = note_re.sub("", poem)
        poem = lianju_author_re.sub("", poem)
        poem = poem.replace(",", "，")
        poem = gbk_missing_re.sub(UNK_CHAR, poem)
        poem = noise_chars_re.sub("", poem)

        cleaned_lines = []
        for ln in poem.splitlines():
            ln = multi_space_re.sub("", ln).strip()
            if ln:
                cleaned_lines.append(ln)

        if cleaned_lines:
            full_poem = "\n".join(cleaned_lines)
            if len(full_poem) >= 10:
                poems.append(full_poem)

    for line in lines:
        stripped = line.strip()
        if has_volume_marker:
            if stripped.startswith("◎卷."):
                started = True
                flush_poem(cur_lines)
                cur_lines = []
                continue
            if not started:
                continue
            if not stripped or vol_title_re.match(stripped):
                continue
            cur_lines.append(stripped)
        else:
            if not stripped:
                flush_poem(cur_lines)
                cur_lines = []
            else:
                cur_lines.append(stripped)

    flush_poem(cur_lines)
    return poems


def load_or_build_dataset(file_path: str, cache_path: str, max_vocab_size: int, block_size: int):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"找不到 {file_path}，请确保 tang.txt 与 main.py 在同一文件夹下！")

    stat = os.stat(file_path)
    if os.path.exists(cache_path):
        try:
            cache = torch.load(cache_path, map_location="cpu", weights_only=True)
            if (
                cache.get("version") == CACHE_VERSION
                and cache.get("file_size") == stat.st_size
                and cache.get("file_mtime") == stat.st_mtime
                and cache.get("max_vocab_size") == max_vocab_size
            ):
                print(
                    f"已命中预处理缓存：{os.path.basename(cache_path)} | "
                    f"诗歌总数：{cache['num_poems']} 首 | 词表大小：{len(cache['itos'])}"
                )
                return (
                    cache["train_poems_flat"],
                    cache["train_poem_offsets"],
                    cache["val_data"],
                    cache["stoi"],
                    cache["itos"],
                )
        except Exception as e:
            print(f"缓存读取失败（{e}），将重新执行语料清洗...")

    t0 = time.perf_counter()
    with open(file_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    poems = clean_and_split_poems(raw_text)
    if len(poems) < 20:
        poems = [ln.strip() for ln in raw_text.splitlines() if len(ln.strip()) >= 4]

    rng = random.Random(SEED)
    rng.shuffle(poems)
    split_idx = max(1, int(0.9 * len(poems)))
    train_poems = poems[:split_idx]
    val_poems = poems[split_idx:]

    train_text_for_vocab = "\n\n".join(train_poems)
    val_text = "\n\n".join(val_poems)

    counter = Counter(train_text_for_vocab)
    counter.pop(UNK_CHAR, None)
    kept_set = {ch for ch, _ in counter.most_common(max_vocab_size - 1)}
    kept_set.add("\n")
    if len(kept_set) > max_vocab_size - 1:
        # 极端满额时确保 '\n' 一定保留且总数不超过 max_vocab_size - 1
        kept_list = ["\n"] + [ch for ch, _ in counter.most_common(max_vocab_size - 1) if ch != "\n"]
        kept_set = set(kept_list[: max_vocab_size - 1])

    sorted_chars = [UNK_CHAR] + sorted(kept_set)
    stoi = {ch: i for i, ch in enumerate(sorted_chars)}
    itos = {i: ch for i, ch in enumerate(sorted_chars)}

    # 以紧凑一维数组 + 诗歌起止偏移（CSR 格式）保存每首训练诗歌，便于在 GPU 上毫秒级按首重排
    nl_id = stoi["\n"]
    sep_ids = [nl_id, nl_id]
    flat_ids: list[int] = []
    offsets_list: list[int] = [0]
    for p in train_poems:
        flat_ids.extend(stoi.get(ch, UNK_ID) for ch in p)
        flat_ids.extend(sep_ids)
        offsets_list.append(len(flat_ids))

    train_poems_flat = torch.tensor(flat_ids, dtype=torch.int32)
    train_poem_offsets = torch.tensor(offsets_list, dtype=torch.int64)
    val_data = torch.tensor([stoi.get(ch, UNK_ID) for ch in val_text], dtype=torch.int32)

    if len(train_poems_flat) <= block_size + 2 or len(val_data) <= block_size:
        raise ValueError("清洗后的 tang.txt 内容过少，无法满足上下文窗口长度，请补充更多唐诗文本！")

    unk_ratio = (train_poems_flat == UNK_ID).float().mean().item() * 100
    elapsed = time.perf_counter() - t0
    print(
        f"语料清洗完成（耗时 {elapsed:.2f}s）| 提取诗歌：{len(poems)} 首（训练集 {len(train_poems)} 首）| "
        f"有效词表：{len(itos)} | 生僻字占位率：{unk_ratio:.3f}%"
    )

    torch.save(
        {
            "version": CACHE_VERSION,
            "file_size": stat.st_size,
            "file_mtime": stat.st_mtime,
            "max_vocab_size": max_vocab_size,
            "num_poems": len(poems),
            "train_poems_flat": train_poems_flat,
            "train_poem_offsets": train_poem_offsets,
            "val_data": val_data,
            "stoi": stoi,
            "itos": itos,
        },
        cache_path,
    )
    return train_poems_flat, train_poem_offsets, val_data, stoi, itos


class GPUBatchSampler:
    """
    数据集全量常驻 GPU 显存，并支持按 Epoch 在显存内全向量化动态重排 3.8 万首训练诗歌顺序（耗时 < 0.5ms），
    彻底杜绝模型跨过 '\\n\\n' 背诵固定相邻诗歌开头的过拟合捷径。
    """

    def __init__(
        self,
        train_poems_flat: torch.Tensor,
        train_poem_offsets: torch.Tensor,
        val_data: torch.Tensor,
        batch_size: int,
        block_size: int,
        device: str,
    ):
        self.device = device
        self.batch_size = batch_size
        self.block_size = block_size

        self.poems_flat = train_poems_flat.to(device=device, dtype=torch.long)
        offsets = train_poem_offsets.to(device=device, dtype=torch.long)
        self.poem_starts = offsets[:-1]
        self.poem_lengths = offsets[1:] - offsets[:-1]
        self.num_poems = self.poem_starts.numel()
        self.total_flat_len = self.poems_flat.numel()

        self.poem_indices = torch.arange(self.num_poems, device=device)
        self.token_positions = torch.arange(self.total_flat_len, device=device)

        self.val_data = val_data.to(device=device, dtype=torch.long)
        self.window_offsets = torch.arange(block_size + 1, device=device)
        self.reshuffle_count = 0
        self.train_data = self.poems_flat[:-2]
        self.reshuffle_train_poems()

    def reshuffle_train_poems(self):
        perm = torch.randperm(self.num_poems, device=self.device)
        shuf_starts = self.poem_starts[perm]
        shuf_lengths = self.poem_lengths[perm]

        dst_ends = torch.cumsum(shuf_lengths, dim=0)
        dst_starts = dst_ends - shuf_lengths

        poem_id_per_tok = torch.repeat_interleave(self.poem_indices, shuf_lengths)
        gather_idx = shuf_starts[poem_id_per_tok] + (self.token_positions - dst_starts[poem_id_per_tok])
        # 去掉末尾最后一首诗附带的多余 '\n\n'，等价于 "\n\n".join(shuffled_train_poems)
        self.train_data = self.poems_flat[gather_idx][:-2]
        self.reshuffle_count += 1

    def get_batch(self, split: str):
        src = self.train_data if split == "train" else self.val_data
        ix = torch.randint(len(src) - self.block_size, (self.batch_size,), device=self.device)
        chunk = src[ix.unsqueeze(1) + self.window_offsets]  # (B, block_size + 1)
        return chunk[:, :-1], chunk[:, 1:]


# ===================== 现代 Transformer 组件（RMSNorm + RoPE + FlashAttention SDPA） =====================
if hasattr(nn, "RMSNorm"):
    RMSNorm = nn.RMSNorm
else:
    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            norm_x = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
            return norm_x.to(dtype=x.dtype) * self.weight


def precompute_rope_cos_sin(seq_len: int, head_dim: int, theta: float = 10000.0):
    assert head_dim % 2 == 0, "RoPE 要求 head_dim 必须为偶数"
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # (seq_len, head_dim // 2)
    cos = freqs.cos().view(1, 1, seq_len, head_dim // 2)
    sin = freqs.sin().view(1, 1, seq_len, head_dim // 2)
    return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """对 (B, Heads, L, Head_dim) 施加旋转位置编码，使注意力天然只依赖字间相对距离 (m - n)"""
    L = x.size(2)
    d_half = x.size(-1) // 2
    x1 = x[..., :d_half]
    x2 = x[..., d_half:]
    # 保持与混合精度（BF16）激活张量一致的 dtype，确保 SDPA 走底层硬件融合内核
    c = cos[:, :, :L, :].to(dtype=x.dtype)
    s = sin[:, :, :L, :].to(dtype=x.dtype)
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)


class MultiHeadAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embed % config.n_heads == 0, "n_embed 必须能被 n_heads 整除"
        self.n_heads = config.n_heads
        self.head_dim = config.n_embed // config.n_heads
        self.dropout_p = config.dropout

        self.qkv_proj = nn.Linear(config.n_embed, 3 * config.n_embed, bias=False)
        self.out_proj = nn.Linear(config.n_embed, config.n_embed, bias=False)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        qkv = self.qkv_proj(x).reshape(B, L, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, Heads, L, Head_dim)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # 施加 RoPE 旋转位置编码：五言(+6)、七言(+8) 相对字距在任意随机切片偏移下相位完全一致
        q = apply_rope(q, rope_cos, rope_sin)
        k = apply_rope(k, rope_cos, rope_sin)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=True,
        )
        out = out.transpose(1, 2).contiguous().reshape(B, L, D)
        return self.resid_dropout(self.out_proj(out))


class FeedForward(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.n_embed, 4 * config.n_embed, bias=False)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(4 * config.n_embed, config.n_embed, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(self.act(self.fc1(x))))


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln1 = RMSNorm(config.n_embed, eps=1e-6)
        self.attn = MultiHeadAttention(config)
        self.ln2 = RMSNorm(config.n_embed, eps=1e-6)
        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), rope_cos, rope_sin)
        x = x + self.ffn(self.ln2(x))
        return x


class MiniTransformer(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        head_dim = config.n_embed // config.n_heads

        self.token_emb = nn.Embedding(config.padded_vocab_size, config.n_embed)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layers)])
        self.ln_final = RMSNorm(config.n_embed, eps=1e-6)
        self.head = nn.Linear(config.n_embed, config.padded_vocab_size, bias=False)

        # 输入/输出词表权重共享（Weight Tying）
        self.token_emb.weight = self.head.weight

        # 预计算无参数 RoPE 旋转矩阵（取代传统绝对位置编码 pos_emb）
        rope_cos, rope_sin = precompute_rope_cos_sin(config.block_size, head_dim, config.rope_theta)
        self.register_buffer("rope_cos", rope_cos, persistent=False)
        self.register_buffer("rope_sin", rope_sin, persistent=False)

        self.apply(self._init_weights)
        residual_std = 0.02 / math.sqrt(2 * config.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.ffn.fc2.weight, mean=0.0, std=residual_std)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, L = idx.shape
        if L > self.config.block_size:
            raise ValueError(f"输入序列长度 {L} 超过最大上下文 {self.config.block_size}")

        x = self.drop(self.token_emb(idx))
        for block in self.blocks:
            x = block(x, self.rope_cos, self.rope_sin)
        x = self.ln_final(x)

        if targets is None:
            logits = self.head(x[:, [-1], :])
            return logits, None

        logits = self.head(x)
        loss = F.cross_entropy(
            logits.reshape(-1, self.config.padded_vocab_size),
            targets.reshape(-1),
            ignore_index=self.config.unk_id,
        )
        return logits, loss

    def configure_optimizers(self, lr: float, weight_decay: float, device: str):
        decay_params = []
        nodecay_params = []
        seen = set()
        for _, p in self.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if p.dim() >= 2:
                decay_params.append(p)
            else:
                nodecay_params.append(p)

        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        use_fused = (device == "cuda") and ("fused" in inspect.signature(torch.optim.AdamW).parameters)
        return torch.optim.AdamW(optim_groups, lr=lr, betas=(0.9, 0.95), fused=use_fused)

    @torch.no_grad()
    def generate(
        self,
        start_ids: list[int],
        max_len: int = 160,
        temperature: float = 0.8,
        top_k: int = 40,
        fallback_id: int = 1,
    ) -> torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            dev = self.token_emb.weight.device
            if not start_ids:
                start_ids = [fallback_id]
            cur = torch.tensor(start_ids, dtype=torch.long, device=dev).unsqueeze(0)

            for _ in range(max_len):
                cut = cur[:, -self.config.block_size:]
                logits, _ = self(cut)
                last_logit = logits[:, -1, :self.config.vocab_size] / max(temperature, 1e-5)
                last_logit[:, self.config.unk_id] = float("-inf")

                if top_k is not None and top_k > 0:
                    k = min(top_k, last_logit.size(-1))
                    v, _ = torch.topk(last_logit, k)
                    last_logit = last_logit.masked_fill(last_logit < v[:, [-1]], float("-inf"))

                probs = F.softmax(last_logit, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
                cur = torch.cat([cur, nxt], dim=1)
            return cur
        finally:
            if was_training:
                self.train()


# ===================== 学习率调度与评估辅助函数 =====================
def get_lr(step: int, train_cfg: TrainConfig) -> float:
    if step < train_cfg.warmup_iters:
        return train_cfg.max_lr * (step + 1) / train_cfg.warmup_iters
    if step >= train_cfg.max_iters:
        return train_cfg.min_lr
    decay_ratio = (step - train_cfg.warmup_iters) / max(1, train_cfg.max_iters - train_cfg.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return train_cfg.min_lr + coeff * (train_cfg.max_lr - train_cfg.min_lr)


def encode_text(s: str, stoi: dict[str, int]) -> list[int]:
    return [stoi[c] for c in s if c in stoi and stoi[c] != UNK_ID]


def decode_ids(ids: list[int], itos: dict[int, str]) -> str:
    return "".join(itos.get(i, "") for i in ids if i != UNK_ID)


@torch.no_grad()
def eval_loss(model: MiniTransformer, sampler: GPUBatchSampler, eval_iters: int, autocast_ctx) -> dict[str, float]:
    model.eval()
    out = {}
    for split in ("train", "val"):
        total = 0.0
        for _ in range(eval_iters):
            bx, by = sampler.get_batch(split)
            with autocast_ctx:
                _, loss = model(bx, by)
            total += loss.item()
        out[split] = total / eval_iters
    model.train()
    return out


# ===================== 主训练与演示流程 =====================
def main():
    device, use_bf16 = setup_hardware()
    train_cfg = TrainConfig()

    # 1. 加载或构建单诗级 CSR 语料缓存
    train_poems_flat, train_poem_offsets, val_data, stoi, itos = load_or_build_dataset(
        file_path=DATA_FILE,
        cache_path=CACHE_FILE,
        max_vocab_size=train_cfg.max_vocab_size,
        block_size=GPTConfig.block_size,
    )
    vocab_size = len(itos)
    padded_vocab_size = ((vocab_size + 63) // 64) * 64

    model_cfg = GPTConfig(
        vocab_size=vocab_size,
        padded_vocab_size=padded_vocab_size,
    )
    print(f"词表对齐：有效词表 = {vocab_size} -> Tensor Core 对齐维度 = {padded_vocab_size}")

    # 2. 数据集常驻显存 + 开启按 Epoch 动态重排诗歌顺序
    sampler = GPUBatchSampler(
        train_poems_flat=train_poems_flat,
        train_poem_offsets=train_poem_offsets,
        val_data=val_data,
        batch_size=train_cfg.batch_size,
        block_size=model_cfg.block_size,
        device=device,
    )

    # 3. 初始化现代 RoPE + RMSNorm Transformer 模型
    model = MiniTransformer(model_cfg).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"模型参数量：{total_params / 1e6:.2f} M "
        f"(RoPE + RMSNorm + 权重共享, dropout={model_cfg.dropout}, 每 {train_cfg.reshuffle_interval} 步动态重排语料)"
    )

    opt = model.configure_optimizers(
        lr=train_cfg.max_lr,
        weight_decay=train_cfg.weight_decay,
        device=device,
    )
    autocast_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16
        else nullcontext()
    )

    print("模型初始化完成，开始训练！")
    best_val_loss = float("inf")
    no_improve_evals = 0
    tokens_per_step = train_cfg.batch_size * model_cfg.block_size
    t_start = time.perf_counter()
    t_interval = t_start
    steps_since_eval = 0
    fallback_char_id = stoi.get("春", 1)

    for step in range(train_cfg.max_iters):
        # 每满约 1 个 Epoch（90 步），在显存内动态打乱全部 3.86 万首诗的排列顺序，消除跨诗死记硬背
        if step > 0 and step % train_cfg.reshuffle_interval == 0:
            sampler.reshuffle_train_poems()

        lr = get_lr(step, train_cfg)
        for param_group in opt.param_groups:
            param_group["lr"] = lr

        xb, yb = sampler.get_batch("train")
        with autocast_ctx:
            _, loss = model(xb, yb)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
        opt.step()
        steps_since_eval += 1

        if step % train_cfg.eval_interval == 0 or step == train_cfg.max_iters - 1:
            if device == "cuda":
                torch.cuda.synchronize()
            now = time.perf_counter()
            dt = max(now - t_interval, 1e-6)
            tok_per_sec = (steps_since_eval * tokens_per_step) / dt

            res = eval_loss(model, sampler, train_cfg.eval_iters, autocast_ctx)
            print(
                f"step:{step:5d} | train loss:{res['train']:.4f} | val loss:{res['val']:.4f} | "
                f"lr:{lr:.2e} | 重排:{sampler.reshuffle_count:2d}次 | "
                f"吞吐:{tok_per_sec / 1e3:.1f}k tok/s | 累计:{now - t_start:.1f}s"
            )

            if res["val"] < best_val_loss:
                best_val_loss = res["val"]
                no_improve_evals = 0
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": asdict(model_cfg),
                        "stoi": stoi,
                        "itos": itos,
                        "step": step,
                        "val_loss": best_val_loss,
                    },
                    CKPT_FILE,
                )
                print(f"  --> 发现更优模型，已保存至 {os.path.basename(CKPT_FILE)}！最佳 val loss: {best_val_loss:.4f}")
            else:
                no_improve_evals += 1

            seed_txt = "床前明月光"
            with autocast_ctx:
                g_ids = model.generate(
                    encode_text(seed_txt, stoi),
                    max_len=120,
                    temperature=0.8,
                    top_k=40,
                    fallback_id=fallback_char_id,
                )
            print("-" * 44)
            print(decode_ids(g_ids[0].tolist(), itos))
            print("-" * 44)

            if no_improve_evals >= train_cfg.early_stop_patience:
                print(
                    f"验证集 loss 连续 {no_improve_evals} 次评估未下降，"
                    f"触发早停以防止过拟合（最佳 val loss: {best_val_loss:.4f}）。"
                )
                break

            if device == "cuda":
                torch.cuda.synchronize()
            t_interval = time.perf_counter()
            steps_since_eval = 0

    print(f"训练结束，最佳模型已保存为 {CKPT_FILE} (val loss: {best_val_loss:.4f})")

    # ===================== 独立加载最佳模型进行最终生成演示 =====================
    print("\n加载最佳模型进行最终演示...")
    ckpt = torch.load(CKPT_FILE, map_location=device, weights_only=True)
    loaded_cfg = GPTConfig(**ckpt["config"])
    loaded_stoi = ckpt["stoi"]
    loaded_itos = ckpt["itos"]

    demo_model = MiniTransformer(loaded_cfg).to(device)
    demo_model.load_state_dict(ckpt["model_state_dict"])
    demo_model.eval()

    prompt = "春风又绿江南岸"
    with autocast_ctx:
        ans = demo_model.generate(
            encode_text(prompt, loaded_stoi),
            max_len=160,
            temperature=0.75,
            top_k=35,
            fallback_id=loaded_stoi.get("春", 1),
        )
    print("\n====最终生成====\n" + decode_ids(ans[0].tolist(), loaded_itos))


if __name__ == "__main__":
    main()
