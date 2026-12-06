"""GRAIN: coarse-to-fine bidirectional span–region alignment."""

from __future__ import annotations

import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import math
from typing import Optional

import numpy as np
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
import timm
from transformers import RobertaModel, PretrainedConfig


EPS = 1e-6

# Coarse-to-fine radii; every window is clipped at the sequence/grid boundary.
GRID_LEVELS = tuple((7, radius) for radius in (3, 2, 1, 0))
TEXT_LEVELS = tuple((None, radius) for radius in (3, 2, 1, 0))
NUM_GRANULARITIES = len(GRID_LEVELS)


def masked_softmax(scores: Tensor) -> Tensor:
    """Keep fully masked rows zero, including their backward gradients."""
    empty = torch.isneginf(scores).all(dim=-1, keepdim=True)
    safe = scores.float().masked_fill(empty, 0.0)
    return torch.softmax(safe, dim=-1).masked_fill(empty, 0.0)


def window_mask_table(scale: int, order: int) -> torch.Tensor:
    """为 [scale, scale] 网格上的每个锚点单元生成局部窗口可见掩码查找表。

    返回 [scale^2, scale^2] 的布尔掩码：
    True = 该单元对被遮挡（softmax 前 masked_fill 掉），False = 可见。
    order 控制局部窗口半宽，order 越大可见区域越大；
    (2*order+1)x(2*order+1) 窗口越界时自动截断到网格边界。
    """
    masks = []
    for i in range(scale):
        for j in range(scale):
            mask = np.ones([scale, scale], dtype=np.float32)
            for x in range(max(0, i - order), min(scale, i + order + 1)):
                for y in range(max(0, j - order), min(scale, j + order + 1)):
                    mask[x][y] = 0
            masks.append(mask.reshape(-1))
    return torch.from_numpy(np.asarray(masks, dtype=np.bool_))


def linear_anchors(seq_len: int, axis_len: int, device: torch.device) -> Tensor:
    """位置锚定的线性单调投影：把 [0, seq_len) 均匀映射到 [0, axis_len)。

    seq_len 个 query 单元 -> axis_len 个对端单元：anchor(t) = floor(t * (axis_len-1) / (seq_len-1))。
    """
    if seq_len <= 1:
        return torch.zeros(seq_len, dtype=torch.long, device=device)
    return torch.arange(seq_len, device=device) * (axis_len - 1) // (seq_len - 1)


def image_window_mask(
    anchors: Optional[Tensor], seq_len: Optional[int], scale: int, order: int, device: torch.device
) -> torch.Tensor:
    """图像轴局部窗口掩码：按 query 单元的锚点图像单元索引窗口表。

    anchors [n] 为 query 单元的锚点图像单元（0..scale^2-1），内部自动 mod scale^2；
    anchors=None 时退化为位置锚定（linear_anchors，需提供 seq_len）。
    返回 [n, scale^2]（True = 遮挡）。
    """
    table = window_mask_table(scale, order).to(device)             # [scale^2, scale^2]
    if anchors is None:
        assert seq_len is not None, "anchors=None 时需提供 seq_len（位置锚定）"
        anchors = linear_anchors(seq_len, scale * scale, device)
    else:
        anchors = anchors.to(device)
    return table[anchors % (scale * scale)]


def semantic_image_window_mask(cells: Tensor, scale: int, order: int, device: torch.device) -> Tensor:
    """图像轴语义锚定（hard 模式）：锚点单元 = query-区域相似度的 argmax。

    cells [B, Lq]（区域编号 0..scale^2-1）。返回 [B, Lq, scale^2]，True = 遮挡。
    锚点来自语义而非位置（S-anchor）。
    """
    table = window_mask_table(scale, order).to(device)             # [scale^2, scale^2]
    return table[cells.to(device)]


def gaussian_window_weights(
    center_row: Tensor,
    center_col: Tensor,
    scale: int,
    order: int,
    beta: Tensor,
    device: torch.device,
) -> Tensor:
    """图像轴语义锚定（soft 模式）：以 softmax 期望单元为中心的可微高斯软窗口。

    center_row/center_col [B, Lq] 为 [0, scale) 上的连续坐标（softmax 期望位置）；
    sigma = (order + 0.5) * beta.abs().clamp_min(1e-3)（beta 可学习），order 决定窗口松紧。
    返回 [B, Lq, scale^2] 的 (0,1] 软权重，取对数后加到 attention 分数上。
    """
    rows = torch.arange(scale, dtype=torch.float32, device=device)
    cols = torch.arange(scale, dtype=torch.float32, device=device)
    grid_r = rows.repeat_interleave(scale)                         # [scale^2] 每格行号
    grid_c = cols.repeat(scale)                                    # [scale^2] 每格列号
    d2 = (center_row.unsqueeze(-1) - grid_r) ** 2 + (center_col.unsqueeze(-1) - grid_c) ** 2
    sigma = (order + 0.5) * beta.abs().clamp_min(1e-3)
    return torch.exp(-d2 / (2 * sigma * sigma))


def text_window_mask(
    anchors: Tensor, seq_len: int, order: Optional[int], device: torch.device
) -> torch.Tensor:
    """文本轴局部窗口掩码：锚点邻域 |p - anchor| <= order 内可见（1D 窗口）。

    anchors [..., n_q]（图像区域 → 文本位置的对应锚点），支持任意前导维度
    （position 模式的 [n_q]，或语义 hard 模式的 [B, n_img]）；
    order=None 时全部可见（全文本粒度）。
    返回 [...(anchors.shape), seq_len]，True = 遮挡。
    """
    positions = torch.arange(seq_len, device=device)
    if order is None:
        return torch.zeros(*anchors.shape, seq_len, dtype=torch.bool, device=device)
    diff = (positions - anchors.to(device).unsqueeze(-1)).abs()     # [..., n_q, seq_len]
    return diff > order


def text_gaussian_window_weights(
    center: Tensor, seq_len: int, order: int, beta: Tensor, device: torch.device
) -> Tensor:
    """文本轴语义锚定（soft 模式）：以 softmax 期望位置为中心的可微高斯软窗口。

    center [B, n_img] 为 [0, seq_len) 上的连续位置；sigma = (order + 0.5) * beta.abs().clamp_min(1e-3)。
    返回 [B, n_img, seq_len] 的 (0,1] 软权重。
    """
    positions = torch.arange(seq_len, dtype=torch.float32, device=device)
    d2 = (positions.unsqueeze(0) - center.to(device).unsqueeze(-1)) ** 2         # [B, n_img, seq_len]
    sigma = (order + 0.5) * beta.abs().clamp_min(1e-3)
    return torch.exp(-d2 / (2 * sigma * sigma))


class MultiModalEncoder(nn.Module):
    """Frozen RoBERTa prefix and ViT patch encoder."""

    def __init__(self, model_args, max_length: int = 128, roberta_layer: int = 1):
        super().__init__()
        self.model_args = model_args
        self.text_encoder = RobertaModel.from_pretrained(model_args.roberta_model)
        self.image_encoder = timm.create_model(model_args.vit_model, pretrained=True)
        self.max_length = max_length
        self.roberta_layer = roberta_layer

        self.dim = self.text_encoder.config.hidden_size          # 768

    def encode_text(self, input_ids: Tensor, attention_mask: Optional[Tensor]) -> Tensor:
        hidden = self.text_encoder.embeddings(input_ids=input_ids)      # [B, Lt, 768]
        # Additive padding mask, independent of transformers' private mask helpers.
        extended_mask = None
        if attention_mask is not None:
            extended_mask = torch.zeros(
                (input_ids.size(0), 1, 1, input_ids.size(1)),
                dtype=hidden.dtype, device=hidden.device,
            ).masked_fill(attention_mask[:, None, None, :].eq(0), torch.finfo(hidden.dtype).min)
        for i in range(self.roberta_layer):
            result = self.text_encoder.encoder.layer[i](hidden, attention_mask=extended_mask)
            hidden = result[0] if isinstance(result, (tuple, list)) else result
        return hidden

    def encode_image(self, pixel_values: Tensor) -> Tensor:
        x = self.image_encoder.patch_embed(pixel_values)               # [B, 49, 768]
        cls_token = self.image_encoder.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        x = self.image_encoder.pos_drop(x + self.image_encoder.pos_embed)
        x = self.image_encoder.blocks(x)
        x = self.image_encoder.norm(x)
        return x[:, 1:]                                                # [B, 49, 768]

    def encode_full(self, input_ids, attention_mask, pixel_values):
        text_tokens = self.encode_text(input_ids, attention_mask)
        image_patches = self.encode_image(pixel_values)
        return {
            "text_tokens": text_tokens,
            "image_patches": image_patches,
        }


class GranularitySelector(nn.Module):
    """粒度选择器：依据"每个粒度的对齐结果"按样本挑选对齐对象。

    对每个候选粒度 k，输入其池化后的对齐上下文 ctx_k（含全局摘要），
    共享 MLP 输出各粒度 logits；训练时用 Gumbel-Softmax（温度 tau），
    推理时使用同温度的无噪声 softmax。温度退火由外部 tau 控制。
    """

    def __init__(self, ctx_dim: int, dropout: float = 0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(ctx_dim, max(1, ctx_dim // 2)),
            nn.ReLU(inplace=True),
            nn.Linear(max(1, ctx_dim // 2), 1),
        )

    def forward(self, ctx: Tensor, tau: float, training: bool) -> Tensor:
        """ctx [B, K, D]（K=候选粒度数）。返回 [B, K] 的粒度权重。"""
        logits = self.mlp(ctx).squeeze(-1)                         # [B, K]
        if training:
            gumbels = -torch.empty_like(logits).exponential_().log()
            logits = (logits.log_softmax(dim=-1) + gumbels) / max(tau, 1e-2)
        else:
            logits = logits / max(tau, 1e-2)
        return F.softmax(logits, dim=-1)

class TextToImageAlignedAttention(nn.Module):
    """图像轴对齐注意力（文本 query -> 图像 k/v，掩码压在图像轴）。

    在本层可选的粒度掩码集（levels=GRID_LEVELS[:l+1]）下分别计算文本-图像
    对齐图，由本层 GranularitySelector 依据各粒度的对齐结果（C_k=A_k V）加权混合
    为一张对齐图，再聚合出上下文 C（残差在 TextToImageBlock 中完成）。
    镜像方向（图像 query -> 文本 span k/v）见 ImageToTextAlignedAttention。

    anchor_mode（局部窗口中心如何确定，一次相似度计算、所有粒度共享）：
    - "hard"    ：窗口中心 = query-区域相似度 argmax（离散、不可微，S-anchor）；
    - "soft"    ：窗口 = 以 softmax 期望区域为中心的可微高斯软窗口（sigma=order*beta）。
    """

    def __init__(
        self,
        d_model: int,
        levels: tuple,
        dropout: float = 0.5,
        anchor_mode: str = "hard",
    ):
        super().__init__()
        self.d_model = d_model
        self.levels = levels
        if anchor_mode not in {"hard", "soft", "position"}:
            raise ValueError(f"Unsupported anchor mode: {anchor_mode}")
        self.anchor_mode = anchor_mode

        self.linear_v = nn.Linear(d_model, d_model)
        self.linear_k = nn.Linear(d_model, d_model)
        self.linear_q = nn.Linear(d_model, d_model)
        self.linear_merge = nn.Linear(d_model, d_model)
        # 选择器输入 = [Pool(query); Pool(kv); Pool(C_k)]，故维度为 3d
        self.selector = GranularitySelector(ctx_dim=3 * d_model, dropout=0.1)

        if anchor_mode == "soft":
            # 软窗口松紧度：sigma = order * beta，初始化使 order=1 大致对应 3x3 窗口
            self.anchor_beta = nn.Parameter(torch.tensor(0.7))
        # 供锚点漂移监控（detach）
        self.last_anchor_cells = None
        self.last_exp_cell = None

    def forward(
        self,
        text: Tensor,
        img: Tensor,
        pad_mask: Optional[Tensor],
        tau: float,
        training: bool,
        anchors: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """text [B, Lt, D]（query）, img [B, Lv, D]（k/v），pad_mask [B, Lt]（True=padding）。

        anchors：文本单元的锚点图像单元 [Lt]，仅 anchor_mode="position" 使用；
        为 None 时退化为线性投影（linear_anchors）。
        返回 (C [B, Lt, D], A [B, Lt, Lv], alpha [B, n_scope])。
        """
        B, Lt, D = text.shape
        Lv = img.size(1)

        q = self.linear_q(text)                                  # [B, Lt, D]
        k = self.linear_k(img)                                   # [B, Lv, D]
        v = self.linear_v(img)                                   # [B, Lv, D]

        # 原始相似度（只遮文本 padding）——语义锚点与所有粒度的基座
        raw_scores = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(D)   # [B, Lt, Lv]
        if pad_mask is not None:
            masked_scores = raw_scores.masked_fill(
                pad_mask.unsqueeze(2), float("-inf")
            )
        else:
            masked_scores = raw_scores

        # 锚点（一次计算，所有粒度共享）
        anchor_cells = None
        center_row = center_col = None
        if self.anchor_mode == "hard":
            anchor_cells = masked_scores.argmax(dim=-1)          # [B, Lt]
            self.last_anchor_cells = anchor_cells.detach()
        elif self.anchor_mode == "soft":
            soft = masked_softmax(masked_scores).to(v.dtype)          # [B, Lt, Lv]
            if pad_mask is not None:
                valid = (~pad_mask).to(soft.dtype)
                soft = soft * valid.unsqueeze(-1)
                soft = soft / soft.sum(dim=-1, keepdim=True).clamp_min(EPS)
            cell_ids = torch.arange(Lv, device=text.device, dtype=text.dtype)
            exp_cell = (soft * cell_ids).sum(dim=-1)             # [B, Lt] 期望区域编号
            side = int(round(Lv ** 0.5))
            center_row = (soft * (cell_ids // side)).sum(dim=-1)
            center_col = (soft * (cell_ids % side)).sum(dim=-1)
            self.last_exp_cell = exp_cell.detach()
        else:  # position：线性投影锚定
            if anchors is None:
                anchors = linear_anchors(Lt, Lv, text.device)    # [Lt]

        # 各粒度掩码下的对齐图（掩码压在图像侧）
        attn_list = []
        for grid, order in self.levels:
            if order is None:
                scores = masked_scores                           # 可选全局窗口
            elif self.anchor_mode == "hard":
                mask_s = semantic_image_window_mask(anchor_cells, grid, order, text.device)
                scores = masked_scores.masked_fill(mask_s, float("-inf"))
            elif self.anchor_mode == "soft":
                gauss = gaussian_window_weights(center_row, center_col, grid, order, self.anchor_beta, text.device)
                scores = masked_scores + torch.log(gauss.clamp_min(1e-8))
            else:  # position
                scores = masked_scores
                mask_s = image_window_mask(anchors, Lt, grid, order, text.device)  # [Lt, Lv]
                scores = scores.masked_fill(mask_s.unsqueeze(0), float("-inf"))
            if pad_mask is not None:
                scores = scores.masked_fill(pad_mask.unsqueeze(2), float("-inf"))
            att = masked_softmax(scores).to(v.dtype)                  # [B, Lt, Lv]
            if pad_mask is not None:
                att = att * (~pad_mask).unsqueeze(-1).to(att.dtype)
                att = torch.nan_to_num(att, nan=0.0)             # padding 行全 -inf 时防 NaN
            attn_list.append(att)
        attn_stack = torch.stack(attn_list, dim=1)               # [B, n_scope, Lt, Lv]

        # 每个粒度的对齐上下文 C_k = A_k V，作为选择器判断"哪个粒度选对了"的依据
        ctx_stack = torch.einsum("bklm,bmd->bkld", attn_stack, v)        # [B, K, Lt, D]

        if pad_mask is not None:
            valid = (~pad_mask).to(text.dtype)
            pool_q = (text * valid.unsqueeze(-1)).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0).unsqueeze(-1)
            pool_ctx = (ctx_stack * valid.unsqueeze(1).unsqueeze(-1)).sum(dim=2) / \
                valid.sum(dim=1).clamp_min(1.0).unsqueeze(1).unsqueeze(-1)
        else:
            pool_q = text.mean(dim=1)
            pool_ctx = ctx_stack.mean(dim=2)
        pool_kv = img.mean(dim=1)                                # [B, D]，图像无 padding

        ctx = torch.cat(
            [
                pool_q.unsqueeze(1).expand(-1, ctx_stack.size(1), -1),
                pool_kv.unsqueeze(1).expand(-1, ctx_stack.size(1), -1),
                pool_ctx,
            ],
            dim=-1,
        )                                                        # [B, K, 3D]

        alpha = self.selector(ctx, tau, training)                # [B, n_scope]
        A = torch.einsum("bl,blnm->bnm", alpha, attn_stack)      # [B, Lt, Lv]
        C = torch.bmm(A, v)                                      # [B, Lt, D]
        # Dropout is applied once by the block's residual branch.
        C = self.linear_merge(C)
        return C, A, alpha


class ImageToTextAlignedAttention(nn.Module):
    """文本轴对齐注意力（图像 query -> token k/v，掩码压在文本轴）。

    与 TextToImageAlignedAttention 互为镜像，结构完全对称：
    query = 图像区域 [B, n_img, D]，k/v = 当前层 token [B, Lt, D]，
    粒度掩码压在文本轴上（1D 局部窗口 TEXT_LEVELS）——掩码窗口圈定的
    token 集合即 span，与图像轴掩码窗口定义 region 严格对称。

    anchor_mode（局部窗口中心如何确定，一次相似度计算、所有粒度共享）：
    - "position"：窗口中心 = 图像区域线性投影锚定（linear_anchors）；
    - "hard"    ：窗口中心 = 区域-token 相似度 argmax（离散、不可微，S-anchor）；
    - "soft"    ：窗口 = 以 softmax 期望位置为中心的可微高斯软窗口（sigma=order*beta）。
    """

    def __init__(
        self,
        d_model: int,
        levels: tuple,
        dropout: float = 0.5,
        anchor_mode: str = "hard",
    ):
        super().__init__()
        self.d_model = d_model
        self.levels = levels
        if anchor_mode not in {"hard", "soft", "position"}:
            raise ValueError(f"Unsupported anchor mode: {anchor_mode}")
        self.anchor_mode = anchor_mode

        self.linear_v = nn.Linear(d_model, d_model)
        self.linear_k = nn.Linear(d_model, d_model)
        self.linear_q = nn.Linear(d_model, d_model)
        self.linear_merge = nn.Linear(d_model, d_model)
        # 选择器输入 = [Pool(query); Pool(kv); Pool(C_inter)]，故维度为 3d
        self.selector = GranularitySelector(ctx_dim=3 * d_model, dropout=0.1)

        if anchor_mode == "soft":
            self.anchor_beta = nn.Parameter(torch.tensor(0.7))
        # 供锚点漂移监控（detach）
        self.last_anchor_positions = None
        self.last_exp_position = None

    def forward(
        self,
        img: Tensor,
        tokens: Tensor,
        pad_mask: Optional[Tensor],
        tau: float,
        training: bool,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """img [B, n_img, D]（query=图像区域）, tokens [B, Lt, D]（k/v=当前层 token）。

        pad_mask [B, Lt]（True=token padding，遮 k/v 侧）。
        返回 (C [B, n_img, D], A [B, n_img, Lt], alpha [B, n_scope])。
        """
        B, n_img, D = img.shape
        Lt = tokens.size(1)

        q = self.linear_q(img)                                   # [B, n_img, D]
        k = self.linear_k(tokens)                                # [B, Lt, D]
        v = self.linear_v(tokens)                                # [B, Lt, D]

        # 原始相似度（只遮 token padding）——语义锚点与所有粒度的基座
        raw_scores = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(D)   # [B, n_img, Lt]
        if pad_mask is not None:
            masked_scores = raw_scores.masked_fill(
                pad_mask.unsqueeze(1), float("-inf")
            )
        else:
            masked_scores = raw_scores

        # 锚点（一次计算，所有粒度共享）
        anchor_positions = None
        center = None
        if self.anchor_mode == "hard":
            anchor_positions = masked_scores.argmax(dim=-1)      # [B, n_img]
            self.last_anchor_positions = anchor_positions.detach()
        elif self.anchor_mode == "soft":
            soft = masked_softmax(masked_scores).to(v.dtype)          # [B, n_img, Lt]
            if pad_mask is not None:
                valid = (~pad_mask).to(soft.dtype)
                soft = soft * valid.unsqueeze(1)
                soft = soft / soft.sum(dim=-1, keepdim=True).clamp_min(EPS)
            pos_ids = torch.arange(Lt, device=img.device, dtype=img.dtype)
            center = (soft * pos_ids).sum(dim=-1)                # [B, n_img] 期望文本位置
            self.last_exp_position = center.detach()
        else:  # position：线性投影锚定（图像区域 j -> 文本位置）
            region_anchors = linear_anchors(n_img, Lt, img.device)   # [n_img]

        # 提前计算 k/v 侧池化
        if pad_mask is not None:
            valid = (~pad_mask).to(tokens.dtype)
            pool_kv = (tokens * valid.unsqueeze(-1)).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0).unsqueeze(-1)
        else:
            pool_kv = tokens.mean(dim=1)

        # 各粒度掩码下的对齐图（掩码压在文本侧）
        attn_list = []
        for _grid, order in self.levels:
            if order is None:
                scores = masked_scores                           # 可选全局窗口
            elif self.anchor_mode == "hard":
                mask_s = text_window_mask(anchor_positions, Lt, order, img.device)
                scores = masked_scores.masked_fill(mask_s, float("-inf"))
            elif self.anchor_mode == "soft":
                gauss = text_gaussian_window_weights(center, Lt, order, self.anchor_beta, img.device)
                scores = masked_scores + torch.log(gauss.clamp_min(1e-8))
            else:  # position
                scores = masked_scores
                mask_s = text_window_mask(region_anchors, Lt, order, img.device)  # [n_img, Lt]
                scores = scores.masked_fill(mask_s.unsqueeze(0), float("-inf"))
            if pad_mask is not None:
                scores = scores.masked_fill(pad_mask.unsqueeze(1), float("-inf"))
            att = masked_softmax(scores).to(v.dtype)                  # [B, n_img, Lt]
            if pad_mask is not None:
                att = att * (~pad_mask).unsqueeze(1).to(att.dtype)
            att = torch.nan_to_num(att, nan=0.0)                 # 全 -inf 行防 NaN
            attn_list.append(att)

        attn_stack = torch.stack(attn_list, dim=1)               # [B, n_scope, n_img, Lt]

        # 每个粒度的对齐上下文 C_k = A_k V，作为选择器判断"哪个粒度选对了"的依据
        ctx_stack = torch.einsum("bklm,bmd->bkld", attn_stack, v)        # [B, K, n_img, D]

        pool_q = img.mean(dim=1)                                 # 图像区域无 padding
        pool_inter_ctx = ctx_stack.mean(dim=2)                   # [B, K, D]（跨模态聚合）

        ctx = torch.cat(
            [
                pool_q.unsqueeze(1).expand(-1, ctx_stack.size(1), -1),
                pool_kv.unsqueeze(1).expand(-1, ctx_stack.size(1), -1),
                pool_inter_ctx
            ],
            dim=-1,
        )                                                        # [B, K, 3D]

        alpha = self.selector(ctx, tau, training)                # [B, n_scope]
        A = torch.einsum("bl,blnm->bnm", alpha, attn_stack)      # [B, n_img, Lt]
        C = torch.bmm(A, v)                                      # [B, n_img, D]
        # Dropout is applied once by the block's residual branch.
        C = self.linear_merge(C)
        return C, A, alpha


class TextToImageBlock(nn.Module):
    """文本侧精修块：文本流 query 图像流（对齐注意力 + 自注意力 + FFN，残差 + LayerNorm）。"""

    def __init__(
        self,
        d_model: int,
        levels: tuple,
        nhead: int,
        dropout: float = 0.5,
        anchor_mode: str = "hard",
    ):
        super().__init__()
        self.cross = TextToImageAlignedAttention(
            d_model=d_model,
            levels=levels,
            dropout=dropout,
            anchor_mode=anchor_mode,
        )
        self.sa = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop2 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop3 = nn.Dropout(dropout)

    def forward(
        self,
        text: Tensor,
        img: Tensor,
        pad_mask: Optional[Tensor],
        tau: float,
        training: bool,
        anchors: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        C, A, alpha = self.cross(text, img, pad_mask, tau, training, anchors=anchors)
        text = self.norm1(text + self.drop1(C))
        h, _ = self.sa(text, text, text, key_padding_mask=pad_mask, need_weights=False)
        text = self.norm2(text + self.drop2(h))
        text = self.norm3(text + self.drop3(self.ffn(text)))
        if pad_mask is not None:
            text = text.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        return text, A, alpha


class TextToImageStack(nn.Module):
    """Text refinement blocks with progressively finer visual windows."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dropout: float = 0.5,
        anchor_mode: str = "hard",
    ):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                TextToImageBlock(
                    d_model=d_model,
                    levels=GRID_LEVELS[: i + 1],
                    nhead=nhead,
                    dropout=dropout,
                    anchor_mode=anchor_mode,
                )
                for i in range(len(GRID_LEVELS))
            ]
        )

    def forward(
        self,
        text: Tensor,
        img: Tensor,
        pad_mask: Optional[Tensor],
        tau: float,
        training: bool,
        anchors: Optional[Tensor] = None,
    ) -> tuple[Tensor, list[Tensor], list[Tensor]]:
        alphas = []
        attns = []
        for block in self.blocks:
            text, A, alpha = block(text, img, pad_mask, tau, training, anchors=anchors)
            alphas.append(alpha)
            attns.append(A)
        return text, alphas, attns


class ImageToTextBlock(nn.Module):
    """Refine image queries using the current textual representation."""

    def __init__(
        self,
        d_model: int,
        levels: tuple,
        nhead: int,
        dropout: float = 0.5,
        anchor_mode: str = "hard",
    ):
        super().__init__()
        # 翻转方向：img 作 query、token 作 k/v，掩码 = 文本局部窗口
        self.cross = ImageToTextAlignedAttention(
            d_model=d_model,
            levels=levels,
            dropout=dropout,
            anchor_mode=anchor_mode,
        )
        self.sa = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop2 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop3 = nn.Dropout(dropout)

    def forward(
        self,
        img: Tensor,
        tokens: Tensor,
        pad_mask: Optional[Tensor],
        tau: float,
        training: bool,
    ) -> tuple[Tensor, Tensor, Tensor]:
        C, A, alpha = self.cross(img, tokens, pad_mask, tau, training)  # img q -> token k/v
        img = self.norm1(img + self.drop1(C))
        h, _ = self.sa(img, img, img, need_weights=False)              # 图像流自注意力（无 padding）
        img = self.norm2(img + self.drop2(h))
        img = self.norm3(img + self.drop3(self.ffn(img)))
        return img, A, alpha


class ImageToTextStack(nn.Module):
    """Image refinement blocks with progressively finer textual windows."""

    def __init__(
        self,
        d_model: int,
        nhead: int = 2,
        dropout: float = 0.5,
        anchor_mode: str = "hard",
    ):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                ImageToTextBlock(
                    d_model=d_model,
                    levels=TEXT_LEVELS[: i + 1],
                    nhead=nhead,
                    dropout=dropout,
                    anchor_mode=anchor_mode,
                )
                for i in range(len(TEXT_LEVELS))
            ]
        )

    def forward(
        self,
        img: Tensor,
        tokens: Tensor,
        pad_mask: Optional[Tensor],
        tau: float,
        training: bool,
    ) -> tuple[Tensor, list[Tensor], list[Tensor]]:
        alphas = []
        attns = []
        for block in self.blocks:
            img, A, alpha = block(img, tokens, pad_mask, tau, training)
            alphas.append(alpha)
            attns.append(A)
        return img, alphas, attns


class GrainSarcasmModel(nn.Module):
    """Bidirectional GRAIN with synchronous refinement and concatenation fusion."""

    def __init__(
        self,
        model_args,
        hidden_dim: int = 768,
        num_classes: int = 2,
        max_length: int = 128,
        freeze_backbone: bool = True,
        roberta_layer: int = 1,
        dropout: float = 0.5,
        temperature: float = 10.0,
        tau_min: float = 0.5,
        anchor_mode: str = "hard",
    ):
        super().__init__()
        self.model_args = model_args
        self.num_classes = num_classes
        self.max_length = max_length
        self.freeze_backbone = freeze_backbone
        self.roberta_layer = roberta_layer
        self.dropout = dropout
        self.temperature = temperature

        self.encoder = MultiModalEncoder(
            model_args, max_length=max_length, roberta_layer=roberta_layer
        )
        if freeze_backbone:
            for p in self.encoder.text_encoder.parameters():
                p.requires_grad_(False)
            for p in self.encoder.image_encoder.parameters():
                p.requires_grad_(False)

        self.repr_dim = self.encoder.dim
        self.num_heads = 2

        # S-anchor 语义锚定：局部窗口中心由 query-对端 相似度决定
        # - "position"：线性投影锚定（可选，无周期回卷）
        # - "hard"    ：相似度 argmax 锚定（离散、不可微）
        # - "soft"    ：softmax 期望位置为中心的可微高斯软窗口
        if anchor_mode not in {"hard", "soft", "position"}:
            raise ValueError(f"Unsupported anchor mode: {anchor_mode}")
        self.anchor_mode = anchor_mode

        # 掩码窗口圈定的 token 集合即 span，每层粒度选择"文本局部窗口"跨模态交互
        self.image_text_stack = ImageToTextStack(
            d_model=self.repr_dim,
            nhead=self.num_heads,
            dropout=dropout,
            anchor_mode=anchor_mode,
        )

        self.text_image_stack = TextToImageStack(
            d_model=self.repr_dim,
            nhead=self.num_heads,
            dropout=dropout,
            anchor_mode=anchor_mode,
        )

        self.main_classifier = nn.Sequential(
            nn.LayerNorm(2 * self.repr_dim),
            nn.Linear(2 * self.repr_dim, self.repr_dim),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(self.repr_dim, num_classes),
        )
        # 粒度选择温度退火：训练早期 tau=tau_max（软选择+噪声，探索），
        # 逐步指数退火到 tau_min（锐化选择，让粒度选择真正分化）。
        # 修复：恒温 tau=10 会让 alpha≈均匀（entropy≈ln4），选择失去意义。
        # 若想复现恒温行为，令 tau_min == temperature 即可。
        self.tau_max = temperature
        self.tau_min = tau_min

        self.register_buffer("global_step", torch.zeros(1))
        self.register_buffer("total_steps", torch.ones(1))

        self.config = PretrainedConfig()
        self.config.keys_to_ignore_at_inference = [
            "features",
            "t_pool",
            "v_pool",
            "alignment_map",
            "selector_alpha",
            "selector_entropy",
            "scope_usage",
            "tau",
            "span_selector_alpha",
            "span_selector_entropy",
            "anchor_drift",
            "main_loss",
            "loss",
        ]

    def refine(self, text, img, pad_mask, tau, training):
        """Update both streams from the same previous-layer states."""
        alphas, attns, span_alphas, span_attns = [], [], [], []
        for text_block, image_block in zip(self.text_image_stack.blocks, self.image_text_stack.blocks):
            next_text, attn, alpha = text_block(text, img, pad_mask, tau, training)
            next_img, span_attn, span_alpha = image_block(img, text, pad_mask, tau, training)
            text, img = next_text, next_img
            alphas.append(alpha)
            attns.append(attn)
            span_alphas.append(span_alpha)
            span_attns.append(span_attn)
        return text, img, alphas, attns, span_alphas, span_attns

    def set_step(self, step, total):
        self.global_step.fill_(float(step))
        self.total_steps.fill_(float(total))

    def _anneal_tau(self):
        """粒度选择温度退火：tau 从 tau_max 指数退到 tau_min（随训练进度）。

        training_step 中 set_step(global_step, max_steps) 维护进度；
        训练结束/评估时 global_step≈total_steps，即 tau≈tau_min（选择锐化）。
        """
        progress = min(float(self.global_step.item()) / max(1.0, float(self.total_steps.item())), 1.0)
        return self.tau_max * ((self.tau_min / self.tau_max) ** progress)

    @staticmethod
    def _mask_invalid_tokens(tokens: Tensor, attention_mask: Optional[Tensor]):
        if attention_mask is None:
            return tokens
        if attention_mask.dim() == 2:
            return tokens * attention_mask.unsqueeze(-1).to(tokens.dtype)
        return tokens

    def forward(
        self,
        image,
        text_input_ids,
        text_attention_mask,
        label=None,
    ):
        enc = self.encoder.encode_full(text_input_ids, text_attention_mask, image)
        tokens = self._mask_invalid_tokens(enc["text_tokens"], text_attention_mask)
        img = enc["image_patches"]

        pad_mask = text_attention_mask.eq(0) if text_attention_mask is not None else None

        tau = self._anneal_tau()

        text, img_refined, alphas, attns, span_alphas, _span_attns = self.refine(
            tokens, img, pad_mask, tau, self.training
        )
        span_selector_alpha = span_alphas[-1]
        span_selector_entropy = -(
            span_selector_alpha.clamp_min(EPS) * span_selector_alpha.clamp_min(EPS).log()
        ).sum(dim=-1).mean()

        valid = (~pad_mask).to(text.dtype) if pad_mask is not None else torch.ones_like(text[..., 0])
        t_pool = (text * valid.unsqueeze(-1)).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0).unsqueeze(-1)
        v_pool = img_refined.mean(dim=1)

        main_logits = self.main_classifier(torch.cat([t_pool, v_pool], dim=-1))

        alpha_p = alphas[-1]
        selector_entropy = -(alpha_p.clamp_min(EPS) * alpha_p.clamp_min(EPS).log()).sum(dim=-1).mean()
        scope_usage = alpha_p.mean(dim=0).detach()

        # 语义锚点监控：最后层每个文本单元的语义锚点相对其位置锚点（线性投影）的漂移率
        anchor_drift = torch.zeros((), device=img.device)
        if self.anchor_mode in ("hard", "soft"):
            last_cross = self.text_image_stack.blocks[-1].cross
            Lv = img.size(1)
            pos = linear_anchors(text.size(1), Lv, img.device)   # 位置锚定（线性投影）参考
            if self.anchor_mode == "hard" and last_cross.last_anchor_cells is not None:
                drift = (last_cross.last_anchor_cells != pos.unsqueeze(0)).float()   # [B, Lt]
            elif self.anchor_mode == "soft" and last_cross.last_exp_cell is not None:
                drift = (last_cross.last_exp_cell - pos.unsqueeze(0).float()).abs() / float(Lv)
            else:
                drift = None
            if drift is not None:
                if pad_mask is not None:
                    drift = drift * (~pad_mask).float()
                anchor_drift = drift.mean()

        outputs = {
            "logits": main_logits,
            "main_logits": main_logits,
            "features": torch.cat([t_pool, v_pool], dim=-1),
            "t_pool": t_pool,
            "v_pool": v_pool,
            # 当前粒度选择温度（监控退火曲线）
            "tau": tau,
            # 最终层混合对齐图与粒度选择分布（监控用）
            "alignment_map": attns[-1],
            "selector_alpha": alpha_p,
            "selector_entropy": selector_entropy,
            "scope_usage": scope_usage,
            # 文本侧堆栈粒度选择监控
            "span_selector_alpha": span_selector_alpha,
            "span_selector_entropy": span_selector_entropy,
            # S-anchor 漂移监控
            "anchor_drift": anchor_drift,
        }

        if label is not None:
            main_loss = F.cross_entropy(main_logits, label)
            loss = main_loss

            outputs.update(
                {
                    "loss": loss,
                    "main_loss": main_loss,
                    "selector_entropy": selector_entropy,
                }
            )
        return outputs
