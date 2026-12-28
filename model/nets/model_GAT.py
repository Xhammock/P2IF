from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
import dgl.nn as dglnn

from model.layers.projection_head import ProjectionHead


class GATEncoder(nn.Module):
    """
    基于空间邻接图的多层 GAT 编码器（DGL GATConv）。
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_layers: int = 1,
        num_heads: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert hidden_dim % num_heads == 0, "hidden_dim 必须能被 num_heads 整除"
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        layers = []
        dims = [in_dim] + [hidden_dim] * num_layers
        for i in range(num_layers):
            layers.append(
                dglnn.GATConv(
                    in_feats=dims[i],
                    out_feats=self.head_dim,
                    num_heads=num_heads,
                    feat_drop=dropout,
                    attn_drop=dropout,
                    activation=F.elu if i < num_layers - 1 else None,
                    allow_zero_in_degree=True,
                )
            )
        self.layers = nn.ModuleList(layers)
        self.dropout = nn.Dropout(dropout)

    def forward(self, g: dgl.DGLGraph, feats: torch.Tensor) -> torch.Tensor:
        h = feats
        for i, layer in enumerate(self.layers):
            h = layer(g, h)
            h = h.reshape(h.shape[0], -1)
            if i < len(self.layers) - 1:
                h = self.dropout(h)
        return h


class UrbanModelGAT(nn.Module):
    """
    GAT 基线：单编码器 + 空间邻接图。

    - 仅使用空间邻接图 g_spatial，节点特征为地点多模态特征（可选是否含街景）
    - GAT 编码器学习地点嵌入
    - use_contrastive=True 时使用基础 NT-Xent；False 时不训练，仅前向编码
    """

    def __init__(
        self,
        dims: Dict[str, int],
        hidden_dim: int = 256,
        gat_layers: int = 1,
        n_heads: int = 4,
        dropout: float = 0.1,
        proj_dim: int = 128,
        tau: float = 0.1,
        use_street: bool = False,
        use_contrastive: bool = True,
        loss_weight: Dict[str, float] | None = None,
        # 以下参数保留仅为兼容旧配置，不再使用
        sage_layers: int | None = None,
        feat_drop_ratio: float = 0.0,
        edge_drop_ratio: float = 0.0,
        noise_std: float = 0.0,
        od_mask_topk: int = 0,
    ):
        super().__init__()
        self.dims = dims
        self.tau = tau
        self.use_contrastive = use_contrastive

        street_dim = int(dims.get("street", 0)) if use_street else 0
        in_dim = dims["poi"] + dims["res"] + dims["vis"] + street_dim

        self.gat = GATEncoder(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            num_layers=gat_layers,
            num_heads=n_heads,
            dropout=dropout,
        )
        self.proj = ProjectionHead(hidden_dim, hidden_dim, proj_dim)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict]:
        h, z = self._encode_once(batch)

        if self.use_contrastive:
            _, z2 = self._encode_once(batch)
            loss = self._basic_ntxent(z, z2, self.tau)
        else:
            loss = torch.zeros((), device=z.device)

        return loss, {
            "loss": loss.item(),
            "h_spatial": h,
            "h_od": torch.zeros_like(h),
            "z": z,
            "use_contrastive": self.use_contrastive,
        }

    def encode(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        返回 GAT 输出、占位 OD 输出（全零）以及投影后的表征 z（已 L2 归一化）。
        """
        h, z = self._encode_once(batch)
        return h, torch.zeros_like(h), z

    def _encode_once(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        g_spatial = batch["g_spatial"]
        feats = batch["feat"]
        h = self.gat(g_spatial, feats)
        z = F.normalize(self.proj(h), dim=-1)
        return h, z

    @staticmethod
    def _basic_ntxent(z1: torch.Tensor, z2: torch.Tensor, tau: float) -> torch.Tensor:
        logits = torch.matmul(z1, z2.t()) / tau
        labels = torch.arange(z1.size(0), device=z1.device)
        loss_ab = F.cross_entropy(logits, labels)
        loss_ba = F.cross_entropy(logits.t(), labels)
        return 0.5 * (loss_ab + loss_ba)
