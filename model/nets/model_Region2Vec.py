from __future__ import annotations

import math
import os
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
from torch.nn.modules.module import Module
from torch.nn.parameter import Parameter


class GraphConvolution(Module):
    """
    原始 Region2Vec GCN 层（Kipf & Welling 2017）。
    摘自 Region2vec-master/code/layers.py
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1.0 / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        support = torch.mm(input, self.weight)
        output = torch.mm(adj, support)
        if self.bias is not None:
            return output + self.bias
        return output


class Region2VecGCN(nn.Module):
    """
    原始 Region2Vec 编码器：两层 GCN。
    摘自 Region2vec-master/code/models.py（损失计算使用 raw output，而非 softmax）。
    """

    def __init__(self, nfeat: int, nhid: int, nout: int, dropout: float):
        super().__init__()
        self.gc1 = GraphConvolution(nfeat, nhid)
        self.gc2 = GraphConvolution(nhid, nout)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.gc1(x, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        x = self.gc2(x, adj)
        return x


def _normalized_spatial_adj(g_spatial: dgl.DGLGraph, device: torch.device) -> torch.Tensor:
    """将空间邻接图转为行归一化邻接矩阵（加自环），与原始 Region2Vec 一致。"""
    num_nodes = g_spatial.num_nodes()
    adj = torch.zeros((num_nodes, num_nodes), device=device, dtype=torch.float32)
    if g_spatial.num_edges() > 0:
        src, dst = g_spatial.edges()
        src = src.to(device)
        dst = dst.to(device)
        adj[src, dst] = 1.0
        adj[dst, src] = 1.0
    adj = adj + torch.eye(num_nodes, device=device)
    rowsum = adj.sum(dim=1, keepdim=True).clamp(min=1e-12)
    return adj / rowsum


class UrbanModel(nn.Module):
    """
    Region2Vec 基线（对齐 Region2vec-master 原版实现）：

    - 编码器：空间邻接图上的两层 GCN，节点特征为地点属性
    - 损失：基于 OD 流动矩阵的 div / divreg 社区导向损失 + 跳距空间约束
    - 不使用 OD 图编码、不使用交叉注意力、不使用双层结构
    """

    def __init__(
        self,
        dims: Dict[str, int],
        hidden_dim: int = 128,
        embed_dim: int = 128,
        dropout: float = 0.1,
        use_street: bool = True,
        loss_eps: float = 1e-15,
        hops_threshold: float = 5,
        hops_matrix_path: str | None = None,
        loss_type: str = "divreg",
        anti_collapse_weight: float = 1.0,
        # 兼容旧配置，不再使用
        sage_layers: int | None = None,
        n_heads: int | None = None,
        proj_dim: int | None = None,
        spatial_lambda: float = 0.1,
        loss_weight: Dict[str, float] | None = None,
    ):
        super().__init__()
        self.dims = dims
        self.loss_eps = loss_eps
        self.hops_threshold = hops_threshold
        self.hops_matrix_path = hops_matrix_path
        self.loss_type = loss_type
        self.anti_collapse_weight = anti_collapse_weight

        if embed_dim is None and proj_dim is not None:
            embed_dim = proj_dim
        self.embed_dim = int(embed_dim)

        if not self.hops_matrix_path:
            raise ValueError("必须提供 hops_matrix_path 参数，跳距矩阵文件路径不能为空")

        street_dim = int(dims.get("street", 0)) if use_street else 0
        nfeat = int(dims["poi"]) + int(dims["res"]) + int(dims["vis"]) + street_dim

        self.gcn = Region2VecGCN(
            nfeat=nfeat,
            nhid=hidden_dim,
            nout=self.embed_dim,
            dropout=dropout,
        )

        self._hops_weight_matrix: torch.Tensor | None = None
        self._hops_weight_matrix_num_nodes: int | None = None
        self._spatial_adj: torch.Tensor | None = None
        self._spatial_adj_num_nodes: int | None = None
        self._spatial_adj_num_edges: int | None = None

    def forward(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict]:
        emb = self._encode(batch)
        loss, info = self._region2vec_loss(emb, batch["g_od"], device=emb.device)
        info.update({
            "h_spatial": emb,
            "h_od": torch.zeros_like(emb),
            "z": emb,
            "emb_std": emb.std().item(),
        })
        return loss, info

    def encode(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        emb = self._encode(batch)
        return emb, torch.zeros_like(emb), emb

    def _encode(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        g_spatial = batch["g_spatial"]
        feats = batch["feat"]
        device = feats.device
        adj = self._get_spatial_adj(g_spatial, device)
        return self.gcn(feats, adj)

    def _get_spatial_adj(self, g_spatial: dgl.DGLGraph, device: torch.device) -> torch.Tensor:
        num_nodes = g_spatial.num_nodes()
        num_edges = g_spatial.num_edges()
        if (
            self._spatial_adj is not None
            and self._spatial_adj.device == device
            and self._spatial_adj_num_nodes == num_nodes
            and self._spatial_adj_num_edges == num_edges
        ):
            return self._spatial_adj

        adj = _normalized_spatial_adj(g_spatial, device)
        self._spatial_adj = adj
        self._spatial_adj_num_nodes = num_nodes
        self._spatial_adj_num_edges = num_edges
        return adj

    def _load_hops_weight_matrix(self, num_nodes: int, device: torch.device) -> torch.Tensor:
        if (
            self._hops_weight_matrix is not None
            and self._hops_weight_matrix.device == device
            and self._hops_weight_matrix_num_nodes == num_nodes
        ):
            return self._hops_weight_matrix

        if not os.path.exists(self.hops_matrix_path):
            raise FileNotFoundError(f"跳距矩阵文件不存在: {self.hops_matrix_path}")

        hops_m = np.loadtxt(self.hops_matrix_path, delimiter=",")
        assert hops_m.shape[0] == hops_m.shape[1] == num_nodes, (
            f"跳距矩阵尺寸不匹配: 期望 {num_nodes}x{num_nodes}, 实际 {hops_m.shape}"
        )

        zero_entries = hops_m < self.hops_threshold
        hops_m_weighted = 1 / (np.log(hops_m + self.loss_eps) + 1)
        hops_m_weighted[zero_entries] = 0

        if self._hops_weight_matrix is None:
            num_valid_hops = (~zero_entries).sum()
            if num_valid_hops > 0:
                print(
                    f"[跳距矩阵] 文件={self.hops_matrix_path}, 阈值={self.hops_threshold}, "
                    f"有效节点对数={num_valid_hops}/{num_nodes * num_nodes}"
                )
            else:
                print(
                    f"[警告] 跳距矩阵中没有任何有效节点对（阈值={self.hops_threshold}），空间约束将无效"
                )

        hops_weight_matrix = torch.as_tensor(hops_m_weighted, device=device, dtype=torch.float32)
        self._hops_weight_matrix = hops_weight_matrix
        self._hops_weight_matrix_num_nodes = num_nodes
        return hops_weight_matrix

    def _build_flow_labels_and_masks(
        self,
        g_od: dgl.DGLGraph,
        num_nodes: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flow_matrix_raw = torch.zeros((num_nodes, num_nodes), device=device, dtype=torch.float32)

        if g_od.num_edges() > 0:
            src, dst = g_od.edges()
            src = src.to(device)
            dst = dst.to(device)

            if "flow_raw" in g_od.edata:
                flow_raw = g_od.edata["flow_raw"].to(device).view(-1).float()
            else:
                flow_normalized = g_od.edata["flow"].to(device).view(-1).float()
                flow_raw = torch.exp(flow_normalized.clamp(min=-10, max=10)) - 1.0
                flow_raw = flow_raw.clamp(min=0.0)

            flow_matrix_raw[src, dst] = torch.maximum(flow_matrix_raw[src, dst], flow_raw)
            flow_matrix_raw[dst, src] = flow_matrix_raw[src, dst]

        pos_mask = (flow_matrix_raw > 0).float()
        neg_mask = (flow_matrix_raw == 0).float()
        neg_mask.fill_diagonal_(0)
        flow_labels = torch.log(flow_matrix_raw + self.loss_eps)
        return flow_labels, pos_mask, neg_mask

    def _region2vec_loss(
        self,
        emb: torch.Tensor,
        g_od: dgl.DGLGraph,
        device: torch.device,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Region2Vec 原版 div / divreg 损失。
        摘自 Region2vec-master/code/train.py
        """
        num_nodes = emb.size(0)
        flow_labels, pos_mask, neg_mask = self._build_flow_labels_and_masks(
            g_od, num_nodes, device
        )

        pdist = torch.norm(emb[:, None] - emb, dim=2, p=2)

        loss_hops = torch.tensor(0.0, device=device)
        if self.hops_threshold > 1:
            hops_weight_matrix = self._load_hops_weight_matrix(num_nodes, device)
            loss_hops = torch.sum(pdist * hops_weight_matrix) + self.loss_eps
            num_hops_pairs = int((hops_weight_matrix > 0).sum().item())
        else:
            hops_weight_matrix = None
            num_hops_pairs = 0

        n_pos = pos_mask.sum()
        n_neg = neg_mask.sum()

        if self.loss_type == "div":
            loss_train = torch.sum(pdist * flow_labels * pos_mask) / (
                torch.sum(pdist * neg_mask) + loss_hops
            )
        elif self.loss_type == "divreg":
            if n_pos > 0 and n_neg > 0:
                loss_train = torch.sum(pdist * flow_labels * pos_mask) * n_neg / (
                    n_pos * (torch.sum(pdist * neg_mask) + loss_hops)
                )
            else:
                loss_train = torch.sum(pdist * flow_labels * pos_mask) / (
                    torch.sum(pdist * neg_mask) + loss_hops + self.loss_eps
                )
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        # 防止 divreg 把全部节点嵌入压成近常数（下游 R² 会变负）
        if self.anti_collapse_weight > 0:
            if neg_mask.sum() > 0:
                mean_neg_pdist = pdist[neg_mask.bool()].mean()
            else:
                mean_neg_pdist = pdist.mean()
            anti_collapse = torch.exp(-mean_neg_pdist.clamp(max=20.0))
            loss_train = loss_train + self.anti_collapse_weight * anti_collapse

        loss_pos_value = torch.sum(pdist * flow_labels * pos_mask).item() if n_pos > 0 else 0.0
        loss_neg_value = torch.sum(pdist * neg_mask).item() if n_neg > 0 else 0.0
        mean_neg_pdist_value = (
            pdist[neg_mask.bool()].mean().item() if neg_mask.sum() > 0 else pdist.mean().item()
        )

        info = {
            "loss": loss_train.item(),
            "loss_pos": loss_pos_value,
            "loss_neg": loss_neg_value,
            "loss_hops": loss_hops.item(),
            "loss_spatial": loss_hops.item(),
            "mean_neg_pdist": mean_neg_pdist_value,
            "num_pos_pairs": int(n_pos.item()),
            "num_neg_pairs": int(n_neg.item()),
            "num_hops_pairs": num_hops_pairs,
            "hops_weight_sum": hops_weight_matrix.sum().item() if hops_weight_matrix is not None else 0.0,
        }
        return loss_train, info
