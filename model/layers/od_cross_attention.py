import math

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
import dgl
import dgl.function as fn
from dgl.nn.functional import edge_softmax


def orient_od_graph_destination_query(g: dgl.DGLGraph) -> dgl.DGLGraph:
    """把数据集中的 OD 边翻成「起点 → 目的地」。

    `urban_dataset` 存边时 src=目的地、dst=起点。人口—场所交互要求：
    目的地提供 Query，起点提供 Key/Value，消息聚合到目的地。
    新图的边顺序与原图一致，因此外部传入的 edge_flow[i] 仍对应该边。
    """
    src, dst = g.edges()
    return dgl.graph((dst, src), num_nodes=g.num_nodes(), device=src.device)


class ODCrossAttention(nn.Module):
    """
    基于 OD 图的多头交叉注意力，带边偏置（flow）。

    数据集存边为 src=目的地、dst=起点。forward 会先翻成
    src=起点（Key/Value）、dst=目的地（Query），再聚合到目的地。
    分数为 (K_起点 · Q_目的地) / sqrt(d) + flow bias。

    设计目标：让不同 head 负责不同模态的交叉注意力（语义分工）。
    - head0: res -> poi (仅用于计算注意力分数)
    - head1: res -> vis (仅用于计算注意力分数)
    - head2: res -> fused(poi+vis+street) (仅用于计算注意力分数)
    - head3: res -> street (仅用于计算注意力分数，街景专用)
    - 若 n_heads > 4：head4... 默认也使用 fused (仅用于计算注意力分数)
    - Value 使用整体特征 h_spatial，而不是子空间特征
    """

    def __init__(
        self,
        in_q_dim: int,
        in_poi_dim: int,
        in_vis_dim: int,
        in_street_dim: int,
        in_fused_dim: int,
        hidden_dim: int,
        n_heads: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert hidden_dim % n_heads == 0, "hidden_dim 必须能被 n_heads 整除"
        assert n_heads >= 4, "为了实现 head0/1/2/3 的模态分工，n_heads 必须 >= 4"
        self.head_dim = hidden_dim // n_heads
        self.n_heads = n_heads

        self.w_q = nn.Linear(in_q_dim, hidden_dim, bias=False)
        # 每个模态各自映射到 head_dim，仅用于计算注意力分数（Key）
        # 支持消融实验：如果维度为0，则不创建对应的Linear层
        self.w_k_poi = nn.Linear(in_poi_dim, self.head_dim, bias=False) if in_poi_dim > 0 else None
        self.w_k_vis = nn.Linear(in_vis_dim, self.head_dim, bias=False) if in_vis_dim > 0 else None
        self.w_k_street = nn.Linear(
            in_street_dim, self.head_dim, bias=False) if in_street_dim > 0 else None
        self.w_k_fused = nn.Linear(in_fused_dim, self.head_dim, bias=False) if in_fused_dim > 0 else None
        # Value 使用整体特征，投影到 hidden_dim
        self.w_v = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.edge_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_heads),
        )
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        g: dgl.DGLGraph,
        q_feats: torch.Tensor,
        poi_feats: torch.Tensor,
        vis_feats: torch.Tensor,
        street_feats: torch.Tensor,
        fused_feats: torch.Tensor,
        edge_flow: torch.Tensor,
        h_spatial: torch.Tensor,
    ):
        """
        g: OD 图。数据集约定 src=目的地、dst=起点；本函数内部会翻成起点→目的地。
        q_feats: [N, q_dim]，用于 Query（来自 res 子向量，读目的地节点）
        poi_feats: [N, poi_dim]，用于 head0 的 Key（仅用于计算注意力分数）
        vis_feats: [N, vis_dim]，用于 head1 的 Key（仅用于计算注意力分数）
        street_feats: [N, street_dim]，用于 head3 的 Key（仅用于计算注意力分数，街景专用）
        fused_feats: [N, fused_dim]，用于 head2(及其后续 head) 的 Key（仅用于计算注意力分数）
        edge_flow: [E, 1]，流量特征
        h_spatial: [N, hidden_dim]，整体特征，用于 Value（聚合时使用）
        """
        n = q_feats.shape[0]
        device = q_feats.device

        # Query: 使用子空间特征
        q = self.w_q(q_feats).view(n, self.n_heads, self.head_dim)

        # Key: 按 head 分配不同模态的子空间特征（仅用于计算注意力分数）
        k = torch.zeros((n, self.n_heads, self.head_dim),
                        device=device, dtype=q.dtype)

        # 支持消融实验：如果某个模态被禁用（维度为0），使用fused或零向量
        # 先计算所有可用的k值
        k_poi = self.w_k_poi(poi_feats) if self.w_k_poi is not None else None
        k_vis = self.w_k_vis(vis_feats) if self.w_k_vis is not None else None
        k_fused = self.w_k_fused(fused_feats) if self.w_k_fused is not None else None

        # head0: 使用POI（如果可用），否则使用fused或零向量
        if k_poi is not None:
            k[:, 0, :] = k_poi
        elif k_fused is not None:
            k[:, 0, :] = k_fused
        # 否则保持为0（已在初始化时设为0）

        # head1: 使用vis（如果可用），否则使用fused或零向量
        if k_vis is not None:
            k[:, 1, :] = k_vis
        elif k_fused is not None:
            k[:, 1, :] = k_fused
        # 否则保持为0

        # head2: 使用fused（如果可用）
        if k_fused is not None:
            k[:, 2, :] = k_fused

        # head3 使用街景特征
        if self.w_k_street is not None:
            k_street = self.w_k_street(street_feats)  # [N, head_dim]
            k[:, 3, :] = k_street
            # head4 及以后使用 fused（如果fused可用）
            if self.n_heads > 4 and self.w_k_fused is not None:
                k[:, 4:, :] = k_fused.unsqueeze(
                    1).expand(-1, self.n_heads - 4, -1)
        else:
            # 如果没有街景，head3 及以后都使用 fused（如果fused可用）
            if self.n_heads > 3 and self.w_k_fused is not None:
                k[:, 3:, :] = k_fused.unsqueeze(
                    1).expand(-1, self.n_heads - 3, -1)

        # Value: 使用整体特征 h_spatial，投影到 hidden_dim
        v = self.w_v(h_spatial)  # [N, hidden_dim]
        # 将 Value 按 head 分割，每个 head 使用 head_dim 维度
        v = v.view(n, self.n_heads, self.head_dim)  # [N, n_heads, head_dim]

        bias = self.edge_mlp(edge_flow).unsqueeze(-1)  # [E, heads, 1]

        # src=起点(Key/Value)，dst=目的地(Query)，聚合到目的地
        g = orient_od_graph_destination_query(g).local_var()
        g.ndata["q"] = q
        g.ndata["k"] = k
        g.ndata["v"] = v
        g.edata["bias"] = bias

        def compute_score(edges):
            score = (edges.src["k"] * edges.dst["q"]).sum(-1, keepdim=True)
            score = score / math.sqrt(self.head_dim) + edges.data["bias"]
            return {"score": score}

        g.apply_edges(compute_score)
        g.edata["a"] = edge_softmax(g, g.edata["score"])

        # 聚合：使用整体特征的 Value，按注意力权重聚合
        g.update_all(fn.u_mul_e("v", "a", "m"), fn.sum("m", "h"))
        h = g.ndata["h"].reshape(-1, self.n_heads * self.head_dim)
        q_residual = q.reshape(-1, self.n_heads * self.head_dim)
        h = self.dropout(self.out(h))
        return self.norm(h + q_residual)


class ODCrossAttentionUnified(nn.Module):
    """
    消融变体：去除分模态交互机制（W/o Interaction）。

    与 ODCrossAttention 的差异：
    - 不再为不同 head 指派不同模态 Key 子空间；
    - 只使用“全模态融合特征 fused_feats”作为 Key，且所有 head 共用同一套 Key；
    - Value 仍使用整体特征 h_spatial。
    """

    def __init__(
        self,
        in_q_dim: int,
        in_fused_dim: int,
        hidden_dim: int,
        n_heads: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        assert hidden_dim % n_heads == 0, "hidden_dim 必须能被 n_heads 整除"
        self.head_dim = hidden_dim // n_heads
        self.n_heads = n_heads

        self.w_q = nn.Linear(in_q_dim, hidden_dim, bias=False)
        self.w_k = nn.Linear(in_fused_dim, self.head_dim, bias=False) if in_fused_dim > 0 else None
        self.w_v = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.edge_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_heads),
        )
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        g: dgl.DGLGraph,
        q_feats: torch.Tensor,
        fused_feats: torch.Tensor,
        edge_flow: torch.Tensor,
        h_spatial: torch.Tensor,
    ):
        n = q_feats.shape[0]
        device = q_feats.device

        q = self.w_q(q_feats).view(n, self.n_heads, self.head_dim)

        k = torch.zeros((n, self.n_heads, self.head_dim), device=device, dtype=q.dtype)
        if self.w_k is not None:
            k_shared = self.w_k(fused_feats)  # [N, head_dim]
            k = k_shared.unsqueeze(1).expand(-1, self.n_heads, -1).contiguous()

        v = self.w_v(h_spatial).view(n, self.n_heads, self.head_dim)
        bias = self.edge_mlp(edge_flow).unsqueeze(-1)  # [E, heads, 1]

        # 与 ODCrossAttention 相同：Query 在目的地，Key 在起点
        g = orient_od_graph_destination_query(g).local_var()
        g.ndata["q"] = q
        g.ndata["k"] = k
        g.ndata["v"] = v
        g.edata["bias"] = bias

        def compute_score(edges):
            score = (edges.src["k"] * edges.dst["q"]).sum(-1, keepdim=True)
            score = score / math.sqrt(self.head_dim) + edges.data["bias"]
            return {"score": score}

        g.apply_edges(compute_score)
        g.edata["a"] = edge_softmax(g, g.edata["score"])

        g.update_all(fn.u_mul_e("v", "a", "m"), fn.sum("m", "h"))
        h = g.ndata["h"].reshape(-1, self.n_heads * self.head_dim)
        q_residual = q.reshape(-1, self.n_heads * self.head_dim)
        h = self.dropout(self.out(h))
        return self.norm(h + q_residual)


class PopulationPlaceInteraction(nn.Module):
    """人口—场所交互，对应草稿公式 (10)–(16)。

    目的地的各模态特征作 Query，起点的居民画像同时作 Key 和 Value。
    流量只作为每条分支的注意力偏置。聚合结果再线性投影成 h_flow。
    与空间表征的残差相加在模块外完成，这里不再把 Query 加回去。
    """

    def __init__(
        self,
        poi_dim: int,
        res_dim: int,
        inc_dim: int,
        street_dim: int,
        hidden_dim: int,
        head_dim: int = 64,
        dropout: float = 0.1,
        use_flow_bias: bool = True,
        flow_logit_scale: float = 0.0,
        # residential：Key/Value 只用居民画像。full：Key/Value 用全部节点特征（W/o-Res）。
        kv_source: str = "residential",
        # modality：目的地各模态分别作 Query。unified：一个融合 Query（W/o Interaction）。
        query_mode: str = "modality",
    ):
        super().__init__()
        self.poi_dim = int(poi_dim)
        self.res_dim = int(res_dim)
        self.inc_dim = int(inc_dim)
        self.street_dim = int(street_dim)
        self.head_dim = int(head_dim)
        self.use_flow_bias = bool(use_flow_bias)
        self.flow_logit_scale = float(flow_logit_scale)
        self.kv_source = str(kv_source)
        self.query_mode = str(query_mode)
        if self.kv_source not in ("residential", "full"):
            raise ValueError(f"未知 kv_source: {self.kv_source}")
        if self.query_mode not in ("modality", "unified"):
            raise ValueError(f"未知 query_mode: {self.query_mode}")
        if self.kv_source == "residential" and self.res_dim <= 0:
            raise ValueError("居民画像维度必须大于 0，Key/Value 来自该模态")

        feat_dim = self.poi_dim + self.res_dim + self.inc_dim + self.street_dim
        branches = []
        self.q_unified = None
        self.q_poi = None
        self.q_res = None
        self.q_inc = None
        self.q_street = None
        if self.query_mode == "unified":
            self.q_unified = nn.Linear(feat_dim, self.head_dim, bias=False)
            branches.append("unified")
        else:
            if self.poi_dim > 0:
                self.q_poi = nn.Linear(self.poi_dim, self.head_dim, bias=False)
                branches.append("poi")
            if self.res_dim > 0:
                self.q_res = nn.Linear(self.res_dim, self.head_dim, bias=False)
                branches.append("res")
            if self.inc_dim > 0:
                self.q_inc = nn.Linear(self.inc_dim, self.head_dim, bias=False)
                branches.append("inc")
            if self.street_dim > 0:
                self.q_street = nn.Linear(self.street_dim, self.head_dim, bias=False)
                branches.append("street")
        self.branches = branches

        kv_dim = feat_dim if self.kv_source == "full" else self.res_dim
        self.w_k = nn.Linear(kv_dim, self.head_dim, bias=False)
        self.w_v = nn.Linear(kv_dim, self.head_dim, bias=False)
        n_branches = len(branches)
        self.edge_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_branches),
        )
        self.out = nn.Linear(n_branches * self.head_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self._flow_unique_cache = None

    def _queries(self, feats: torch.Tensor) -> torch.Tensor:
        if self.query_mode == "unified":
            return self.q_unified(feats).unsqueeze(1)
        idx = 0
        queries = []
        if self.q_poi is not None:
            queries.append(self.q_poi(feats[:, idx:idx + self.poi_dim]))
        idx += self.poi_dim
        if self.q_res is not None:
            queries.append(self.q_res(feats[:, idx:idx + self.res_dim]))
        idx += self.res_dim
        if self.q_inc is not None:
            queries.append(self.q_inc(feats[:, idx:idx + self.inc_dim]))
        idx += self.inc_dim
        if self.q_street is not None:
            queries.append(self.q_street(feats[:, idx:idx + self.street_dim]))
        return torch.stack(queries, dim=1)

    def _residential(self, feats: torch.Tensor) -> torch.Tensor:
        idx = self.poi_dim
        return feats[:, idx:idx + self.res_dim]

    def forward(self, g: dgl.DGLGraph, feats: torch.Tensor, edge_flow: torch.Tensor) -> torch.Tensor:
        kv = feats if self.kv_source == "full" else self._residential(feats)
        q = self._queries(feats)
        n_branches = q.shape[1]
        k = self.w_k(kv).unsqueeze(1).expand(-1, n_branches, -1).contiguous()
        v = self.w_v(kv).unsqueeze(1).expand(-1, n_branches, -1).contiguous()
        bias = None
        if self.use_flow_bias:
            if edge_flow.shape[0] > 500_000:
                cache_key = (edge_flow.data_ptr(), edge_flow.shape[0], str(edge_flow.device))
                if self._flow_unique_cache is None or self._flow_unique_cache[0] != cache_key:
                    uniq, inv = torch.unique(edge_flow.reshape(-1), return_inverse=True)
                    self._flow_unique_cache = (cache_key, uniq.unsqueeze(-1), inv)
                _, uniq_in, inv = self._flow_unique_cache
                if uniq_in.shape[0] < edge_flow.shape[0] * 0.5:
                    bias = self.edge_mlp(uniq_in)[inv].unsqueeze(-1)
                else:
                    chunks = []
                    for start in range(0, edge_flow.shape[0], 500_000):
                        sub = edge_flow[start:start + 500_000]
                        chunks.append(checkpoint(self.edge_mlp, sub, use_reentrant=False) if self.training else self.edge_mlp(sub))
                    bias = torch.cat(chunks, dim=0).unsqueeze(-1)
            else:
                bias = self.edge_mlp(edge_flow).unsqueeze(-1)
        if self.flow_logit_scale != 0.0:
            scaled = self.flow_logit_scale * edge_flow.view(-1, 1, 1)
            bias = scaled if bias is None else (bias + scaled)

        # 数据集存边 src=目的地、dst=起点；翻成起点 → 目的地后再聚合。
        g = orient_od_graph_destination_query(g).local_var()
        g.ndata["q"] = q
        g.ndata["k"] = k
        g.ndata["v"] = v

        # 使用 DGL 内置 SDDMM 核（fn.u_dot_v），数学上与 (edges.src["k"] * edges.dst["q"]).sum(-1, keepdim=True) 完全等价，
        # 但避免为百万级稠密 OD 边物化 [E, n_branches, head_dim] 中间张量（内存降百倍）。
        g.apply_edges(fn.u_dot_v("k", "q", "score"))
        score = g.edata["score"] / math.sqrt(self.head_dim)
        if bias is not None:
            score = score + bias
        g.edata["a"] = edge_softmax(g, score)
        g.update_all(fn.u_mul_e("v", "a", "m"), fn.sum("m", "h"))
        if "h" not in g.ndata:
            h = feats.new_zeros(feats.shape[0], n_branches * self.head_dim)
        else:
            h = g.ndata["h"].reshape(feats.shape[0], n_branches * self.head_dim)
        return self.dropout(self.out(h))
