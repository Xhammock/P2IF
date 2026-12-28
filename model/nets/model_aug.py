from typing import Dict, Tuple
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
import numpy as np

from model.layers.spatial_sage import SpatialSAGE
from model.layers.od_cross_attention import PopulationPlaceInteraction
from model.layers.projection_head import ProjectionHead
from model.nets.model_GAT import GATEncoder


def _load_grid_centers():
    """模型格网包围盒中心，顺序与 adjacency_ids 一致。缺失则返回 None。"""
    import struct
    from pathlib import Path

    root = Path("data")
    shp_path = root / "grid1" / "merged_grid_data.shp"
    dbf_path = root / "grid1" / "merged_grid_data.dbf"
    ids_path = root / "weekday" / "Spatial_Adjacency" / "adjacency_ids.txt"
    if not shp_path.exists() or not dbf_path.exists() or not ids_path.exists():
        return None
    ids = np.loadtxt(ids_path, dtype=np.int64)
    raw = dbf_path.read_bytes()
    nrec = struct.unpack_from("<I", raw, 4)[0]
    header = struct.unpack_from("<H", raw, 8)[0]
    fields = []
    pos = 32
    while raw[pos] != 0x0D:
        name = raw[pos:pos + 11].split(b"\x00", 1)[0].decode("ascii", "replace")
        length = raw[pos + 16]
        fields.append((name, length))
        pos += 32
    gwbh_at = None
    offset = 1
    for name, length in fields:
        if name == "GWBH":
            gwbh_at = offset
        offset += length
    if gwbh_at is None:
        return None
    gwbh = []
    rec = header
    width = offset
    glen = dict(fields)["GWBH"]
    for _ in range(nrec):
        gwbh.append(int(float(raw[rec + gwbh_at:rec + gwbh_at + glen].decode("ascii", "replace").strip() or "nan")))
        rec += width
    shp = shp_path.read_bytes()
    centers = []
    offset = 100
    while offset + 8 <= len(shp) and len(centers) < nrec:
        content = struct.unpack_from(">i", shp, offset + 4)[0] * 2
        if content <= 0 or offset + 8 + content > len(shp):
            break
        shape_type = struct.unpack_from("<i", shp, offset + 8)[0]
        if shape_type == 0:
            centers.append((np.nan, np.nan))
        else:
            xmin, ymin, xmax, ymax = struct.unpack_from("<4d", shp, offset + 12)
            centers.append(((xmin + xmax) / 2, (ymin + ymax) / 2))
        offset += 8 + content
    if len(centers) != len(gwbh):
        return None
    xy = np.full((len(ids), 2), np.nan, dtype=np.float32)
    index = {int(g): i for i, g in enumerate(ids)}
    for g, (x, y) in zip(gwbh, centers):
        i = index.get(int(g))
        if i is not None:
            xy[i, 0] = x
            xy[i, 1] = y
    if not np.isfinite(xy).all():
        fill = np.nanmean(xy, axis=0)
        bad = ~np.isfinite(xy)
        xy[bad] = np.take(fill, np.where(bad)[1])
    return torch.from_numpy(xy)


class FeedForward(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        hidden = dim * 2
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.net(x))


class UrbanModelAug(nn.Module):
    """
    空间 GraphSAGE 与人口—场所交互编码器。
    目的地各模态作 Query，起点居民画像作 Key/Value，流量作注意力偏置。
    两路表征残差融合后，用邻域约束的 NT-Xent 训练。
    """

    def __init__(
        self,
        dims: Dict[str, int],
        hidden_dim: int = 256,
        sage_layers: int = 1,
        n_heads: int = 4,
        dropout: float = 0.1,
        proj_dim: int = 128,
        loss_weight: Dict[str, float] | None = None,
        # 视图增强参数
        feat_drop_ratio: float = 0.1,
        edge_drop_ratio: float = 0.075,
        noise_std: float = 0.01,
        tau: float = 0.1,  # NT-Xent temperature
        street_proj_dim: int = 128,  # street 特征先降维后再融合
        # Spatial-aware NT-Xent：额外屏蔽 OD 强邻居
        # od_mask_topk == -1: 屏蔽所有有流量的节点对（flow > 0）
        # od_mask_topk > 0: 屏蔽每个节点流量最大的 top-k 个邻居
        # od_mask_topk <= 0 (且 != -1): 不屏蔽OD邻居
        od_mask_topk: int = 200,
        # 交互分支的边排序损失权重。对比损失不回传到 h_flow。
        flow_rank_weight: float = 0.1,
        # random：随机点对做负样本。destination：同一个目的地、随机另一个起点。
        flow_neg_mode: str = "random",
        # h_od 去塌缩（去相关）正则权重。0 表示关闭，保持旧行为。
        od_decor_weight: float = 0.0,
        # z 上的流量排序损失权重。0 表示关闭（z 不感知 OD 结构）。
        z_rank_weight: float = 0.0,
        # 融合处是否截断交互分支梯度。True=旧行为（h_od 只由排序损失训练）。
        fuse_detach: bool = True,
        # 交互分支形式：attention=完整 P2IF；flow_weighted=简单融合(流量加权)；
        # uniform=简单融合(均匀聚合，不看流量)。
        od_fusion_mode: str = "attention",
        # 注意力中是否使用流量偏置（消融：w/o Flow Bias）。
        use_flow_bias: bool = True,
        # residential：交互 Key/Value 只用居民画像。full：改为全部节点特征（W/o-Res）。
        kv_source: str = "residential",
        # modality：目的地各模态分别作 Query。unified：单一融合 Query（W/o Interaction）。
        query_mode: str = "modality",
        # NT-Xent 是否屏蔽空间邻居作为负样本（CL 2x2 消融用）。
        mask_spatial_neighbors: bool = True,
        # 对比损失形式：infonce=NT-Xent；mse=仅两视图对齐（消融：w/o CL）。
        cl_mode: str = "infonce",
        # 特征重建权重：从 h_spatial 解码回原始输入特征（去噪目标），
        # 保持骨干的绝对语义信息，改善树模型下游。0=关闭。
        feat_recon_weight: float = 0.0,
        # sage 保持原空间编码器。gat 时空间头改为 GAT，对比目标改为 h_spatial。
        spatial_encoder: str = "sage",
        gat_layers: int = 2,
        contrastive_target: str = "fusion",
        # 把节点自身特征线性加回 h_spatial，避免 GAT 把地点强度抹平。
        use_feature_skip: bool = False,
        # 在融合输出 h_fused 上加入门控局部残差分支，兼顾图上下文与节点自身尖锐特征。
        use_gated_input_skip: bool = False,
        # 标准化流量直接加到注意力分数上，MLP 不能把这项消掉。0 表示保持旧行为。
        flow_logit_scale: float = 0.0,
        # 用到达点和起点一起预测这条边的流量。到达总量默认只导出给下游，不写进对比向量。
        flow_decode: bool = False,
        volume_in_hidden: bool = False,
        # 重力基线预测规模和距离，隐向量只预测残差，避免解码器绕过表征。
        flow_residual: bool = False,
        # 消融实验参数：控制是否使用某个特征模态
        use_poi: bool = True,
        use_vis: bool = True,
        use_street: bool = True,
    ):
        super().__init__()
        self.dims = dims
        # 消融实验：根据use_poi、use_vis和use_street参数调整实际使用的维度
        self.use_poi = use_poi
        self.use_vis = use_vis
        self.use_street = use_street
        self.street_proj_dim = int(street_proj_dim)
        actual_poi_dim = dims["poi"] if use_poi else 0
        actual_vis_dim = dims["vis"] if use_vis else 0
        original_street_dim = dims.get("street", 0)
        actual_street_dim = self.street_proj_dim if (use_street and original_street_dim > 0) else 0
        in_dim = actual_poi_dim + dims["res"] + actual_vis_dim + actual_street_dim

        # 保存原始维度信息，用于从完整特征中提取需要的部分
        self.original_poi_dim = dims["poi"]
        self.original_vis_dim = dims["vis"]
        self.original_street_dim = original_street_dim
        self.res_dim = dims["res"]
        self.street_dim = actual_street_dim

        # 先将高维街景特征压缩到较小维度，缓解模态不平衡
        self.street_input_proj = (
            nn.Linear(self.original_street_dim, self.street_proj_dim)
            if self.street_dim > 0 else None
        )

        # 视图增强参数
        self.tau = tau
        self.feat_drop_ratio = feat_drop_ratio
        self.edge_drop_ratio = edge_drop_ratio
        self.noise_std = noise_std
        self.od_mask_topk = int(od_mask_topk)
        self.flow_rank_weight = float(flow_rank_weight)
        self.flow_neg_mode = str(flow_neg_mode)
        self.od_decor_weight = float(od_decor_weight)
        self.z_rank_weight = float(z_rank_weight)
        self.fuse_detach = bool(fuse_detach)
        self.od_fusion_mode = str(od_fusion_mode)
        self.mask_spatial_neighbors = bool(mask_spatial_neighbors)
        self.cl_mode = str(cl_mode)
        self.feat_recon_weight = float(feat_recon_weight)
        self.contrastive_target = str(contrastive_target)
        self.spatial_is_gat = str(spatial_encoder) == "gat"
        self.use_feature_skip = bool(use_feature_skip)
        self.use_gated_input_skip = bool(use_gated_input_skip)
        self.flow_logit_scale = float(flow_logit_scale)
        self.flow_decode = bool(flow_decode)
        self.volume_in_hidden = bool(volume_in_hidden)
        self.flow_residual = bool(flow_residual)
        self._h_fused = None
        self._inflow_log = None
        self.feature_skip = nn.Linear(in_dim, hidden_dim) if self.use_feature_skip else None
        if self.use_gated_input_skip:
            self.local_skip_mlp = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.local_skip_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        else:
            self.local_skip_mlp = None
            self.local_skip_gate = None

        # Spatial-aware NT-Xent：缓存"允许作为负样本"的mask（非邻居=True，邻居/自身=False）
        # 注意：会在forward里根据传入的原始空间图懒构建，并随device迁移
        self._spatial_allow_mask: torch.Tensor | None = None
        self._spatial_allow_mask_num_nodes: int | None = None
        self._spatial_allow_mask_num_edges: int | None = None

        # OD allow mask（按每个节点 top-k flow 选邻居并屏蔽）
        self._od_allow_mask: torch.Tensor | None = None
        self._od_allow_mask_num_nodes: int | None = None
        self._od_allow_mask_num_edges: int | None = None

        if self.spatial_is_gat:
            self.spatial = GATEncoder(
                in_dim, hidden_dim, num_layers=gat_layers,
                num_heads=n_heads, dropout=dropout)
        else:
            self.spatial = SpatialSAGE(
                in_dim, hidden_dim, num_layers=sage_layers, dropout=dropout)

        self.poi_dim = actual_poi_dim
        self.vis_dim = actual_vis_dim
        self.kv_source = str(kv_source)
        self.query_mode = str(query_mode)
        self.attn = PopulationPlaceInteraction(
            poi_dim=self.poi_dim,
            res_dim=self.res_dim,
            inc_dim=self.vis_dim,
            street_dim=self.street_dim,
            hidden_dim=hidden_dim,
            head_dim=hidden_dim // n_heads,
            dropout=dropout,
            use_flow_bias=use_flow_bias,
            flow_logit_scale=self.flow_logit_scale,
            kv_source=self.kv_source,
            query_mode=self.query_mode,
        )
        if self.od_fusion_mode != "attention":
            self.fusion_mlp = nn.Sequential(
                nn.Linear(in_dim + self.res_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.fusion_norm = nn.LayerNorm(hidden_dim)
        if self.feat_recon_weight > 0:
            recon_dim = (
                self.original_poi_dim + self.res_dim
                + self.original_vis_dim + self.original_street_dim
            )
            self.feat_decoder = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, recon_dim),
            )
        self.ffn_spatial = FeedForward(hidden_dim, dropout)
        self.fuse_norm = nn.LayerNorm(hidden_dim)
        self.ffn_od = FeedForward(hidden_dim, dropout)

        self.proj = ProjectionHead(hidden_dim, hidden_dim, proj_dim)
        if self.flow_decode:
            self.flow_dest = nn.Linear(hidden_dim, 1)
            self.flow_origin = nn.Linear(hidden_dim, 1)
            self.flow_proj_d = nn.Linear(hidden_dim, 32, bias=False)
            self.flow_proj_o = nn.Linear(hidden_dim, 32, bias=False)
            self.flow_spatial = nn.Linear(1, 1)
            self.gravity = nn.Linear(4, 1)
            if self.flow_residual:
                nn.init.zeros_(self.flow_dest.weight)
                nn.init.zeros_(self.flow_dest.bias)
                nn.init.zeros_(self.flow_origin.weight)
                nn.init.zeros_(self.flow_origin.bias)
                nn.init.zeros_(self.flow_proj_d.weight)
                nn.init.zeros_(self.flow_proj_o.weight)
            if self.volume_in_hidden:
                self.volume_proj = nn.Linear(1, hidden_dim)
                nn.init.zeros_(self.volume_proj.bias)
                nn.init.normal_(self.volume_proj.weight, std=0.01)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict]:
        # 生成两个增强视图
        view1_spatial, view1_od, view1_feat = self._create_view1(
            batch["g_spatial"], batch["g_od"], batch["feat"])
        view2_spatial, view2_od, view2_feat = self._create_view2(
            batch["g_spatial"], batch["g_od"], batch["feat"])

        # 对两个视图分别编码
        batch_v1 = {"g_spatial": view1_spatial,
                    "g_od": view1_od, "feat": view1_feat}
        batch_v2 = {"g_spatial": view2_spatial,
                    "g_od": view2_od, "feat": view2_feat}
        h_spatial_v1, h_od_v1, z_v1 = self._encode(batch_v1)
        fused_v1 = self._h_fused
        h_spatial_v2, h_od_v2, z_v2 = self._encode(batch_v2)
        fused_v2 = self._h_fused

        if self.cl_mode == "mse":
            # w/o CL 消融：保留双视图训练流程，仅去掉 InfoNCE 的负样本机制。
            loss_cl = F.mse_loss(z_v1, z_v2)
            info = {"loss_cl": float(loss_cl.detach())}
        elif self.contrastive_target == "spatial":
            loss_cl = self._basic_ntxent(z_v1, z_v2, self.tau)
            info = {"loss_cl": float(loss_cl.detach())}
        else:
            # Spatial-aware NT-Xent：使用"原始空间图/OD图"构建mask（不基于dropedge后的图）
            # - 空间邻居不作为负样本（可由 mask_spatial_neighbors 关闭）
            # - OD 强邻居不作为负样本（由 od_mask_topk 控制，0=不屏蔽）
            if self.mask_spatial_neighbors:
                self._ensure_spatial_allow_mask(
                    batch["g_spatial"], device=z_v1.device)
            else:
                self._spatial_allow_mask = None
            self._ensure_od_allow_mask(batch["g_od"], device=z_v1.device)
            loss_cl, info = self._contrastive_loss(z_v1, z_v2)
        if self.flow_decode and fused_v1 is not None and fused_v2 is not None:
            loss_rank = 0.5 * (
                self._flow_decode_loss(fused_v1, view1_od, batch["g_spatial"])
                + self._flow_decode_loss(fused_v2, view2_od, batch["g_spatial"])
            )
        else:
            loss_rank = 0.5 * (
                self._flow_rank_loss(h_od_v1, view1_od)
                + self._flow_rank_loss(h_od_v2, view2_od)
            )
        loss_decor = 0.5 * (
            self._decor_loss(h_od_v1)
            + self._decor_loss(h_od_v2)
        )
        if self.z_rank_weight != 0:
            loss_z_rank = 0.5 * (
                self._flow_rank_loss(z_v1, view1_od)
                + self._flow_rank_loss(z_v2, view2_od)
            )
        else:
            loss_z_rank = z_v1.new_zeros(())
        loss_recon = 0.0
        if self.feat_recon_weight > 0:
            if self.use_gated_input_skip and fused_v1 is not None and fused_v2 is not None:
                loss_recon = 0.5 * (
                    self._feat_recon_loss(fused_v1, batch["feat"], balanced=True)
                    + self._feat_recon_loss(fused_v2, batch["feat"], balanced=True)
                )
            else:
                loss_recon = 0.5 * (
                    self._feat_recon_loss(h_spatial_v1, batch["feat"])
                    + self._feat_recon_loss(h_spatial_v2, batch["feat"])
                )
        loss = (
            loss_cl
            + self.flow_rank_weight * loss_rank
            + self.od_decor_weight * loss_decor
            + self.z_rank_weight * loss_z_rank
            + self.feat_recon_weight * loss_recon
        )
        info["loss"] = float(loss.detach())
        info["loss_cl"] = float(loss_cl.detach())
        info["loss_rank"] = float(loss_rank.detach())
        info["loss_decor"] = float(loss_decor.detach())
        info["loss_z_rank"] = float(loss_z_rank.detach())
        info["loss_recon"] = float(
            loss_recon.detach() if torch.is_tensor(loss_recon) else loss_recon
        )

        # 使用v1的编码作为主要输出（用于推理）
        info.update({
            "h_spatial": h_spatial_v1,
            "h_od": h_od_v1,
            "z": z_v1
        })
        return loss, info

    @staticmethod
    def _basic_ntxent(z1: torch.Tensor, z2: torch.Tensor, tau: float) -> torch.Tensor:
        logits = torch.matmul(z1, z2.t()) / tau
        labels = torch.arange(z1.size(0), device=z1.device)
        return 0.5 * (
            F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels)
        )

    def encode(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        返回空间层输出、OD 层输出以及最终投影后的表征 z（已 L2 归一化）。
        用于推理/可视化，外部需保证 no_grad。
        推理时不使用数据增强。
        """
        h_spatial, h_od, z = self._encode(batch)
        return h_spatial, h_od, z

    def _extract_features(self, feats: torch.Tensor) -> torch.Tensor:
        """
        从完整的特征向量中提取需要的部分（支持消融实验）。
        完整特征格式：[poi, res, vis, street]
        """
        parts = []
        start_idx = 0

        # POI特征
        if self.use_poi:
            parts.append(feats[:, start_idx:start_idx + self.original_poi_dim])
        start_idx += self.original_poi_dim

        # Res特征（总是使用）
        parts.append(feats[:, start_idx:start_idx + self.res_dim])
        start_idx += self.res_dim

        # Vis特征
        if self.use_vis:
            parts.append(feats[:, start_idx:start_idx + self.original_vis_dim])
        # 无论是否使用vis，都需要跳过这部分索引（如果原始数据中有vis特征）
        start_idx += self.original_vis_dim

        # Street特征（街景）
        if self.use_street and self.original_street_dim > 0:
            street_feat = feats[:, start_idx:start_idx + self.original_street_dim]
            if self.street_input_proj is not None:
                street_feat = self.street_input_proj(street_feat)
            parts.append(street_feat)
        # 无论是否使用street，都需要跳过这部分索引（如果原始数据中有street特征）
        if self.original_street_dim > 0:
            start_idx += self.original_street_dim

        return torch.cat(parts, dim=-1) if len(parts) > 0 else feats

    def _encode(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g_spatial = batch["g_spatial"]
        g_od = batch["g_od"]
        feats = batch["feat"]
        device = feats.device

        # 消融实验：从完整特征中提取需要的部分
        feats = self._extract_features(feats)

        # Spatial encoder
        h_spatial = self.spatial(g_spatial, feats)
        if not self.spatial_is_gat:
            h_spatial = self.ffn_spatial(h_spatial)
        if self.feature_skip is not None:
            h_spatial = h_spatial + self.feature_skip(feats)

        # 交互分支不接收对比损失的梯度，只由边排序损失更新。
        if self.od_fusion_mode == "attention":
            h_flow = self.attn(g_od, feats, g_od.edata["flow"])
        else:
            h_flow = self._simple_fusion(
                g_od, feats, flow_weighted=(self.od_fusion_mode == "flow_weighted"))
        if self.contrastive_target == "spatial":
            z = F.normalize(self.proj(h_spatial), dim=-1)
            return h_spatial, h_flow, z
        h_from_flow = h_flow.detach() if self.fuse_detach else h_flow
        h = self.fuse_norm(h_spatial + h_from_flow)
        h = self.ffn_od(h)
        if self.local_skip_mlp is not None:
            h_local = self.local_skip_mlp(feats)
            gate = torch.sigmoid(self.local_skip_gate(torch.cat([h, h_local], dim=-1)))
            h = h + gate * h_local
        if self.flow_decode:
            h, inflow_log = self._add_inflow(h, g_od)
            self._inflow_log = inflow_log
        self._h_fused = h
        z = F.normalize(self.proj(h), dim=-1)
        return h_spatial, h_flow, z

    def _simple_fusion(self, g_od, feats: torch.Tensor, flow_weighted: bool) -> torch.Tensor:
        """简单融合消融：起点居民画像按流量（或均匀）加权聚合到目的地，拼接局部特征后过 MLP。"""
        src, dst = g_od.edges()  # 数据集约定：src=目的地, dst=起点
        res = feats[:, self.poi_dim:self.poi_dim + self.res_dim]
        if flow_weighted:
            w = g_od.edata["flow"].view(-1).float().to(feats.device)
        else:
            w = torch.ones(src.numel(), device=feats.device)
        src = src.to(feats.device)
        dst = dst.to(feats.device)
        agg = feats.new_zeros(feats.shape[0], self.res_dim)
        agg.index_add_(0, src, res[dst] * w.unsqueeze(1))
        wsum = feats.new_zeros(feats.shape[0], 1)
        wsum.index_add_(0, src, w.unsqueeze(1))
        agg = agg / (wsum + 1e-6)
        h = self.fusion_mlp(torch.cat([feats, agg], dim=-1))
        return self.fusion_norm(h)

    def _feat_recon_loss(
        self,
        h_rep: torch.Tensor,
        raw_feat: torch.Tensor,
        balanced: bool = False,
    ) -> torch.Tensor:
        """从表征重建原始输入特征（逐维标准化），保持骨干的绝对语义信息。"""
        mean = raw_feat.mean(dim=0, keepdim=True)
        std = raw_feat.std(dim=0, keepdim=True) + 1e-6
        target = (raw_feat - mean) / std
        pred = self.feat_decoder(h_rep)
        if balanced and self.original_street_dim > 0:
            if not self.use_vis and self.original_vis_dim > 0:
                vis_s = self.original_poi_dim + self.res_dim
                vis_e = vis_s + self.original_vis_dim
                keep = list(range(vis_s)) + list(range(vis_e, pred.shape[1]))
                pred = pred[:, keep]
                target = target[:, keep]
                tab_dim = pred.shape[1] - self.original_street_dim
            else:
                tab_dim = self.original_poi_dim + self.res_dim + self.original_vis_dim
            loss_tab = F.mse_loss(pred[:, :tab_dim], target[:, :tab_dim])
            loss_st = F.mse_loss(pred[:, tab_dim:], target[:, tab_dim:])
            return 0.7 * loss_tab + 0.3 * loss_st
        return F.mse_loss(pred, target)

    def _create_view1(self, g_spatial, g_od, feats: torch.Tensor) -> Tuple:
        """
        视图1：特征dropout + 高斯噪声
        """
        # 特征dropout：随机mask一些特征维度
        if self.training and self.feat_drop_ratio > 0:
            feat_mask = torch.rand(
                feats.shape, device=feats.device) > self.feat_drop_ratio
            view1_feat = feats * feat_mask.float()
        else:
            view1_feat = feats

        # 添加高斯噪声
        if self.training and self.noise_std > 0:
            noise = torch.randn_like(view1_feat) * self.noise_std
            view1_feat = view1_feat + noise

        # 图结构不变，只更新特征
        view1_spatial = g_spatial.clone()
        view1_spatial.ndata["feat"] = view1_feat.clone()
        view1_od = g_od.clone()
        view1_od.ndata["feat"] = view1_feat.clone()
        return view1_spatial, view1_od, view1_feat

    def _create_view2(self, g_spatial, g_od, feats: torch.Tensor) -> Tuple:
        """
        视图2：dropedge (5%-10%) + 高斯噪声
        """
        # 添加高斯噪声到特征
        view2_feat = feats
        if self.training and self.noise_std > 0:
            noise = torch.randn_like(view2_feat) * self.noise_std
            view2_feat = view2_feat + noise

        # DropEdge 只打在空间图上。两条视图共用同一张 OD 图，
        # 否则对比学习会把客流消息当成视图噪声消掉。
        view2_spatial = self._drop_edges(g_spatial, self.edge_drop_ratio)
        view2_spatial.ndata["feat"] = view2_feat.clone()
        view2_od = g_od.clone()
        view2_od.ndata["feat"] = view2_feat.clone()
        return view2_spatial, view2_od, view2_feat

    def _drop_edges(self, g, drop_ratio: float):
        """
        随机删除图中一定比例的边
        """
        if not self.training or drop_ratio <= 0:
            return g.clone()
        num_edges = g.num_edges()
        if num_edges == 0:
            return g.clone()
        num_drop = int(num_edges * drop_ratio)
        if num_drop == 0:
            return g.clone()

        # 获取设备信息（从节点特征获取）
        device = g.ndata["feat"].device

        # 随机选择要保留的边
        eids = torch.randperm(num_edges, device=device)
        keep_eids = eids[num_drop:].sort()[0]

        # 创建新图，只保留选中的边
        src, dst = g.edges()
        src_keep = src[keep_eids]
        dst_keep = dst[keep_eids]
        new_g = dgl.graph((src_keep, dst_keep), num_nodes=g.num_nodes())
        new_g.ndata["feat"] = g.ndata["feat"].clone()

        # 保留边特征（如果有）
        if len(g.edata) > 0:
            for key in g.edata:
                new_g.edata[key] = g.edata[key][keep_eids].clone()

        return new_g

    def _ensure_spatial_allow_mask(self, g_spatial, device: torch.device) -> None:
        """
        构建/更新空间非邻居mask（allow_mask），用于在NT-Xent里屏蔽空间邻居负样本。
        allow_mask[i, j] == True 表示：j 可以作为 i 的负样本（即 i 与 j 在空间图中不相邻）。
        注意：为了不影响正样本（labels=arange(N)），对角线会强制为 True。
        """
        num_nodes = g_spatial.num_nodes()
        num_edges = g_spatial.num_edges()

        # 若缓存有效且device一致，直接复用
        if (
            self._spatial_allow_mask is not None
            and self._spatial_allow_mask.device == device
            and self._spatial_allow_mask_num_nodes == num_nodes
            and self._spatial_allow_mask_num_edges == num_edges
        ):
            return

        # 构建邻接（含自环），再取非邻居
        adj = torch.zeros((num_nodes, num_nodes),
                          device=device, dtype=torch.bool)
        src, dst = g_spatial.edges()
        src = src.to(device)
        dst = dst.to(device)
        adj[src, dst] = True
        adj[dst, src] = True  # 无向图
        adj.fill_diagonal_(True)  # 自身不作为负样本

        allow_mask = ~adj  # True表示非邻居
        allow_mask.fill_diagonal_(True)  # 但对角线必须保留为True，保证正样本可用

        self._spatial_allow_mask = allow_mask
        self._spatial_allow_mask_num_nodes = num_nodes
        self._spatial_allow_mask_num_edges = num_edges

    def _ensure_od_allow_mask(self, g_od, device: torch.device) -> None:
        """
        构建/更新 OD 非邻居mask（allow_mask），用于在NT-Xent里屏蔽 OD 强邻居负样本。
        定义 OD 邻居：
        - 如果 od_mask_topk == -1：屏蔽所有有流量的节点对（flow > 0）
        - 如果 od_mask_topk > 0：对每个目的地，屏蔽流量最大的 k 个入流起点。
        - 如果 od_mask_topk <= 0（且 != -1）：不屏蔽OD邻居
        allow_mask_od[i, j] == True 表示：j 可以作为 i 的负样本（即 j 不是 i 的 OD 邻居）。
        对角线强制为 True（保证正样本可用）。
        """
        num_nodes = g_od.num_nodes()
        num_edges = g_od.num_edges()

        # k<=0 且 != -1：不屏蔽OD邻居
        if self.od_mask_topk <= 0 and self.od_mask_topk != -1:
            allow_mask = torch.ones(
                (num_nodes, num_nodes), device=device, dtype=torch.bool)
            allow_mask.fill_diagonal_(True)
            self._od_allow_mask = allow_mask
            self._od_allow_mask_num_nodes = num_nodes
            self._od_allow_mask_num_edges = num_edges
            return

        # 缓存有效且device一致，直接复用
        if (
            self._od_allow_mask is not None
            and self._od_allow_mask.device == device
            and self._od_allow_mask_num_nodes == num_nodes
            and self._od_allow_mask_num_edges == num_edges
        ):
            return

        src, dst = g_od.edges()
        src = src.to(device)
        dst = dst.to(device)

        if "flow" in g_od.edata:
            flow = g_od.edata["flow"].to(device).view(-1).float()
        else:
            flow = torch.ones((src.numel(),), device=device,
                              dtype=torch.float32)

        neighbor_mask = torch.zeros(
            (num_nodes, num_nodes), device=device, dtype=torch.bool)

        # od_mask_topk == -1：屏蔽所有有流量的节点对
        if self.od_mask_topk == -1:
            neighbor_mask[src, dst] = True
            neighbor_mask[dst, src] = True
        else:
            # 存边 src=目的地、dst=起点。只屏蔽目的地的 top-k 入流起点。
            u = src
            v = dst
            w = flow
            # 逐节点分段取 top-k（城市网格规模通常可接受；需要更大规模可再做向量化/稀疏化）
            order = torch.argsort(u)
            u_sorted = u[order]
            v_sorted = v[order]
            w_sorted = w[order]

            start = 0
            for node in range(num_nodes):
                if start >= u_sorted.numel():
                    break
                if u_sorted[start].item() > node:
                    continue
                end = start
                while end < u_sorted.numel() and u_sorted[end].item() == node:
                    end += 1
                if end > start:
                    cand_v = v_sorted[start:end]
                    cand_w = w_sorted[start:end]

                    # 去掉自身
                    keep = cand_v != node
                    cand_v = cand_v[keep]
                    cand_w = cand_w[keep]

                    if cand_v.numel() > 0:
                        k = min(self.od_mask_topk, cand_v.numel())
                        top_idx = torch.topk(cand_w, k=k, largest=True).indices
                        top_v = cand_v[top_idx]
                        neighbor_mask[node, top_v] = True
                start = end

        if self.od_mask_topk == -1:
            neighbor_mask = neighbor_mask | neighbor_mask.t()
        neighbor_mask.fill_diagonal_(True)  # 自身不作为负样本

        allow_mask = ~neighbor_mask
        allow_mask.fill_diagonal_(True)  # 但对角线必须保留为True，保证正样本可用

        self._od_allow_mask = allow_mask
        self._od_allow_mask_num_nodes = num_nodes
        self._od_allow_mask_num_edges = num_edges

    def _decor_loss(self, h: torch.Tensor, std_min: float = 1e-2) -> torch.Tensor:
        """h_od 去塌缩正则：相关矩阵非对角元→0（提高有效秩），每维方差托底（防维度死亡）。

        尺度无关：先按维度标准化再算相关矩阵，因此不与排序损失争夺嵌入的整体幅值。
        """
        std = h.std(dim=0)
        z = (h - h.mean(dim=0, keepdim=True)) / (std + 1e-6)
        corr = (z.t() @ z) / h.size(0)
        d = h.size(1)
        off = corr - torch.eye(d, device=h.device)
        corr_term = off.pow(2).sum() / (d * (d - 1))
        var_term = F.relu(std_min - std).mean()
        return corr_term + var_term

    def _add_inflow(self, h: torch.Tensor, g_od) -> Tuple[torch.Tensor, torch.Tensor]:
        """到达总量写进融合向量。存边 src 是到达点。"""
        src, _ = g_od.edges()
        if "flow_raw" in g_od.edata:
            raw = g_od.edata["flow_raw"].view(-1).float().to(h.device)
        else:
            raw = torch.expm1(g_od.edata["flow"].view(-1).float().to(h.device)).clamp(min=0)
        inflow = h.new_zeros(h.shape[0])
        inflow.index_add_(0, src.to(h.device), raw)
        log_in = torch.log1p(inflow)
        if not self.volume_in_hidden:
            return h, log_in
        centered = (log_in - log_in.mean()) / (log_in.std() + 1e-6)
        return h + self.volume_proj(centered.unsqueeze(-1)), log_in

    def _neighbor_mask(self, g_spatial, n: int, device) -> torch.Tensor:
        cached = getattr(self, "_sp_mask", None)
        if cached is not None and cached.shape[0] == n and cached.device == device:
            return cached
        src, dst = g_spatial.edges()
        mask = torch.zeros(n, n, dtype=torch.bool, device=device)
        mask[src.to(device), dst.to(device)] = True
        self._sp_mask = mask
        return mask

    def _flow_decode_loss(self, h: torch.Tensor, g_od, g_spatial) -> torch.Tensor:
        """到达点规模、起点规模、交互和是否空间相邻，一起预测有向流量。"""
        src, dst = g_od.edges()
        if src.numel() < 2 or "flow" not in g_od.edata:
            return h.new_zeros(())
        flow = g_od.edata["flow"].view(-1).float()
        n_edges = src.numel()
        n_sample = min(8192, n_edges)
        choice = torch.randperm(n_edges, device=h.device)[:n_sample]
        dest_i = src[choice].to(h.device)
        origin_i = dst[choice].to(h.device)
        dest = h[dest_i]
        origin = h[origin_i]
        pred = (self.flow_dest(dest) + self.flow_origin(origin)).view(-1)
        pred = pred + (self.flow_proj_d(dest) * self.flow_proj_o(origin)).sum(-1)
        if self.flow_residual:
            self._neighbor_mask(g_spatial, h.shape[0], h.device)
            pred = pred + self._gravity_baseline(dest_i, origin_i, g_od, h.device)
            return F.mse_loss(pred, flow[choice].to(h.device))
        neigh = self._neighbor_mask(g_spatial, h.shape[0], h.device)[dest_i, origin_i]
        pred = pred + self.flow_spatial(neigh.float().unsqueeze(-1)).view(-1)
        return F.mse_loss(pred, flow[choice].to(h.device))

    def _gravity_baseline(self, dest_i, origin_i, g_od, device) -> torch.Tensor:
        """log 到达量、log 出发量、是否相邻、log 距离。不经过节点隐向量。"""
        log_in, log_out = self._node_strength(g_od)
        xy = self._node_xy(device, dest_i.shape[0] and g_od.num_nodes())
        if xy is None:
            log_dist = torch.zeros(dest_i.shape[0], device=device)
        else:
            log_dist = torch.log((xy[dest_i] - xy[origin_i]).norm(dim=-1).clamp(min=1e-4))
        is_adj = self._sp_mask[dest_i, origin_i].float()
        feats = torch.stack([log_in[dest_i], log_out[origin_i], is_adj, log_dist], dim=-1)
        feats = (feats - feats.mean(0)) / (feats.std(0) + 1e-6)
        return self.gravity(feats).view(-1)

    def _node_strength(self, g_od):
        n = g_od.num_nodes()
        cached = getattr(self, "_log_in", None)
        if cached is not None and cached.numel() == n and cached.device == g_od.device:
            return self._log_in, self._log_out
        src, dst = g_od.edges()
        raw = g_od.edata["flow_raw"].view(-1).float()
        inflow = raw.new_zeros(n)
        outflow = raw.new_zeros(n)
        inflow.index_add_(0, src, raw)
        outflow.index_add_(0, dst, raw)
        self._log_in = torch.log1p(inflow).detach()
        self._log_out = torch.log1p(outflow).detach()
        return self._log_in, self._log_out

    def _node_xy(self, device, n):
        cached = getattr(self, "_xy", None)
        if cached is False:
            return None
        if cached is not None and cached.device == device and cached.shape[0] == n:
            return cached
        xy = _load_grid_centers()
        if xy is None or xy.shape[0] != n:
            self._xy = False
            return None
        self._xy = xy.to(device)
        return self._xy

    def _flow_rank_loss(self, h_flow: torch.Tensor, g_od) -> torch.Tensor:
        """让有客流的起点—目的地比随机点对更近，且流量更大的边相似度更高。"""
        src, dst = g_od.edges()
        if src.numel() < 2 or "flow" not in g_od.edata:
            return h_flow.new_zeros(())
        flow = g_od.edata["flow"].view(-1).float()
        h = F.normalize(h_flow, dim=-1)
        n_edges = src.numel()
        n_sample = min(4096, n_edges)
        choice = torch.randperm(n_edges, device=h.device)[:n_sample]
        src_s = src[choice].to(h.device)
        dst_s = dst[choice].to(h.device)
        flow_s = flow[choice].to(h.device)
        sim_pos = (h[src_s] * h[dst_s]).sum(-1)

        half = n_sample // 2
        delta_f = flow_s[:half] - flow_s[half:half * 2]
        delta_s = sim_pos[:half] - sim_pos[half:half * 2]
        rank = F.softplus(-torch.tanh(delta_f) * delta_s).mean()

        n = h.size(0)
        if self.flow_neg_mode == "destination":
            # 图里 src 是目的地、dst 是起点。负样本保持目的地，换成没有训练边的起点。
            if (
                getattr(self, "_dest_neg_ok", None) is None
                or self._dest_neg_ok.device != h.device
                or self._dest_neg_ok_edges != n_edges
            ):
                ok = torch.ones(n, n, dtype=torch.bool, device=h.device)
                ok[src.to(h.device), dst.to(h.device)] = False
                ok.fill_diagonal_(False)
                self._dest_neg_ok = ok
                self._dest_neg_ok_edges = n_edges
            neg_origin = torch.randint(0, n, (n_sample,), device=h.device)
            good = self._dest_neg_ok[src_s, neg_origin]
            for _ in range(8):
                if bool(good.all()):
                    break
                redraw = torch.randint(0, n, (n_sample,), device=h.device)
                neg_origin = torch.where(good, neg_origin, redraw)
                good = self._dest_neg_ok[src_s, neg_origin]
            sim_neg = (h[src_s] * h[neg_origin]).sum(-1)
        else:
            ri = torch.randint(0, n, (n_sample,), device=h.device)
            rj = torch.randint(0, n, (n_sample,), device=h.device)
            sim_neg = (h[ri] * h[rj]).sum(-1)
        separate = F.softplus(sim_neg - sim_pos).mean()
        return rank + separate

    def _contrastive_loss(self, z1: torch.Tensor, z2: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """
        基于视图增强的对比损失
        - z1, z2: 两个视图的节点表征 [N, D]，已L2归一化
        - 对应节点互为正样本，使用in-batch negatives
        """
        allow_mask = None
        if self._spatial_allow_mask is not None and self._od_allow_mask is not None:
            allow_mask = self._spatial_allow_mask & self._od_allow_mask
        elif self._spatial_allow_mask is not None:
            allow_mask = self._spatial_allow_mask
        elif self._od_allow_mask is not None:
            allow_mask = self._od_allow_mask

        loss = self._ntxent(z1, z2, self.tau, allow_mask=allow_mask)
        return loss, {"loss": loss.item()}

    def _ntxent(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor,
        tau: float,
        allow_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Standard vectorized NT-Xent loss (in-batch negatives)

        Args:
            z1, z2: [N, D], L2-normalized node representations
            tau: temperature
            allow_mask: [N, N] bool，True表示该位置参与softmax；False表示屏蔽（置为-inf）

        Returns:
            contrastive loss
        """
        logits = torch.matmul(z1, z2.t()) / tau  # [N, N]

        if allow_mask is not None:
            # 屏蔽"自身+空间邻居"作为负样本（但对角线必须是True，否则labels无法对齐）
            logits = logits.masked_fill(~allow_mask, float("-inf"))

        labels = torch.arange(z1.size(0), device=z1.device)
        return F.cross_entropy(logits, labels)
