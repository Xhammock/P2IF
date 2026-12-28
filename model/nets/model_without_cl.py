from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.nets.model_aug import UrbanModelAug


class UrbanModelAugWithoutCL(UrbanModelAug):
    """
    消融：去掉邻域负样本约束，保留对比学习本身。

    主模型把空间邻居和有 OD 流量的节点对排除在负样本之外。
    本变体不做这层屏蔽，等价于普通 in-batch NT-Xent。
    它不检验「去掉对比学习」。
    """

    def _contrastive_loss(self, z1: torch.Tensor, z2: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        loss = self._ntxent(z1, z2, self.tau, allow_mask=None)
        return loss, {"loss": loss.item()}
