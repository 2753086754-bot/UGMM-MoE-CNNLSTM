"""
Module 5: 物理约束层级SOC预测网络 (修复版)
========================================
★ 修复清单:
  1. 【修复2.4】CNN架构适配5×5输入: 去掉MaxPool, 用stride卷积+GAP
  2. 【修复2.1】CrossLayerAttention: Head2初步特征作query, Head1隐层作key/value
  3. 【修复2.2】ΔSOC输出改用Softplus替代ReLU (更平滑, 梯度不会截断)
  4. 【修复2.5】Head容量适当增加

架构:
  空间CNN [31,5,5] ──→ 空间特征 [128]
                              ↓
                          Concat ──→ Head1 → SOC₂₀
                              ↑           ↓ (跨层注意力: Head2 query, Head1 kv)
  气候LSTM [12,2]  ──→ 时序特征 [128]   Head2 → ΔSOC
                                         ↓
                              SOC₁₀₀ = SOC₂₀ + Softplus(ΔSOC)
========================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. 子模块
# ============================================================

class SpatialCNN(nn.Module):
    """
    空间特征提取 CNN (修复版)

    ★ 修复2.4: 适配 5×5 输入
      - 去掉所有 MaxPool2d (5×5经不起池化)
      - 3层卷积 + AdaptiveAvgPool2d(1,1)
      - 保持空间分辨率直到最后的GAP

    输入: [B, 31, 5, 5]
    输出: [B, spatial_feature_dim]
    """

    def __init__(self, in_channels: int = 31, out_dim: int = 128):
        super().__init__()
        self.cnn = nn.Sequential(
            # Block 1: 31 → 64, 5×5 → 5×5 (padding=1保持)
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            # Block 2: 64 → 128, 5×5 → 5×5
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            # Block 3: 128 → 256, 5×5 → 5×5
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            # ★ 不用MaxPool, 直接GAP → [B, 256, 1, 1]
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Linear(256, out_dim)

    def forward(self, x):
        """x: [B, 31, 5, 5] → [B, out_dim]"""
        feat = self.cnn(x)                  # [B, 256, 1, 1]
        feat = feat.view(feat.size(0), -1)  # [B, 256]
        feat = self.proj(feat)              # [B, out_dim]
        return feat


class ClimateLSTM(nn.Module):
    """
    气候时序特征提取 LSTM
    输入: [B, 12, 2]
    输出: [B, lstm_out_dim]
    """

    def __init__(self, input_dim: int = 2,
                 hidden_dim: int = 64,
                 num_layers: int = 2,
                 bidirectional: bool = True,
                 dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
        )
        self.out_dim = hidden_dim * (2 if bidirectional else 1)

        self.attn = nn.Sequential(
            nn.Linear(self.out_dim, self.out_dim // 2),
            nn.Tanh(),
            nn.Linear(self.out_dim // 2, 1),
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        attn_weights = self.attn(lstm_out)
        attn_weights = F.softmax(attn_weights, dim=1)
        summary = (lstm_out * attn_weights).sum(dim=1)
        return summary


class CrossLayerAttention(nn.Module):
    """
    跨层注意力 (修复版)

    ★ 修复2.1: 真正的跨层信息传递
      - query: Head2 的初步特征 (deep_feat)
      - key/value: Head1 的隐层特征 (surface_feat)
      - 让 Head2 通过注意力机制从 Head1 学到的表层信息中提取先验

    原版bug: query 和 kv 都是 h1_hidden, 退化为自注意力(恒等映射+残差)
    """

    def __init__(self, feature_dim: int, num_heads: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(feature_dim)

    def forward(self, deep_feat, surface_feat):
        """
        ★ 修复: deep_feat 和 surface_feat 必须来自不同来源
        deep_feat: [B, D] Head2自身特征 (query)
        surface_feat: [B, D] Head1隐层特征 (key/value)
        返回: [B, D]
        """
        q = deep_feat.unsqueeze(1)      # [B, 1, D]
        kv = surface_feat.unsqueeze(1)   # [B, 1, D]

        attn_out, _ = self.attn(q, kv, kv)
        attn_out = attn_out.squeeze(1)

        return self.norm(deep_feat + attn_out)


class PhysicsConstraintLayer(nn.Module):
    """
    物理约束层 (修复版)

    ★ 修复2.2: 使用 Softplus 替代 ReLU
      - ReLU: 梯度在负半轴为0, ΔSOC<0时完全无梯度 → 学习效率低
      - Softplus: log(1 + exp(x)), 全域有梯度, 更平滑
      - 同样保证 SOC₁₀₀ ≥ SOC₂₀ (Softplus输出恒 > 0)

    SOC₁₀₀ = SOC₂₀ + Softplus(ΔSOC)
    """

    def __init__(self, beta: float = 1.0):
        super().__init__()
        self.softplus = nn.Softplus(beta=beta)

    def forward(self, soc_surface, delta_soc):
        return soc_surface + self.softplus(delta_soc)


# ============================================================
# 2. 主模型
# ============================================================

class PhysicsInformedHierarchicalSOC(nn.Module):
    """
    物理约束层级SOC预测网络 (修复版)

    ★ 关键修复:
    1. CNN 无 MaxPool, 适配 5×5
    2. CrossAttention: Head2初步特征 query + Head1特征 kv
    3. Softplus 替代 ReLU
    4. Head2 有自己的初步映射层 (提供独立的query)

    前向流程:
        spatial_data [B,31,5,5] → SpatialCNN → [B,128]
                                                    ↓
                                                 Concat → [B,256]
                                                    ↑
        climate_data [B,12,2]   → ClimateLSTM → [B,128]

        fused [B,256] → Head1_FC → h1_hidden [B,128] → Head1_Out → SOC₂₀

        fused [B,256] → Head2_pre [B,128] (query)
                              ↓
                      CrossAttn(h2_pre, h1_hidden) → h2_enriched [B,128]
                              ↓
                      Head2_FC → Head2_Out → ΔSOC
                              ↓
                      SOC₁₀₀ = SOC₂₀ + Softplus(ΔSOC)
    """

    def __init__(self,
                 spatial_channels: int = 31,
                 climate_input_dim: int = 2,
                 climate_seq_len: int = 12,
                 spatial_feature_dim: int = 128,
                 lstm_hidden_dim: int = 64,
                 num_lstm_layers: int = 2,
                 bidirectional: bool = True,
                 head_hidden_dim: int = 256,
                 num_attention_heads: int = 4,
                 dropout: float = 0.3):
        super().__init__()

        # ===== 空间特征提取 (修复: 无MaxPool) =====
        self.spatial_cnn = SpatialCNN(
            in_channels=spatial_channels,
            out_dim=spatial_feature_dim,
        )

        # ===== 气候时序特征提取 =====
        self.climate_lstm = ClimateLSTM(
            input_dim=climate_input_dim,
            hidden_dim=lstm_hidden_dim,
            num_layers=num_lstm_layers,
            bidirectional=bidirectional,
            dropout=dropout,
        )
        lstm_out_dim = lstm_hidden_dim * (2 if bidirectional else 1)

        # ===== 融合维度 =====
        fused_dim = spatial_feature_dim + lstm_out_dim  # 128 + 128 = 256

        # ===== Head1: 表层SOC₂₀ =====
        head_mid = head_hidden_dim // 2  # 128
        self.head1_fc = nn.Sequential(
            nn.Linear(fused_dim, head_hidden_dim),
            nn.LayerNorm(head_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_dim, head_mid),
            nn.ReLU(inplace=True),
        )
        self.head1_out = nn.Linear(head_mid, 1)

        # ===== ★ 修复2.1: Head2 预映射层 (提供独立的 query 给 CrossAttn) =====
        self.head2_pre = nn.Sequential(
            nn.Linear(fused_dim, head_mid),
            nn.ReLU(inplace=True),
        )

        # ===== 跨层注意力 (修复: 真正的跨层) =====
        self.cross_attn = CrossLayerAttention(
            feature_dim=head_mid,
            num_heads=num_attention_heads,
        )

        # ===== Head2: 深层增量ΔSOC =====
        # ★ 修复: 输入 = CrossAttn 输出 [B, head_mid], 不再拼接 fused
        self.head2_fc = nn.Sequential(
            nn.Linear(head_mid, head_hidden_dim),
            nn.LayerNorm(head_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(head_hidden_dim, head_mid),
            nn.ReLU(inplace=True),
        )
        self.head2_out = nn.Linear(head_mid, 1)

        # ===== 物理约束 (修复: Softplus) =====
        self.physics_layer = PhysicsConstraintLayer()

        # 记录维度信息
        self._fused_dim = fused_dim
        self._head_mid = head_mid

    def init_delta_bias(self, delta_mean: float):
        """
        初始化ΔSOC输出层偏置

        ★ 注意: 因为使用 Softplus, Softplus(x) ≈ x (当x较大时)
        所以设 bias = log(exp(delta_mean) - 1) 使得 Softplus(bias) ≈ delta_mean
        简化: 当 delta_mean > 5 时, 直接用 delta_mean 作为偏置即可
        """
        with torch.no_grad():
            if delta_mean > 5:
                bias_val = delta_mean
            else:
                bias_val = max(float(torch.log(torch.exp(torch.tensor(delta_mean)) - 1 + 1e-6)), 0.1)
            self.head2_out.bias.fill_(bias_val)
        print(f"  ΔSOC偏置初始化: {bias_val:.2f} "
              f"(目标Softplus输出 ≈ {delta_mean:.1f})")

    def extract_features(self, spatial_data, climate_data):
        sp_feat = self.spatial_cnn(spatial_data)
        cl_feat = self.climate_lstm(climate_data)
        fused = torch.cat([sp_feat, cl_feat], dim=1)
        return fused

    def forward(self, spatial_data, climate_data):
        """
        前向传播 (修复版)

        参数:
            spatial_data: [B, 31, 5, 5]
            climate_data: [B, 12, 2]
        返回: (soc_surface [B,1], soc_deep [B,1])
        """
        # 融合特征
        fused = self.extract_features(spatial_data, climate_data)

        # Head1: 表层SOC₂₀
        h1_hidden = self.head1_fc(fused)           # [B, head_mid=128]
        soc_surface = self.head1_out(h1_hidden)    # [B, 1]

        # ★ 修复2.1: Head2 先产生自己的初步特征 (作为 query)
        h2_pre = self.head2_pre(fused)             # [B, head_mid=128]

        # ★ 修复2.1: 跨层注意力 — h2_pre 作 query, h1_hidden 作 key/value
        h2_enriched = self.cross_attn(h2_pre, h1_hidden)  # [B, head_mid=128]

        # Head2: 增量ΔSOC
        h2_hidden = self.head2_fc(h2_enriched)     # [B, head_mid=128]
        delta_soc = self.head2_out(h2_hidden)       # [B, 1]

        # ★ 修复2.2: Softplus 替代 ReLU
        soc_deep = self.physics_layer(soc_surface, delta_soc)

        return soc_surface, soc_deep

    def predict_surface_only(self, spatial_data, climate_data):
        soc_surface, _ = self.forward(spatial_data, climate_data)
        return soc_surface


# ============================================================
# 3. 工厂函数
# ============================================================

def build_model(model_cfg) -> PhysicsInformedHierarchicalSOC:
    model = PhysicsInformedHierarchicalSOC(
        spatial_channels=model_cfg.spatial_channels,
        climate_input_dim=model_cfg.climate_input_dim,
        climate_seq_len=model_cfg.climate_seq_len,
        spatial_feature_dim=model_cfg.spatial_feature_dim,
        lstm_hidden_dim=model_cfg.lstm_hidden_dim,
        num_lstm_layers=model_cfg.num_lstm_layers,
        bidirectional=model_cfg.bidirectional,
        head_hidden_dim=model_cfg.head_hidden_dim,
        num_attention_heads=model_cfg.num_attention_heads,
        dropout=model_cfg.dropout,
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n模型创建完成 (修复版):")
    print(f"  总参数量: {total_params:,}")
    print(f"  可训练参数: {trainable_params:,}")
    print(f"  空间输入: [{model_cfg.spatial_channels}, "
          f"{model_cfg.patch_size}, {model_cfg.patch_size}]")
    print(f"  气候输入: [{model_cfg.climate_seq_len}, "
          f"{model_cfg.climate_input_dim}]")
    print(f"  融合维度: {model._fused_dim}")
    print(f"  Head瓶颈维度: {model._head_mid}")

    return model


# ============================================================
# 4. 测试
# ============================================================

if __name__ == "__main__":
    from module1_config import get_config

    cfg = get_config()
    model = build_model(cfg["model"])

    # ★ 修复: 测试用实际的 5×5 输入
    B = 4
    ps = cfg["model"].patch_size  # = 5
    nc = cfg["model"].spatial_channels  # = 31
    spatial = torch.randn(B, nc, ps, ps)
    climate = torch.randn(B, 12, 2)

    soc_s, soc_d = model(spatial, climate)
    print(f"\n测试前向传播:")
    print(f"  输入: spatial={spatial.shape}, climate={climate.shape}")
    print(f"  SOC₂₀: {soc_s.shape}, 值={soc_s.detach().numpy().flatten()}")
    print(f"  SOC₁₀₀: {soc_d.shape}, 值={soc_d.detach().numpy().flatten()}")
    print(f"  物理约束 SOC₁₀₀ ≥ SOC₂₀: {(soc_d >= soc_s).all().item()}")

    # 测试 CrossAttention 是否真正跨层
    fused = model.extract_features(spatial, climate)
    h1 = model.head1_fc(fused)
    h2_pre = model.head2_pre(fused)
    print(f"\n  CrossAttention 输入验证:")
    print(f"    h1_hidden (kv): 均值={h1.mean():.4f}")
    print(f"    h2_pre (query): 均值={h2_pre.mean():.4f}")
    print(f"    query ≠ kv: {not torch.allclose(h1, h2_pre)} ← 应为True")
