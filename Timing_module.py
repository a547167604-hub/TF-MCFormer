import torch
import torch.nn as nn
import torch.nn.functional as F


class TSPosTimeEmbedding(nn.Module):
    def __init__(self, seq_len, time_dim, d_model):
        super().__init__()
        self.time_proj = nn.Linear(time_dim, d_model)
        # learned positional embeddings (1, L, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)

    def forward(self, x_time):
        # x_time: [B, L, time_dim]
        t = self.time_proj(x_time)  # [B, L, d_model]
        return t + self.pos_emb  # broadcast pos


class TimeSeriesBranch(nn.Module):
    def __init__(self, seq_len, feature_dim, time_dim,d_model, nhead=4, num_layers=2):
        super().__init__()
        self.feature_dim = feature_dim
        self.input_len = seq_len

        self.time_pos_emb = TSPosTimeEmbedding(seq_len=seq_len, time_dim=time_dim, d_model=d_model)

        # F-Transform 分支（特征交互）
        self.f_projection = nn.Linear(seq_len, d_model)  # [L -> d_model]
        f_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.f_transformer = nn.TransformerEncoder(f_layer, num_layers=num_layers)


        # T-Transform 分支（时间交互）
        self.t_projection = nn.Linear(feature_dim, d_model)  # [F -> d_model]
        t_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True)
        self.t_transformer = nn.TransformerEncoder(t_layer, num_layers=num_layers)

        #融合
        self.cross_attention = nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead, batch_first=True)

        # 输出投影
        self.output_proj = nn.Linear(d_model * 2, d_model)

    def forward(self, x, x_time):
        # x: [B, L, F]
        B, L, F = x.shape

        tpos = self.time_pos_emb(x_time)

        # ---- F-Transform 分支 ----
        f_x = x.permute(0, 2, 1)                # [B, F, L]
        f_x = self.f_projection(f_x)            # [B, F, d_model]
        f_x = self.f_transformer(f_x)           # [B, F, d_model]


        # ---- T-Transform 分支 ----
        t_x = self.t_projection(x)              # [B, L, d_model]
        t_x = t_x + tpos
        t_x = self.t_transformer(t_x)           # [B, L, d_model]


        # ---- 融合 ----
        cross_attn, _ = self.cross_attention(
            query=f_x,  # [B, L, d_model]
            key=t_x,  # [B, F, d_model]
            value=t_x,  # [B, F, d_model]
        )  # [B, L, d_model]

        # 残差连接 + 融合
        fused = torch.cat([f_x, cross_attn], dim=-1)  # [B, F, 2*d_model]
        output = self.output_proj(fused)  # [B, F, d_model]

        return output