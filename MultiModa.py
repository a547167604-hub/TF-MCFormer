import torch
import torch.nn as nn
from Image_module import ImageBranch, time_series_to_image_with_fft_and_wavelet
from Timing_module import TimeSeriesBranch


class MultiModalModel(nn.Module):
    def __init__(self, input_dim, seq_len,
                 d_model,  output_h):
        super().__init__()

        self.image_size = 64
        self.context_len = seq_len
        self.periodicity = seq_len

        self.ts_branch = TimeSeriesBranch(seq_len=seq_len, feature_dim=input_dim, time_dim=4, d_model=d_model)

        self.img_branch = ImageBranch(
            image_size=64,
            patch_size=8,
            embed_dim=d_model,
            in_channels = 3,
            output_len = output_h,
            input_dim = input_dim,
        )

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=4,
            dropout=0.1,
            batch_first=True
        )

        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2),
            nn.Softmax(dim=-1)
        )

        self.fusion_layer = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(0.1)
        )

        self.pred_head = nn.Sequential(
            nn.Linear(d_model, output_h),
            nn.ReLU()
        )

    def forward(self, x_ts,  x_time):

        ts_feat = self.ts_branch(x_ts, x_time)

        x_img = time_series_to_image_with_fft_and_wavelet(
            x_ts,
            image_size=self.image_size,
            context_len=self.context_len,
            periodicity=self.periodicity
        )
        img_feat = self.img_branch(x_img)

        multimodal_feat, _ = self.cross_attention(
            query=ts_feat,
            key=img_feat,
            value=img_feat
        )

        combined_features = torch.cat([ts_feat, multimodal_feat], dim=-1)
        gate_weights = self.gate(combined_features)

        fused_features = (
                gate_weights[:, :, 0:1] * ts_feat +
                gate_weights[:, :, 1:2] * multimodal_feat
        )

        predictions = self.fusion_layer(
            torch.cat([ts_feat, fused_features], dim=-1)
        ) + ts_feat

        predictions = self.pred_head(predictions).permute(0, 2, 1)


        return predictions