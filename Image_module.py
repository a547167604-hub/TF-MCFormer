import torch
import torch.nn as nn
import einops
import torch.nn.functional as F
from pytorch_wavelets import DWTForward



def time_series_to_image_with_fft_and_wavelet(x_enc, image_size, context_len, periodicity):
    """
    Convert time series data into 3-channel image tensors using FFT and Wavelet transforms.
    """

    def _apply_fourier_transform(x_2d):
        x_fft = torch.fft.fft(x_2d, dim=-1)
        x_fft_abs = torch.abs(x_fft).to(x_2d.device)  # 转到输入设备
        return x_fft_abs

    def _apply_wavelet_transform(x_2d):
        device = x_2d.device
        dwt = DWTForward(J=1, wave='haar').to(device)  # 移动到输入设备
        cA, cD = dwt(x_2d)
        cD_reshaped = cD[0].squeeze(1)
        wavelet_result = torch.cat([cA, cD_reshaped], dim=1)
        wavelet_result = wavelet_result.mean(dim=1, keepdim=True)
        return wavelet_result

    B, seq_len, nvars = x_enc.shape

    pad_left = 0
    if context_len % periodicity != 0:
        pad_left = periodicity - context_len % periodicity

    x_enc = einops.rearrange(x_enc, 'b s n -> b n s')
    x_pad = F.pad(x_enc, (pad_left, 0), mode='replicate')
    x_2d = einops.rearrange(x_pad, 'b n (p f) -> (b n) 1 f p', f=periodicity)


    device = x_2d.device
    x_resized_2d = F.interpolate(x_2d, size=(image_size, image_size), mode='bilinear', align_corners=False).to(device)

    x_fft = _apply_fourier_transform(x_2d)
    x_wavelet = _apply_wavelet_transform(x_2d)

    x_resized_fft = F.interpolate(x_fft, size=(image_size, image_size), mode='bilinear', align_corners=False).to(device)
    x_resized_wavelet = F.interpolate(x_wavelet, size=(image_size, image_size), mode='bilinear', align_corners=False).to(device)

    images = torch.concat([x_resized_2d, x_resized_fft, x_resized_wavelet], dim=1)
    images = einops.rearrange(images, '(b n) c h w -> b n c h w', b=B, n=nvars)
    images = images.mean(dim=1)

    return images



class ImageBranch(nn.Module):
    def __init__(self, image_size=64, patch_size=8, in_channels=3, embed_dim=128, depth=2, num_heads=4, mlp_dim=256,
                 output_len=10,input_dim = 7, d_model = 64):
        """
        Args:
            image_size (int): 图像大小 H=W
            patch_size (int): patch 的大小
            in_channels (int): 输入通道数
            embed_dim (int): transformer embedding 维度
            depth (int): transformer 层数
            num_heads (int): attention head 数量
            mlp_dim (int): transformer MLP 内部维度
            output_len (int): 输出序列长度 L
        """
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.d_model = d_model
        self.output_len = output_len
        self.input_dim= input_dim

        # -------- CNN backbone --------
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, stride=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, stride=1),
            nn.ReLU(),
            nn.Conv2d(64, embed_dim, kernel_size=3, padding=1, stride=1),
            nn.ReLU()
        )

        # -------- Patch Embedding --------
        self.num_patches = (image_size // patch_size) ** 2
        self.patch_embedding = nn.Linear(embed_dim * patch_size * patch_size, embed_dim)

        # -------- Transformer --------
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=mlp_dim,
                                                   batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)

        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, x):

        # -------- CNN --------
        x = self.cnn(x)  # [B, embed_dim, H, W]

        # -------- Patch Embedding --------
        patches = einops.rearrange(x, 'b c (h ph) (w pw) -> b (h w) (c ph pw)', ph=self.patch_size, pw=self.patch_size)
        x = self.patch_embedding(patches)  # [B, num_patches, embed_dim]

        # -------- Transformer --------
        x = self.transformer(x)  # [B, num_patches, embed_dim]

        image_features = x.mean(dim=1)# [B, embed_dim]

        image_features = image_features.unsqueeze(1).expand(-1, self.input_dim, -1)# [B, F, d_model]
        image_features = self.layer_norm(image_features)    # [B, F, d_model]

        return image_features








