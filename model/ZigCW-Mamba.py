import torch
import torch.nn.functional as F
from torch import nn
from mamba_ssm import Mamba


# ==========================================
# 1. CSRM: Channel Saliency Recalibration Module
#    通道显著性重标定模块
# ==========================================
class CSRM(nn.Module):
    def __init__(self, channels, reduction=16):
        super(CSRM, self).__init__()
        reduced_channels = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, reduced_channels, bias=True),
            nn.ReLU(),
            nn.Linear(reduced_channels, channels, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


# ==========================================
# 2. CSPB: Center-weighted Spectral Perception Branch
#    中心加权光谱感知分支
# ==========================================
class CSPB(nn.Module):
    def __init__(
        self,
        channels,
        use_residual=True,
        group_num=4,
        window_size=12,
        stride=6,
        token_dim=16,
        use_scpm=True
    ):
        super(CSPB, self).__init__()

        assert window_size > 0
        assert stride > 0
        assert token_dim > 0
        assert channels % group_num == 0

        self.channels = channels
        self.window_size = window_size
        self.stride = stride
        self.token_dim = token_dim
        self.use_residual = use_residual
        self.use_scpm = use_scpm

        # SCPM: Shallow Context Perception Module
        self.scpm = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                groups=channels,
                bias=False
            ),
            nn.GroupNorm(group_num, channels),
            nn.SiLU()
        )

        self.spectral_token_embed = nn.Sequential(
            nn.Linear(window_size, token_dim, bias=True),
            nn.SiLU()
        )

        self.spectral_mamba = Mamba(
            d_model=token_dim,
            d_state=16,
            d_conv=4,
            expand=2,
        )

        self.spectral_token_recover = nn.Linear(token_dim, window_size, bias=True)

        self.spectral_output_proj = nn.Sequential(
            nn.GroupNorm(group_num, channels),
            nn.SiLU()
        )

        center = (window_size - 1) / 2.0
        weights = []
        for i in range(window_size):
            dist = abs(i - center)
            weights.append((center + 1.0) - dist)
        weights = torch.tensor(weights, dtype=torch.float32)
        self.register_buffer("center_weighted_folding_weights", weights)

    def _calc_pad_channels(self, C):
        if C < self.window_size:
            return self.window_size - C
        remainder = (C - self.window_size) % self.stride
        return 0 if remainder == 0 else self.stride - remainder

    def _spectral_unfolding(self, x):
        B, C, H, W = x.shape

        pad_c = self._calc_pad_channels(C)
        if pad_c > 0:
            x = F.pad(x, (0, 0, 0, 0, 0, pad_c))

        C_pad = x.shape[1]
        x = x.permute(0, 2, 3, 1).contiguous()
        x = x.view(B * H * W, C_pad)

        spectral_windows = x.unfold(
            dimension=1,
            size=self.window_size,
            step=self.stride
        ).contiguous()

        num_spectral_tokens = spectral_windows.shape[1]

        return spectral_windows, B, H, W, C_pad, num_spectral_tokens

    def _center_weighted_spectral_fold(
        self,
        spectral_windows,
        B,
        H,
        W,
        C_pad,
        num_spectral_tokens
    ):
        device = spectral_windows.device
        dtype = spectral_windows.dtype

        recon = torch.zeros((B * H * W, C_pad), device=device, dtype=dtype)
        count = torch.zeros((B * H * W, C_pad), device=device, dtype=dtype)

        weights = self.center_weighted_folding_weights.to(
            device=device,
            dtype=dtype
        ).view(1, -1)

        for i in range(num_spectral_tokens):
            start = i * self.stride
            end = start + self.window_size
            recon[:, start:end] += spectral_windows[:, i, :] * weights
            count[:, start:end] += weights

        recon = recon / (count + 1e-6)
        recon = recon.view(B, H, W, C_pad)
        recon = recon.permute(0, 3, 1, 2).contiguous()
        return recon

    def forward(self, x):
        identity = x
        B, C, H, W = x.shape

        if self.use_scpm:
            shallow_context = self.scpm(x)
            x_context_enhanced = x + shallow_context
        else:
            x_context_enhanced = x

        spectral_windows, B, H, W, C_pad, num_spectral_tokens = self._spectral_unfolding(
            x_context_enhanced
        )

        spectral_tokens = self.spectral_token_embed(spectral_windows)
        spectral_tokens = self.spectral_mamba(spectral_tokens)
        spectral_windows_out = self.spectral_token_recover(spectral_tokens)

        x_recon = self._center_weighted_spectral_fold(
            spectral_windows_out,
            B,
            H,
            W,
            C_pad,
            num_spectral_tokens
        )

        x_recon = x_recon[:, :C, :, :]

        x_proj = self.spectral_output_proj(x_recon)

        if self.use_residual:
            return identity + x_proj
        else:
            return x_proj


# ==========================================
# 3. ZSPB: Zigzag Spatial Perception Branch
#    Zigzag 空间感知分支
# ==========================================
class ZSPB(nn.Module):
    def __init__(self, channels, use_residual=True, group_num=4, use_proj=True):
        super(ZSPB, self).__init__()
        self.channels = channels
        self.use_residual = use_residual
        self.use_proj = use_proj

        assert channels % 2 == 0, "Channels must be divisible by 2 for two-group zigzag scanning."
        self.group_channels = channels // 2

        self.norm = nn.GroupNorm(group_num, channels)

        self.forward_zigzag_mamba = Mamba(
            d_model=self.group_channels,
            d_state=16,
            d_conv=4,
            expand=2
        )

        self.reverse_zigzag_mamba = Mamba(
            d_model=self.group_channels,
            d_state=16,
            d_conv=4,
            expand=2
        )

        self.skip_scale = nn.Parameter(torch.ones(1))

        # CSRM: Channel Saliency Recalibration Module
        self.csrm = CSRM(channels=channels, reduction=16)

        if self.use_proj:
            self.spatial_output_proj = nn.Sequential(
                nn.GroupNorm(group_num, channels),
                nn.Conv2d(channels, channels, kernel_size=1),
                nn.SiLU()
            )

    def _get_zigzag_order(self, H, W, device):
        order = []
        for s in range(H + W - 1):
            diag = []
            for h in range(H):
                w = s - h
                if 0 <= w < W:
                    diag.append((h, w))
            if s % 2 == 0:
                diag = diag[::-1]
            for h, w in diag:
                order.append(h * W + w)

        return torch.tensor(order, device=device, dtype=torch.long)

    def _build_zigzag_path(self, B, H, W, device, reverse=False):
        base_order = self._get_zigzag_order(H, W, device)

        if reverse:
            base_order = torch.flip(base_order, dims=[0])

        full_order = []
        for b in range(B):
            full_order.append(base_order + b * H * W)

        full_order = torch.cat(full_order, dim=0)
        return full_order

    def _scan_one_zigzag_direction(self, x_group, mamba, zigzag_path):
        B, G, H, W = x_group.shape

        x_re = x_group.permute(0, 2, 3, 1).contiguous()
        x_flat = x_re.view(B * H * W, G)

        x_flat = x_flat[zigzag_path]
        x_flat = x_flat.view(1, -1, G)

        x_flat = mamba(x_flat)

        x_flat = x_flat.view(B * H * W, G)

        inverse_order = torch.empty_like(zigzag_path)
        inverse_order[zigzag_path] = torch.arange(
            zigzag_path.numel(),
            device=x_group.device
        )

        x_flat = x_flat[inverse_order]

        x_recon = x_flat.view(B, H, W, G)
        x_recon = x_recon.permute(0, 3, 1, 2).contiguous()
        return x_recon

    def forward(self, x):
        B, C, H, W = x.shape
        identity = x

        x_norm = self.norm(x)

        x_forward_group, x_reverse_group = torch.split(
            x_norm,
            self.group_channels,
            dim=1
        )

        forward_zigzag_path = self._build_zigzag_path(
            B,
            H,
            W,
            x.device,
            reverse=False
        )

        reverse_zigzag_path = self._build_zigzag_path(
            B,
            H,
            W,
            x.device,
            reverse=True
        )

        forward_spatial_feature = self._scan_one_zigzag_direction(
            x_forward_group,
            self.forward_zigzag_mamba,
            forward_zigzag_path
        )

        reverse_spatial_feature = self._scan_one_zigzag_direction(
            x_reverse_group,
            self.reverse_zigzag_mamba,
            reverse_zigzag_path
        )

        dual_path_spatial_feature = torch.cat(
            [forward_spatial_feature, reverse_spatial_feature],
            dim=1
        )

        modulated_spatial_feature = dual_path_spatial_feature * self.skip_scale * x_norm

        recalibrated_spatial_feature = self.csrm(modulated_spatial_feature)

        if self.use_proj:
            x_out = self.spatial_output_proj(recalibrated_spatial_feature)
        else:
            x_out = recalibrated_spatial_feature

        if self.use_residual:
            return x_out + identity
        else:
            return x_out


# ==========================================
# 4. CBFM: Cross-Branch Fusion Module
#    跨分支融合模块，也就是 ZigCW-Mamba Block
# ==========================================
class ZigCWMambaBlock(nn.Module):
    def __init__(
        self,
        channels,
        use_residual,
        group_num=4,
        use_cbfm=True,
        spe_window_size=12,
        spe_stride=6,
        spe_token_dim=16,
        use_scpm=True
    ):
        super(ZigCWMambaBlock, self).__init__()
        self.use_cbfm = use_cbfm
        self.use_residual = use_residual

        if self.use_cbfm:
            self.branch_fusion_weights = nn.Parameter(torch.ones(2) / 2)
            self.softmax = nn.Softmax(dim=0)

        self.zspb = ZSPB(
            channels,
            use_residual=use_residual,
            group_num=group_num
        )

        self.cspb = CSPB(
            channels,
            use_residual=use_residual,
            group_num=group_num,
            window_size=spe_window_size,
            stride=spe_stride,
            token_dim=spe_token_dim,
            use_scpm=use_scpm
        )

    def forward(self, x):
        zspb_x = self.zspb(x)
        cspb_x = self.cspb(x)

        if self.use_cbfm:
            weights = self.softmax(self.branch_fusion_weights)
            fusion_x = zspb_x * weights[0] + cspb_x * weights[1]
        else:
            fusion_x = zspb_x + cspb_x

        if self.use_residual:
            return fusion_x + x
        else:
            return fusion_x


# ==========================================
# 5. 主体网络：ZigCW-Mamba
# ==========================================
class ZigCWMamba(nn.Module):
    def __init__(
        self,
        in_channels=128,
        hidden_dim=64,
        num_classes=10,
        use_residual=True,
        branch_type='both',
        group_num=4,
        use_cbfm=True,
        spe_window_size=12,
        spe_stride=6,
        spe_token_dim=16,
        use_scpm=True
    ):
        super(ZigCWMamba, self).__init__()
        self.branch_type = branch_type

        assert hidden_dim % 2 == 0
        assert hidden_dim % group_num == 0

        self.embedding = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=hidden_dim,
                kernel_size=1,
                stride=1,
                padding=0
            ),
            nn.GroupNorm(group_num, hidden_dim),
            nn.SiLU()
        )

        if branch_type == 'zspb':
            self.zigcw_mamba_blocks = nn.Sequential(
                ZSPB(hidden_dim, use_residual=use_residual, group_num=group_num),
                nn.AvgPool2d(2, 2),
                ZSPB(hidden_dim, use_residual=use_residual, group_num=group_num),
                nn.AvgPool2d(2, 2),
                ZSPB(hidden_dim, use_residual=use_residual, group_num=group_num),
            )

        elif branch_type == 'cspb':
            self.zigcw_mamba_blocks = nn.Sequential(
                CSPB(
                    hidden_dim,
                    use_residual=use_residual,
                    group_num=group_num,
                    window_size=spe_window_size,
                    stride=spe_stride,
                    token_dim=spe_token_dim,
                    use_scpm=use_scpm
                ),
                nn.AvgPool2d(2, 2),
                CSPB(
                    hidden_dim,
                    use_residual=use_residual,
                    group_num=group_num,
                    window_size=spe_window_size,
                    stride=spe_stride,
                    token_dim=spe_token_dim,
                    use_scpm=use_scpm
                ),
                nn.AvgPool2d(2, 2),
                CSPB(
                    hidden_dim,
                    use_residual=use_residual,
                    group_num=group_num,
                    window_size=spe_window_size,
                    stride=spe_stride,
                    token_dim=spe_token_dim,
                    use_scpm=use_scpm
                ),
            )

        elif branch_type == 'both':
            self.zigcw_mamba_blocks = nn.Sequential(
                ZigCWMambaBlock(
                    hidden_dim,
                    use_residual=use_residual,
                    group_num=group_num,
                    use_cbfm=use_cbfm,
                    spe_window_size=spe_window_size,
                    spe_stride=spe_stride,
                    spe_token_dim=spe_token_dim,
                    use_scpm=use_scpm
                ),
                nn.AvgPool2d(2, 2),
                ZigCWMambaBlock(
                    hidden_dim,
                    use_residual=use_residual,
                    group_num=group_num,
                    use_cbfm=use_cbfm,
                    spe_window_size=spe_window_size,
                    spe_stride=spe_stride,
                    spe_token_dim=spe_token_dim,
                    use_scpm=use_scpm
                ),
                nn.AvgPool2d(2, 2),
                ZigCWMambaBlock(
                    hidden_dim,
                    use_residual=use_residual,
                    group_num=group_num,
                    use_cbfm=use_cbfm,
                    spe_window_size=spe_window_size,
                    spe_stride=spe_stride,
                    spe_token_dim=spe_token_dim,
                    use_scpm=use_scpm
                ),
            )

        else:
            raise ValueError("branch_type must be one of ['zspb', 'cspb', 'both']")

        self.segmentation_head = nn.Sequential(
            nn.Conv2d(hidden_dim, 128, kernel_size=1, stride=1, padding=0),
            nn.GroupNorm(group_num, 128),
            nn.SiLU(),
            nn.Conv2d(128, num_classes, kernel_size=1, stride=1, padding=0)
        )

    def forward(self, x):
        x = self.embedding(x)
        x = self.zigcw_mamba_blocks(x)
        logits = self.segmentation_head(x)
        return logits


# ==========================================
# 6. 测试
# ==========================================
if __name__ == "__main__":
    model = ZigCWMamba(
        in_channels=128,
        hidden_dim=64,
        num_classes=10,
        use_residual=True,
        branch_type='both',
        group_num=4,
        use_cbfm=True,
        spe_window_size=12,
        spe_stride=6,
        spe_token_dim=16,
        use_scpm=True
    )

    x = torch.randn(2, 128, 64, 64)
    y = model(x)

    print("Input shape :", x.shape)
    print("Output shape:", y.shape)