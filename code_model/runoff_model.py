import torch
import torch.nn as nn

def _best_gn_groups(ch):
    """Dynamically select the best group number for GroupNorm."""
    for g in (16, 8, 5, 4, 3, 2, 1):
        if ch % g == 0:
            return g
    return 1

class _DW_PW_Block(nn.Module):
    """Depthwise-Pointwise Convolution Block."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.dw  = nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False)
        self.gn1 = nn.GroupNorm(_best_gn_groups(in_ch), in_ch)
        self.act1= nn.ReLU()
        self.pw  = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=True)
        self.act2= nn.ReLU()
        self.proj = None
        if in_ch != out_ch:
            self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x = self.dw(x);  x = self.gn1(x); x = self.act1(x)
        x = self.pw(x);  x = self.act2(x)
        if self.proj is not None:
            identity = self.proj(identity)
        return x + identity


class AEFEncoderLite(nn.Module):
    """
    Satellite Embedding Encoder.

    Input:  (B, 65, K, K) -> 64 channels (Satellite) + 1 channel (Mask)
    Output: (B, attribute_embed)
    """
    def __init__(self, in_channels, mid_channels, attr_dim, mlp_drop):
        super().__init__()
        # CNN backbone
        self.block0 = _DW_PW_Block(in_channels, mid_channels)
        self.block1 = _DW_PW_Block(mid_channels, mid_channels)

        # Squeeze-and-Excitation (channel attention)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(mid_channels, mid_channels // 4, 1), nn.ReLU(),
            nn.Conv2d(mid_channels // 4, mid_channels, 1), nn.Sigmoid()
        )
        self.reduce = nn.Conv2d(mid_channels, 32, kernel_size=1, bias=False)

        # Spatial Pyramid Pooling (SPP)
        self.spp_sizes_max = (1, 2, 4)
        self.spp_sizes_avg = (1, 2)
        self.poolers_max = nn.ModuleList([nn.AdaptiveMaxPool2d((s, s)) for s in self.spp_sizes_max])
        self.poolers_avg = nn.ModuleList([nn.AdaptiveAvgPool2d((s, s)) for s in self.spp_sizes_avg])

        tiles_max = sum(s * s for s in self.spp_sizes_max)
        tiles_avg = sum(s * s for s in self.spp_sizes_avg)
        out_dim = 32 * (tiles_max + tiles_avg)

        # Projection head
        self.readout = nn.Sequential(
            nn.Dropout(mlp_drop),
            nn.Linear(out_dim, attr_dim),
        )

    def forward(self, aef_in):
        x = self.block1(self.block0(aef_in))
        x = self.reduce(x * self.se(x))
        feats = [p(x).flatten(1) for p in list(self.poolers_max) + list(self.poolers_avg)]
        return self.readout(torch.cat(feats, dim=1))


class LSTMRunoffModel(nn.Module):
    """
    Regional Rainfall-Runoff Model with Dual Encoders (Static + Satellite).

    Args:
        input_size:      Number of dynamic forcing variables (V).
        static_size:     Number of static attributes (S).
        attribute_embed: Dimension of the latent basin representation.
        use_static:      Whether to use the static attribute branch.
        use_aef:         Whether to use the satellite embedding branch.
    """
    def __init__(self, input_size, static_size, hidden_size, attribute_embed, num_layers=1, dropout=0.25,
                 use_static=True,  use_aef=True, aef_in_channels=65, aef_mid_channels=128,
                 attribute_embed_drop=0.00):
        super().__init__()
        self.use_static = use_static and static_size > 0
        self.use_aef    = use_aef
        self.attribute_embed = attribute_embed

        self.is_fusion_mode = self.use_static and self.use_aef

        # Static attribute encoder
        if self.use_static:
            mid_s = max(attribute_embed // 2, static_size)
            self.static_encoder = nn.Sequential(
                nn.Linear(static_size, mid_s),
                nn.ReLU(),
                nn.Dropout(attribute_embed_drop),
                nn.Linear(mid_s, attribute_embed)
            )
        else:
            self.static_encoder = None

        # Satellite embedding encoder
        if self.use_aef:
            self.aef_encoder = AEFEncoderLite(
                in_channels  = aef_in_channels,
                mid_channels = aef_mid_channels,
                attr_dim     = attribute_embed,
                mlp_drop     = attribute_embed_drop,
            )
        else:
            self.aef_encoder = None

        # Adaptive gating (scale balancing between modalities)
        if self.is_fusion_mode:
            self.static_gate = nn.Parameter(torch.tensor(0.3, dtype=torch.float32))
            self.aef_gate    = nn.Parameter(torch.tensor(0.3, dtype=torch.float32))
        else:
            self.static_gate = None
            self.aef_gate    = None

        # Feature fusion
        if self.is_fusion_mode:
            self.fuse = nn.Linear(attribute_embed * 2, attribute_embed, bias=True)
        else:
            self.fuse = None

        # LSTM decoder & prediction head
        fused_dim = attribute_embed
        self.lstm = nn.LSTM(
            input_size=input_size + fused_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, max(hidden_size // 4, 1)),
            nn.ReLU(),
            nn.Linear(max(hidden_size // 4, 1), 1),
        )

        self._init_weights()

    def _init_weights(self):
        """Custom weight initialization for stability."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)
        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
                hidden = param.shape[0] // 4
                param.data[hidden:2*hidden].add_(1.0)
        last = list(self.head)[-1]
        if isinstance(last, nn.Linear):
            nn.init.xavier_uniform_(last.weight)
            if last.bias is not None: nn.init.zeros_(last.bias)

    def _check_aef_triplet(self, Xb, XM, Mb):
        """Validate shapes of the satellite triplet (Features, Masked Features, Mask)."""
        B = Xb.shape[0]
        if Xb.shape != XM.shape:
            raise ValueError(f"Shape mismatch Xb/XM: {Xb.shape} vs {XM.shape}")
        if not (Mb.shape[0] == B and Mb.shape[1] == 1 and Mb.ndim == 4):
            raise ValueError(f"Mb shape must be (B,1,H,W), got {Mb.shape}")
        if Mb.shape[-2:] != Xb.shape[-2:]:
            raise ValueError(f"Mb spatial size must match Xb: {Mb.shape[-2:]} vs {Xb.shape[-2:]}")

    def _encode_static(self, x_static):
        z = self.static_encoder(x_static)
        if self.static_gate is not None:
            # z = z / z.norm(p=2, dim=1, keepdim=True).clamp_min(1e-4)
            z = z * self.static_gate.to(dtype=z.dtype, device=z.device)
        return z

    def _encode_aef_triplet(self, Xb, XM, Mb):
        self._check_aef_triplet(Xb, XM, Mb)
        aef_in = torch.cat([Xb, Mb], dim=1)
        z = self.aef_encoder(aef_in)
        if self.aef_gate is not None:
            # z = z / z.norm(p=2, dim=1, keepdim=True).clamp_min(1e-4)
            z = z * self.aef_gate.to(dtype=z.dtype, device=z.device)
        return z

    def forward(self, x_seq, x_static, aef_triplet):
        """
        Args:
            x_seq:        (B, T, V) - Dynamic forcing time series.
            x_static:     (B, S)    - Static basin attributes.
            aef_triplet:  (Xb, XM, Mb) - Satellite embedding tensors.
        """
        B, T, V = x_seq.shape
        device = x_seq.device
        dtype  = x_seq.dtype
        parts = []
        z_static = None
        z_aef = None

        # Encode static attributes
        if self.use_static:
            z_static = self._encode_static(x_static.to(device=device, dtype=dtype))
            parts.append(z_static)

        # Encode satellite embeddings
        if self.use_aef:
            Xb, XM, Mb = aef_triplet
            z_aef = self._encode_aef_triplet(
                Xb.to(device=device, dtype=dtype, non_blocking=True),
                XM.to(device=device, dtype=dtype, non_blocking=True),
                Mb.to(device=device, dtype=dtype, non_blocking=True),
            )
            parts.append(z_aef)

        # Fuse representations
        if self.is_fusion_mode:
            z_attr = torch.cat([z_static, z_aef], dim=1)
            z_attr = self.fuse(z_attr)
        else:
            z_attr = parts[0]

        # Broadcast basin representation across time steps
        z_b = z_attr.unsqueeze(1).expand(B, T, z_attr.shape[-1])
        x_cat = torch.cat([x_seq, z_b], dim=-1)

        # LSTM decoding
        out, _ = self.lstm(x_cat)
        y = self.head(out[:, -1, :])

        return y
