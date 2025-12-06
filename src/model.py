import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_time_emb(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half_dim = dim // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, device=timesteps.device) * -emb)
    emb = timesteps.float().unsqueeze(1) * emb.unsqueeze(0)
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class TimeMLP(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(t)


class ResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_dim: int, groups: int = 32):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(F.silu(t))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class AttentionBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels)
        self.q = nn.Conv2d(channels, channels, 1)
        self.k = nn.Conv2d(channels, channels, 1)
        self.v = nn.Conv2d(channels, channels, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        h_in = self.norm(x)
        q = self.q(h_in).reshape(b, c, h * w).permute(0, 2, 1)
        k = self.k(h_in).reshape(b, c, h * w)
        v = self.v(h_in).reshape(b, c, h * w).permute(0, 2, 1)
        attn = torch.bmm(q, k) * (c ** -0.5)
        attn = attn.softmax(dim=-1)
        h_out = torch.bmm(attn, v).permute(0, 2, 1).reshape(b, c, h, w)
        h_out = self.proj(h_out)
        return x + h_out


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.ConvTranspose2d(channels, channels, 4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 128,
        channel_mults=(1, 2, 2, 2),
        num_res_blocks: int = 2,
        time_emb_dim: int = 512,
        attn_resolutions=(16,),
    ):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )

        self.time_dim = time_emb_dim
        self.in_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        downs = []
        channels = base_channels
        res = 32
        for i, mult in enumerate(channel_mults):
            out_ch = base_channels * mult
            for _ in range(num_res_blocks):
                downs.append(ResidualBlock(channels, out_ch, time_emb_dim))
                if res in attn_resolutions:
                    downs.append(AttentionBlock(out_ch))
                channels = out_ch
            if i != len(channel_mults) - 1:
                downs.append(Downsample(channels))
                res //= 2
        self.downs = nn.ModuleList(downs)

        self.mid = nn.ModuleList(
            [
                ResidualBlock(channels, channels, time_emb_dim),
                AttentionBlock(channels),
                ResidualBlock(channels, channels, time_emb_dim),
            ]
        )

        ups = []
        res = 32 // (2 ** (len(channel_mults) - 1))
        for i, mult in reversed(list(enumerate(channel_mults))):
            out_ch = base_channels * mult
            for _ in range(num_res_blocks):
                ups.append(ResidualBlock(channels + out_ch, out_ch, time_emb_dim))
                if res in attn_resolutions:
                    ups.append(AttentionBlock(out_ch))
                channels = out_ch
            if i != 0:
                ups.append(Upsample(channels))
                res *= 2
        self.ups = nn.ModuleList(ups)

        self.out_norm = nn.GroupNorm(32, channels)
        self.out_conv = nn.Conv2d(channels, in_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        t_emb = sinusoidal_time_emb(timesteps, self.time_dim)
        t_emb = self.time_mlp(t_emb)

        h = self.in_conv(x)
        skips = []
        for layer in self.downs:
            if isinstance(layer, ResidualBlock):
                h = layer(h, t_emb)
                skips.append(h)
            else:
                h = layer(h)
        for layer in self.mid:
            if isinstance(layer, ResidualBlock):
                h = layer(h, t_emb)
            else:
                h = layer(h)
        for layer in self.ups:
            if isinstance(layer, ResidualBlock):
                skip = skips.pop()
                h = torch.cat([h, skip], dim=1)
                h = layer(h, t_emb)
            else:
                h = layer(h)
        h = F.silu(self.out_norm(h))
        return self.out_conv(h)
