import torch
import torch.nn.functional as F

from .paper5_3 import BaseConv
from .swarmczs import SwarmCZS, inverse_cdf


def make_cond_zoom_and_unzoom_grids(weight_map, zoom_size=(64, 64), unzoom_size=(128, 128), endpoint_aligned=False):
    """构建条件 CDF Zoom 网格与无剪切双条带 Forward-CDF Unzoom 网格。"""
    weights = weight_map[:, 0].float() if weight_map.dtype in (torch.float16, torch.bfloat16) else weight_map[:, 0]
    eps = torch.finfo(weights.dtype).eps
    weights = weights + eps

    b, h, w = weights.shape
    zh, zw = zoom_size
    uh, uw = unzoom_size
    opts = dict(device=weights.device, dtype=weights.dtype)

    # 1. 条件 CDF 正向 Zoom 网格
    row_mass = weights.sum(dim=-1)
    cdf_y = F.pad(row_mass.cumsum(dim=-1), (1, 0))
    cdf_y = cdf_y / cdf_y[..., -1:].clamp_min(eps)

    if endpoint_aligned:
        y_fracs = torch.linspace(0.0, 1.0, zh, **opts)
        x_fracs = torch.linspace(0.0, 1.0, zw, **opts)
        inner_edges = (torch.arange(1, zh, **opts) - 0.5) / max(zh - 1, 1)
        edge_fracs = torch.cat((torch.zeros(1, **opts), inner_edges, torch.ones(1, **opts)))
    else:
        y_fracs = (torch.arange(zh, **opts) + 0.5) / zh
        x_fracs = (torch.arange(zw, **opts) + 0.5) / zw
        edge_fracs = torch.arange(zh + 1, **opts) / zh

    y_edges = inverse_cdf(row_mass, edge_fracs)
    y_zoom = inverse_cdf(row_mass, y_fracs)
    rows = torch.arange(h, **opts)[None, None, :]
    overlap = (torch.minimum(y_edges[:, 1:, None], rows + 1) - torch.maximum(y_edges[:, :-1, None], rows)).clamp_min(0)
    with torch.autocast(device_type=weights.device.type, enabled=False):
        col_mass = torch.einsum("bmh,bhw->bmw", overlap, weights)

    x_zoom = inverse_cdf(col_mass, x_fracs)
    y_zoom_grid = y_zoom[:, :, None].expand_as(x_zoom)
    zoom_grid = torch.stack((2.0 * x_zoom / w - 1.0, 2.0 * y_zoom_grid / h - 1.0), dim=-1)

    # 2. 解析前向 CDF 双条带反缩放 Unzoom 网格
    uy = (torch.arange(uh, **opts) + 0.5) * (h / uh)
    ux = (torch.arange(uw, **opts) + 0.5) * (w / uw)

    yi0 = uy.floor().long().clamp(0, h - 1)
    ty = (uy - yi0.to(weights.dtype))[None, :]
    v_frac = (1.0 - ty) * cdf_y[:, yi0] + ty * cdf_y[:, yi0 + 1]

    cdf_x = F.pad(col_mass.cumsum(dim=-1), (1, 0))
    cdf_x = cdf_x / cdf_x[..., -1:].clamp_min(eps)
    xi0 = ux.floor().long().clamp(0, w - 1)
    tx = (ux - xi0.to(weights.dtype))[None, None, :]
    cdf_x_ux = (1.0 - tx) * cdf_x[:, :, xi0] + tx * cdf_x[:, :, xi0 + 1]

    if endpoint_aligned:
        s = (v_frac * max(zh - 1, 1)).clamp(0.0, max(zh - 1.0 - 1e-6, 0.0))
        s0 = s.floor().long()
        s1 = (s0 + 1).clamp(max=zh - 1)
        ts = (s - s0.to(weights.dtype))[:, None, :, None]
        v0 = (s0.to(weights.dtype) / max(zh - 1, 1))[:, :, None].expand(b, uh, uw)
        v1 = (s1.to(weights.dtype) / max(zh - 1, 1))[:, :, None].expand(b, uh, uw)
        align_unzoom = True
    else:
        s = (v_frac * zh - 0.5).clamp(0.0, max(zh - 1.0 - 1e-6, 0.0))
        s0 = s.floor().long()
        s1 = (s0 + 1).clamp(max=zh - 1)
        ts = (s - s0.to(weights.dtype))[:, None, :, None]
        v0 = ((s0.to(weights.dtype) + 0.5) / zh)[:, :, None].expand(b, uh, uw)
        v1 = ((s1.to(weights.dtype) + 0.5) / zh)[:, :, None].expand(b, uh, uw)
        align_unzoom = False

    u0 = cdf_x_ux.gather(1, s0[:, :, None].expand(b, uh, uw))
    u1 = cdf_x_ux.gather(1, s1[:, :, None].expand(b, uh, uw))
    g0 = torch.stack((2.0 * u0 - 1.0, 2.0 * v0 - 1.0), dim=-1)
    g1 = torch.stack((2.0 * u1 - 1.0, 2.0 * v1 - 1.0), dim=-1)

    out_dtype = weight_map.dtype
    return zoom_grid.to(out_dtype), (g0.to(out_dtype), g1.to(out_dtype), ts.to(out_dtype), align_unzoom)


def apply_two_strip_unzoom(zoom_feat, unzoom_bundle):
    """沿 x 轴分别采样相邻两条带 s0 / s1，再沿 y 轴线性插值消除剪切畸变。"""
    g0, g1, ts, align_corners = unzoom_bundle
    f0 = F.grid_sample(zoom_feat, g0, mode="bilinear", padding_mode="border", align_corners=align_corners)
    f1 = F.grid_sample(zoom_feat, g1, mode="bilinear", padding_mode="border", align_corners=align_corners)
    return (1.0 - ts) * f0 + ts * f1


class SwarmCZSUnzoom(SwarmCZS):
    """端到端可微 SwarmCZS-Unzoom：条件 CDF 同步缩放 -> 局部卷积 -> 解析反缩放。"""
    def __init__(self, num_classes=1, backbone="cspdarknet", num_frame=5, kernel_size=7, dilation=3,
                 use_p3_residual=True, anti_alias_unzoom=True, endpoint_aligned=False, zoom_kernel_size=3):
        super().__init__(
            num_classes=num_classes,
            backbone=backbone,
            num_frame=num_frame,
            kernel_size=kernel_size,
            dilation=dilation,
        )
        self.use_p3_residual = use_p3_residual
        self.anti_alias_unzoom = anti_alias_unzoom
        self.endpoint_aligned = endpoint_aligned
        self.zoom_local_conv = BaseConv(128, 128, ksize=zoom_kernel_size, stride=1)

    def forward(self, inputs):
        curr_p2, p3, heat = self._extract_backbone_and_neck(inputs)
        p2_h, p2_w = curr_p2.shape[-2:]
        p3_h, p3_w = p3.shape[-2:]

        # 1. 构建正向 Zoom 与解析反缩放 Unzoom 网格
        weight = F.adaptive_avg_pool2d(heat.sigmoid(), (p2_h, p2_w))
        uz_size = (p2_h, p2_w) if self.anti_alias_unzoom else (p3_h, p3_w)
        zoom_grid, unzoom_bundle = make_cond_zoom_and_unzoom_grids(
            weight,
            zoom_size=(p3_h, p3_w),
            unzoom_size=uz_size,
            endpoint_aligned=self.endpoint_aligned,
        )

        # 2. P2 / P3 同步 Zoom 采样并在缩放域做局部卷积增强
        p2_zoom = F.grid_sample(curr_p2, zoom_grid, mode="bilinear", padding_mode="border", align_corners=False)
        p3_zoom = F.grid_sample(p3, zoom_grid, mode="bilinear", padding_mode="border", align_corners=False)
        local_zoom = self.zoom_local_conv(self.p2_fusion(torch.cat((p2_zoom, p3_zoom), dim=1)))

        # 3. 解析反缩放回均匀空间，抗锯齿池化并与 P3 残差融合后送入检测头
        unzoomed = apply_two_strip_unzoom(local_zoom, unzoom_bundle)
        if self.anti_alias_unzoom:
            unzoomed = F.avg_pool2d(unzoomed, kernel_size=2, stride=2)
        feat_64 = (p3 + unzoomed) if self.use_p3_residual else unzoomed

        self.last_sampling_weight = weight.detach()
        self.last_sampling_grid = zoom_grid.detach()
        return self.head([feat_64])


paper5 = SwarmCZSUnzoom
