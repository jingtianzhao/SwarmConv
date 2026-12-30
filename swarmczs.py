import math
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn
import torch.nn.functional as F

from .anomaly_motion_extractor import ConstructSwarmFeature, backgroundPredict
from .paper5_3 import BaseConv, EarlyFusionModule, YOLOPAFPN, YOLOXHead
from .rdian.segmentation import RDIAN


class RDIANDarknet(nn.Module):
    """RDIAN stem paired with downsampling stages producing dark3 / dark4 / dark5."""

    def __init__(self, out_features=("dark3", "dark4", "dark5")):
        super().__init__()
        self.out_features = out_features
        self.rdian = RDIAN()
        self.dark3 = nn.Sequential(
            nn.Conv2d(32, 64, 3, 2, 1, bias=False),
            nn.LeakyReLU(),
            nn.Conv2d(64, 64, 3, 2, 1, bias=False),
            nn.LeakyReLU(),
            nn.Conv2d(64, 128, 3, 2, 1, bias=False),
            nn.LeakyReLU(),
            nn.Conv2d(128, 128, 1, 1, 0, bias=False),
            nn.LeakyReLU(),
        )
        self.dark4 = BaseConv(128, 256, ksize=3, stride=2)
        self.dark5 = BaseConv(256, 512, ksize=3, stride=2)

    def forward(self, frame: torch.Tensor) -> dict[str, torch.Tensor]:
        dark3 = self.dark3(self.rdian(frame))
        dark4 = self.dark4(dark3)
        dark5 = self.dark5(dark4)
        outputs = {"dark3": dark3, "dark4": dark4, "dark5": dark5}
        return {name: outputs[name] for name in self.out_features}


class MemberVerifier(nn.Module):
    """Predict per-candidate member probability from multi-frame anomaly cues and self-attention."""

    def __init__(self, feature_dim: int = 32, num_frame: int = 5, hidden_dim: int = 64,
                 num_heads: int = 4, coord_freqs: int = 2):
        super().__init__()
        self.coord_freqs = coord_freqs
        self.motion_proj = nn.Linear(feature_dim * (2 * num_frame - 1), hidden_dim)
        self.token_proj = nn.Linear(hidden_dim + 1 + 2 + 4 * coord_freqs, hidden_dim)
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.score = nn.Linear(hidden_dim, 1)
        nn.init.normal_(self.score.weight, std=1e-3)
        nn.init.zeros_(self.score.bias)

    def _encode(self, coordinates: torch.Tensor) -> torch.Tensor:
        encoded = [coordinates]
        for idx in range(self.coord_freqs):
            freq = 2.0 ** idx
            encoded.extend([
                torch.sin(freq * math.pi * coordinates),
                torch.cos(freq * math.pi * coordinates),
            ])
        return torch.cat(encoded, dim=-1)

    def forward(self, frames: torch.Tensor, peaks: torch.Tensor, scores: torch.Tensor,
                centroid: torch.Tensor) -> torch.Tensor:
        _, num_frame, _, height, width = frames.shape
        normalized = torch.stack([
            peaks[..., 1] / max(width - 1, 1) * 2 - 1,
            peaks[..., 0] / max(height - 1, 1) * 2 - 1,
        ], dim=-1).unsqueeze(1)
        sampled = torch.stack([
            F.grid_sample(frames[:, t], normalized, mode="bilinear", align_corners=True).squeeze(2).transpose(1, 2)
            for t in range(num_frame)
        ], dim=2)
        motion = torch.cat([sampled, sampled[:, :, 1:] - sampled[:, :, :-1]], dim=2).flatten(2)
        relative = self._encode((peaks - centroid.unsqueeze(1)) / max(height, width))
        token = self.token_proj(torch.cat([self.motion_proj(motion), scores.unsqueeze(-1), relative], dim=-1))
        attended, _ = self.attention(token, token, token, need_weights=False)
        return self.score(self.norm(token + attended)).squeeze(-1)


class SwarmStructureEstimator(nn.Module):
    """Estimate anomaly heatmap, refine top-K peaks via 3x3 local soft-argmax, and verify members."""

    def __init__(self, token_dim: int = 128, spatial_dim: int = 128, kernel_size: int = 7,
                 dilation: int = 3, upsample: int = 4, score_threshold: float = 0.3,
                 num_frame: int = 5, swarm_dim: int = 32):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.upsample = upsample
        self.score_threshold = score_threshold

        self.swarm_proj = BaseConv(swarm_dim, token_dim // 2, ksize=1, stride=1)
        self.fuse = nn.Sequential(
            BaseConv(spatial_dim + token_dim // 2, token_dim, ksize=3, stride=1),
            BaseConv(token_dim, token_dim, ksize=3, stride=1),
        )
        self.heat_stem = BaseConv(token_dim, token_dim // 4, ksize=3, stride=1)
        self.heat_head = nn.Sequential(
            BaseConv(token_dim // 4, token_dim // 4, ksize=3, stride=1),
            nn.Conv2d(token_dim // 4, 1, 1),
        )
        nn.init.constant_(self.heat_head[-1].bias, -4.0)
        self.verifier = MemberVerifier(feature_dim=swarm_dim, num_frame=num_frame)

        self.last_heat = None
        self.last_peaks = None
        self.last_selected = None

    def base_grid(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        radius = (self.kernel_size // 2) * self.dilation
        axis = torch.linspace(-radius, radius, self.kernel_size, device=device, dtype=dtype)
        gy, gx = torch.meshgrid(axis, axis, indexing="ij")
        return torch.stack([gy, gx], dim=-1)

    def _topk_peaks(self, heat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _, height, width = heat.shape
        prob = torch.sigmoid(heat)
        pooled = F.max_pool2d(prob, 3, stride=1, padding=1)
        suppressed = prob * (pooled <= prob + 1e-6)
        scores, index = suppressed.flatten(1).topk(96, dim=1)
        row = torch.div(index, width, rounding_mode="floor")
        col = index % width
        shift = torch.tensor([-1.0, 0.0, 1.0], device=heat.device, dtype=heat.dtype)
        wy = (row.unsqueeze(-1) + shift.long()).clamp(0, height - 1)
        wx = (col.unsqueeze(-1) + shift.long()).clamp(0, width - 1)
        flat_win = (wy.unsqueeze(-1) * width + wx.unsqueeze(-2)).flatten(1)
        patch = prob.flatten(1).gather(1, flat_win).view(batch, 96, 3, 3)
        weight = patch / patch.sum(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        offset_y = (weight.sum(dim=3) * shift).sum(dim=2)
        offset_x = (weight.sum(dim=2) * shift).sum(dim=2)
        peaks = torch.stack([row.to(heat.dtype) + offset_y, col.to(heat.dtype) + offset_x], dim=-1)
        return peaks / self.upsample, scores

    def forward(self, swarm_feat: torch.Tensor, frames: torch.Tensor,
                spatial_feature: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        swarm_map = self.swarm_proj(swarm_feat)
        fused = self.fuse(torch.cat([swarm_map, spatial_feature], dim=1))
        stem = F.interpolate(self.heat_stem(fused), scale_factor=self.upsample, mode="bilinear", align_corners=False)
        heat = self.heat_head(stem)
        peaks, scores = self._topk_peaks(heat)

        threshold = (scores.amax(dim=1, keepdim=True) * self.score_threshold).clamp_min(1e-4)
        keep = (scores > threshold).to(peaks.dtype)
        keep = torch.where(keep.sum(dim=1, keepdim=True) > 0, keep, torch.ones_like(keep))
        provisional = (peaks * keep.unsqueeze(-1)).sum(dim=1) / keep.sum(dim=1, keepdim=True).clamp_min(1.0)

        confidence = torch.sigmoid(self.verifier(frames, peaks, scores, provisional))
        selected = keep * (confidence.detach() > 0.3).to(keep.dtype)
        selected = torch.where(selected.sum(dim=1, keepdim=True) > 0, selected, keep)

        self.last_heat = heat
        self.last_peaks = peaks
        self.last_selected = selected
        return heat, peaks, selected


@torch.no_grad()
def directional_neighbors(peaks: torch.Tensor, selected: torch.Tensor,
                          kernel_size: int = 7) -> tuple[torch.Tensor, torch.Tensor]:
    """One-to-one directional Hungarian matching from neighboring members to outer kernel taps."""
    b, n, _ = peaks.shape
    count, centre = kernel_size ** 2, kernel_size ** 2 // 2
    points = peaks.detach().float().cpu().numpy().astype(np.float64)
    keep = selected.detach().cpu().numpy() > 0.5

    indices = np.broadcast_to(np.arange(n)[None, :, None], (b, n, count)).copy()
    valid = np.zeros((b, n, count), dtype=bool)
    valid[:, :, centre] = True

    axis = np.arange(kernel_size) - kernel_size // 2
    gy, gx = np.meshgrid(axis, axis, indexing="ij")
    slots = np.stack([gy, gx], axis=-1).reshape(count, 2)
    outer = np.arange(count) != centre
    slots = slots[outer]
    slot_ids = np.flatnonzero(outer)

    slot_radius = np.linalg.norm(slots, axis=-1)
    slot_unit = slots / slot_radius[:, None]
    slot_radius = slot_radius / np.sqrt(np.mean(slot_radius ** 2))
    chebyshev = np.maximum(np.abs(slots[:, 0]), np.abs(slots[:, 1]))
    cosine_floor = np.cos(np.deg2rad(180.0 / (8.0 * chebyshev)))

    for batch in range(b):
        members = np.flatnonzero(keep[batch])
        for origin in members:
            delta = points[batch, members] - points[batch, origin]
            radius = np.linalg.norm(delta, axis=-1)
            distinct = radius > 1e-4
            candidates, delta, radius = members[distinct], delta[distinct], radius[distinct]
            order = np.argsort(radius, kind="stable")[: count - 1]
            candidates, delta, radius = candidates[order], delta[order], radius[order]
            if not len(candidates):
                continue
            cosine = np.clip(slot_unit @ (delta / radius[:, None]).T, -1.0, 1.0)
            compatible = cosine >= cosine_floor[:, None] - 1e-7
            normalized_radius = radius / np.sqrt(np.mean(radius ** 2))
            cost = np.round(1.0 - cosine + (slot_radius[:, None] - normalized_radius[None]) ** 2, decimals=10)
            penalty = count * (float(cost.max()) + 1.0)
            real_cost = np.where(compatible, cost, penalty * (count + 1))
            dummy_cost = np.full((count - 1, count - 1), penalty)
            rows, cols = linear_sum_assignment(np.concatenate([real_cost, dummy_cost], axis=1))
            accepted = cols < len(candidates)
            rows, cols = rows[accepted], cols[accepted]
            indices[batch, origin, slot_ids[rows]] = candidates[cols]
            valid[batch, origin, slot_ids[rows]] = True

    return (
        torch.as_tensor(indices, device=peaks.device, dtype=torch.long),
        torch.as_tensor(valid, device=peaks.device, dtype=torch.bool),
    )


class SwarmInformation(nn.Module):

    def __init__(self, spatial_dim: int = 128, kernel_size: int = 7, dilation: int = 3, num_frame: int = 5):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.swarm_str = SwarmStructureEstimator(
            token_dim=128,
            spatial_dim=spatial_dim,
            kernel_size=kernel_size,
            dilation=dilation,
            num_frame=num_frame,
        )
        self.last_tap_mask = None

    def forward(self, swarm_feat: torch.Tensor, frames: torch.Tensor,
                spatial_feature: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        heat, peaks, selected = self.swarm_str(swarm_feat, frames, spatial_feature)
        peaks = peaks.detach()
        selected = selected.detach()
        b, _, h, w = spatial_feature.shape

        yy, xx = torch.meshgrid(
            torch.arange(h, device=peaks.device, dtype=peaks.dtype),
            torch.arange(w, device=peaks.device, dtype=peaks.dtype),
            indexing="ij",
        )
        cells = torch.stack([yy, xx], dim=-1).reshape(1, h * w, 2).expand(b, -1, -1)
        anchor_index = torch.cdist(cells, peaks).masked_fill(selected[:, None] < 0.5, float("inf")).argmin(-1)

        indices, valid = directional_neighbors(peaks, selected, self.kernel_size)
        bi = torch.arange(b, device=peaks.device)[:, None]
        assignment = indices[bi, anchor_index]
        tap_valid = valid[bi, anchor_index]

        origin = peaks[bi, anchor_index]
        target = peaks[bi.unsqueeze(-1), assignment]
        displacement = target - origin.unsqueeze(2)
        grid = self.swarm_str.base_grid(peaks.device, peaks.dtype).reshape(1, 1, self.kernel_size ** 2, 2)
        offset = (displacement - grid).permute(0, 2, 3, 1).reshape(b, 2 * self.kernel_size ** 2, h, w).contiguous()

        tap_mask = tap_valid.transpose(1, 2).reshape(b, self.kernel_size ** 2, h, w).to(spatial_feature.dtype)
        self.last_tap_mask = tap_mask
        return offset, tap_mask, heat


def _bilinear_sample_2d(feat: torch.Tensor, sy: torch.Tensor, sx: torch.Tensor) -> torch.Tensor:
    b, c, h, w = feat.shape
    y0 = sy.floor()
    x0 = sx.floor()
    ly = sy - y0
    lx = sx - x0
    y0l, x0l = y0.long(), x0.long()
    y1l, x1l = y0l + 1, x0l + 1

    def _valid(yi: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        return ((yi >= 0) & (yi < h) & (xi >= 0) & (xi < w)).to(feat.dtype)

    m00, m01 = _valid(y0l, x0l), _valid(y0l, x1l)
    m10, m11 = _valid(y1l, x0l), _valid(y1l, x1l)

    y0c, y1c = y0l.clamp(0, h - 1), y1l.clamp(0, h - 1)
    x0c, x1c = x0l.clamp(0, w - 1), x1l.clamp(0, w - 1)

    flat = feat.view(b, c, h * w)

    def _gather(yi: torch.Tensor, xi: torch.Tensor) -> torch.Tensor:
        idx = (yi * w + xi).view(b, 1, -1).expand(b, c, -1)
        return flat.gather(2, idx).view(b, c, h, w)

    w00 = (1.0 - ly) * (1.0 - lx) * m00
    w01 = (1.0 - ly) * lx * m01
    w10 = ly * (1.0 - lx) * m10
    w11 = ly * lx * m11
    return (
        w00.unsqueeze(1) * _gather(y0c, x0c)
        + w01.unsqueeze(1) * _gather(y0c, x1c)
        + w10.unsqueeze(1) * _gather(y1c, x0c)
        + w11.unsqueeze(1) * _gather(y1c, x1c)
    )


class PairFeatureSwarmConv(nn.Module):

    def __init__(self, channels: int = 128, kernel_size: int = 7):
        super().__init__()
        self.kernel_size = kernel_size
        hidden = max(channels // 2, 1)
        self.relation_gate = nn.Sequential(
            nn.Linear(3 * channels, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, offset: torch.Tensor, weight: torch.Tensor,
                dilation: int = 3, mask: torch.Tensor | None = None) -> torch.Tensor:
        b, channels, h, w = x.shape
        cout, _, kh, kw = weight.shape
        count = kh * kw
        center_slot = count // 2
        yy, xx = torch.meshgrid(
            torch.arange(h, device=x.device, dtype=x.dtype),
            torch.arange(w, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        center = x.permute(0, 2, 3, 1)
        center_mask = 1.0 if mask is None else mask[:, center_slot : center_slot + 1]
        center_out = torch.einsum("bihw,oi->bohw", x * center_mask, weight[:, :, kh // 2, kw // 2])
        correction = x.new_zeros(b, cout, h, w)
        denominator = (
            count - 1
            if mask is None
            else (mask.sum(1, keepdim=True) - mask[:, center_slot : center_slot + 1]).clamp_min(1.0)
        )
        for slot in range(count):
            if slot == center_slot:
                continue
            row, col = divmod(slot, kw)
            sy = yy + (row - kh // 2) * dilation + offset[:, 2 * slot]
            sx = xx + (col - kw // 2) * dilation + offset[:, 2 * slot + 1]
            neighbor = _bilinear_sample_2d(x, sy, sx).permute(0, 2, 3, 1)
            diff = neighbor - center
            gate = self.relation_gate(torch.cat([center, neighbor, diff], dim=-1))
            feat = (gate * diff).permute(0, 3, 1, 2)
            if mask is not None:
                feat = feat * mask[:, slot : slot + 1]
            correction = correction + torch.einsum("bihw,oi->bohw", feat, weight[:, :, row, col])
        return center_out + correction / denominator



class SwarmNeck(nn.Module):

    def __init__(self, channels=(128, 256, 512), num_frame: int = 5, fusion_dim: int = 128,
                 kernel_size: int = 7, dilation: int = 3, use_early_fusion: bool = True,
                 use_motion_branch: bool = False):
        super().__init__()
        self.num_frame = num_frame
        self.ksize = kernel_size
        self.dilation = dilation
        self.use_early_fusion = use_early_fusion
        self.use_motion_branch = use_motion_branch

        if use_early_fusion:
            self.early_fusion = EarlyFusionModule(list(channels), fusion_dim)
        self.backgroundpredict = backgroundPredict(fusion_dim)
        self.construct_swarm = ConstructSwarmFeature(input_dim=1, embed_dim=32, dim_output=32)
        self.swarm_info = SwarmInformation(fusion_dim, kernel_size=kernel_size, dilation=dilation, num_frame=num_frame)
        self.swarm_conv = PairFeatureSwarmConv(fusion_dim, kernel_size=kernel_size)
        self.weight = nn.Parameter(torch.empty(fusion_dim, fusion_dim, kernel_size, kernel_size))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        if use_motion_branch:
            self.motion_fuse = nn.Sequential(
                nn.Conv3d(fusion_dim, fusion_dim, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm3d(fusion_dim),
                nn.SiLU(inplace=False),
                nn.Conv3d(fusion_dim, fusion_dim, kernel_size=(num_frame, 1, 1), bias=False),
                nn.BatchNorm3d(fusion_dim),
                nn.SiLU(inplace=False),
            )
            self.det_fuse = BaseConv(fusion_dim * 2, fusion_dim, 3, 1)

    def forward(self, feats) -> tuple[torch.Tensor, torch.Tensor]:
        if self.use_early_fusion:
            fused = torch.stack([self.early_fusion(feats[t]) for t in range(self.num_frame)], dim=1)
        else:
            fused = feats
        swarm_feature, swarm_frames = self.construct_swarm(self.backgroundpredict(fused))
        current = fused[:, -1]
        offset, tap_mask, heat = self.swarm_info(swarm_feature, swarm_frames, current)
        evidence = self.swarm_conv(current, offset, self.weight, dilation=self.dilation, mask=tap_mask)
        if self.use_motion_branch:
            motion = self.motion_fuse(fused.permute(0, 2, 1, 3, 4)).squeeze(2)
            det = self.det_fuse(torch.cat([current, motion], dim=1))
            output = det + evidence
        else:
            output = evidence
        return output, heat

def inverse_cdf(mass: torch.Tensor, fractions: torch.Tensor) -> torch.Tensor:
    """Piecewise-linear 1D inverse CDF mapping cumulative fractions to continuous coordinates."""
    eps = torch.finfo(mass.dtype).eps
    cdf = F.pad(mass.cumsum(dim=-1), (1, 0))
    cdf = cdf / cdf[..., -1:].clamp_min(eps)
    frac = fractions.expand(*mass.shape[:-1], fractions.numel()).contiguous()
    index = (torch.searchsorted(cdf.detach().contiguous(), frac.detach(), right=True) - 1).clamp(
        0, mass.shape[-1] - 1
    )
    left = cdf.gather(-1, index)
    right = cdf.gather(-1, index + 1)
    return index.to(mass.dtype) + (frac - left) / (right - left).clamp_min(eps)


def make_sampling_grid(weight_map: torch.Tensor, output_size=(64, 64)) -> torch.Tensor:
    weights = weight_map[:, 0].float() if weight_map.dtype in (torch.float16, torch.bfloat16) else weight_map[:, 0]
    weights = weights + torch.finfo(weights.dtype).eps
    height, width = weights.shape[-2:]
    out_h, out_w = output_size
    opts = dict(device=weights.device, dtype=weights.dtype)

    row_mass = weights.sum(dim=-1)
    y_edges = inverse_cdf(row_mass, torch.arange(out_h + 1, **opts) / out_h)
    y = inverse_cdf(row_mass, (torch.arange(out_h, **opts) + 0.5) / out_h)
    rows = torch.arange(height, **opts)[None, None, :]
    overlap = (torch.minimum(y_edges[:, 1:, None], rows + 1) - torch.maximum(y_edges[:, :-1, None], rows)).clamp_min(0)
    with torch.autocast(device_type=weights.device.type, enabled=False):
        column_mass = torch.einsum("bmh,bhw->bmw", overlap, weights)
    x = inverse_cdf(column_mass, (torch.arange(out_w, **opts) + 0.5) / out_w)
    y = y[:, :, None].expand_as(x)
    return torch.stack((2 * x / width - 1, 2 * y / height - 1), dim=-1)


def distinct_sampling_grid(weight_map: torch.Tensor, output_size=(64, 64)) -> torch.Tensor:
    batch, _, height, width = weight_map.shape
    out_h, out_w = output_size
    count = out_h * out_w
    continuous = make_sampling_grid(weight_map, output_size)
    cells = ((continuous + 1) * continuous.new_tensor((width, height)) / 2).floor().long()
    cells[..., 0].clamp_(0, width - 1)
    cells[..., 1].clamp_(0, height - 1)
    selections = []
    for idx in range(batch):
        selected = (cells[idx, ..., 1] * width + cells[idx, ..., 0]).flatten().unique()
        remaining = weight_map[idx].flatten().clone()
        remaining[selected] = -torch.inf
        fill = remaining.topk(count - selected.numel()).indices
        selections.append(torch.cat((selected, fill)))
    selected = torch.stack(selections)
    x = 2 * (selected.remainder(width) + 0.5) / width - 1
    y = 2 * (selected.div(width, rounding_mode="floor") + 0.5) / height - 1
    return torch.stack((x, y), dim=-1).reshape(batch, out_h, out_w, 2)


def _sample_neighborhood(feature: torch.Tensor, query: torch.Tensor, patch_size: int):
    batch, channels, height, width = feature.shape
    out_h, out_w = query.shape[1:3]
    axis = torch.arange(patch_size, device=query.device, dtype=query.dtype) - patch_size // 2
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    offsets = torch.stack((x, y), dim=-1).reshape(1, 1, 1, patch_size, patch_size, 2)
    offsets = offsets * query.new_tensor((2 / width, 2 / height))
    locations = query[..., None, None, :] + offsets
    valid = ((locations >= -1) & (locations <= 1)).all(dim=-1)
    patches = F.grid_sample(
        feature,
        locations.reshape(batch, out_h * out_w, patch_size ** 2, 2),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
    patches = patches.permute(0, 2, 1, 3).reshape(-1, channels, patch_size, patch_size)
    valid = valid.reshape(-1, 1, patch_size, patch_size)
    return patches, valid


def shared_context_readout(head: YOLOXHead, feature: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    stem = head.stems[0](feature)

    def _read_branch(blocks):
        context = blocks[0](stem)
        last_block = blocks[1]
        conv = last_block.conv
        patches, valid = _sample_neighborhood(context, query, conv.kernel_size[0])
        out = F.conv2d(patches, conv.weight, conv.bias, stride=conv.stride, dilation=conv.dilation, groups=conv.groups)
        out = last_block.act(last_block.bn(out))
        border = conv.kernel_size[0] // 2
        return out * valid[..., border:-border, border:-border]

    cls_feat = _read_branch(head.cls_convs[0])
    reg_feat = _read_branch(head.reg_convs[0])

    batch, out_h, out_w = query.shape[:3]
    logits = torch.cat((head.reg_preds[0](reg_feat), head.obj_preds[0](reg_feat), head.cls_preds[0](cls_feat)), dim=1)
    logits = logits.reshape(batch, out_h, out_w, -1).permute(0, 3, 1, 2)
    scale = feature.shape[-1] / out_w
    return torch.cat((
        logits[:, :2] / scale + 0.5 - 0.5 / scale,
        logits[:, 2:4] - math.log(scale),
        logits[:, 4:],
    ), dim=1)


_LEGACY_UNUSED_KEYS = (
    "neck.local_conv.",
    "neck.swarm_scale",
    "neck.swarm_info.swarm_str.gate_scale",
    "neck.swarm_info.swarm_str.gate_bias",
    "neck.motion_mask_head.",
)


class SwarmCZS(nn.Module):


    detection_stride = 8

    def __init__(self, num_classes: int = 1, backbone: str = "cspdarknet", num_frame: int = 5,
                 kernel_size: int = 7, dilation: int = 3):
        super().__init__()
        self.backbone_type = backbone.lower()
        self.num_frame = num_frame

        self.backbone = YOLOPAFPN(0.33, 0.50)
        if self.backbone_type == "rdian":
            self.backbone.backbone = RDIANDarknet()
            self.min_feature_size = 64
            self.neck = SwarmNeck(
                channels=(128, 256, 512),
                num_frame=num_frame,
                fusion_dim=128,
                kernel_size=kernel_size,
                dilation=dilation,
                use_early_fusion=False,
                use_motion_branch=True,
            )
        else:
            self.mulit1 = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(512, 256, 3, 1, 1))
            self.mulit2 = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(256, 128, 3, 1, 1))
            self.conv1 = nn.Conv2d(512, 256, 3, 1, 1)
            self.conv2 = nn.Conv2d(256, 128, 3, 1, 1)
            self.neck = SwarmNeck(
                channels=(128, 256, 512),
                num_frame=num_frame,
                fusion_dim=128,
                kernel_size=kernel_size,
                dilation=dilation,
                use_early_fusion=True,
                use_motion_branch=False,
            )

        self.head = YOLOXHead(num_classes=num_classes, width=1.0, in_channels=[128], act="silu")
        self.p2_fusion = BaseConv(64 + 128, 128, ksize=1, stride=1)
        self.last_sampling_weight = None
        self.last_sampling_grid = None

    def _extract_backbone_and_neck(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        frames, p2_frames = [], []

        def _capture_p2(_module, _inputs, output):
            p2_frames.append(output)

        p2_module = self.backbone.backbone.dark3[3] if self.backbone_type == "rdian" else self.backbone.backbone.dark2
        with p2_module.register_forward_hook(_capture_p2):
            for t in range(self.num_frame):
                if self.backbone_type == "rdian":
                    p3 = self.backbone(inputs[:, :, t])[0]
                    if min(p3.shape[-2:]) < self.min_feature_size:
                        p3 = F.interpolate(
                            p3, size=(self.min_feature_size, self.min_feature_size),
                            mode="bilinear", align_corners=False,
                        )
                    frames.append(p3)
                else:
                    p3, p4, p5 = self.backbone(inputs[:, :, t])
                    fused_p4 = self.conv1(torch.cat((self.mulit1(p5), p4), dim=1))
                    fused_p3 = self.conv2(torch.cat((self.mulit2(fused_p4), p3), dim=1))
                    frames.append([fused_p3, fused_p4, p5])

        neck_in = torch.stack(frames, dim=1) if self.backbone_type == "rdian" else frames
        p3, heat = self.neck(neck_in)
        return p2_frames[-1], p3, heat

    def forward(self, inputs: torch.Tensor) -> dict[str, list[torch.Tensor]]:
        current_p2, p3, heat = self._extract_backbone_and_neck(inputs)
        upsampled = F.interpolate(p3, size=current_p2.shape[-2:], mode="bilinear", align_corners=False)
        feature = self.p2_fusion(torch.cat((current_p2, upsampled), dim=1))

        weight = F.adaptive_avg_pool2d(heat.sigmoid(), current_p2.shape[-2:])
        query = distinct_sampling_grid(weight, p3.shape[-2:])
        logits = shared_context_readout(self.head, feature, query)

        self.last_sampling_weight = weight.detach()
        self.last_sampling_grid = query.detach()
        return {"outputs": [logits], "sampling_grids": [query]}

    def load_pretrained_weights(self, weights_path: str, map_location: str = "cpu") -> None:
        """Load adopted optimal checkpoints (filtering out only dead legacy keys from older code)."""
        state = torch.load(weights_path, map_location=map_location, weights_only=True)
        filtered = {k: v for k, v in state.items() if not k.startswith(_LEGACY_UNUSED_KEYS)}
        self.load_state_dict(filtered, strict=True)

