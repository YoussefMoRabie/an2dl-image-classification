"""Common E13 inference preprocessing and nested dihedral view sets."""

import math

import torch
import torch.nn.functional as F


def views(images, count):
    if count not in (8, 16, 32):
        raise ValueError(f"Unsupported view count {count}")
    def resize(batch):
        return F.interpolate(batch, size=(320, 320), mode="bicubic", align_corners=False).clamp(0, 1)

    padded = F.pad(resize(images), (72, 72, 72, 72), mode="reflect") if count > 8 else None
    # First eight views use the exact E13 order. Then add 45 and 22.5 degree steps.
    angles = list(range(0, 16, 4))
    if count >= 16:
        angles.extend(range(2, 16, 4))
    if count == 32:
        angles.extend(range(1, 16, 2))
    for offsets in (angles[:4], angles[4:8], angles[8:]):
        for flip in (False, True):
            for step in offsets:
                if step % 4 == 0:
                    transformed = torch.rot90(images, step // 4, dims=(2, 3))
                    if flip:
                        transformed = torch.flip(transformed, dims=(3,))
                    yield resize(transformed)
                    continue
                else:
                    angle = step * math.pi / 8
                    scale = 320 / 464
                    c, s = scale * math.cos(angle), scale * math.sin(angle)
                    theta = images.new_tensor([[c, -s, 0], [s, c, 0]]).expand(len(images), -1, -1)
                    grid = F.affine_grid(theta, (len(images), 3, 320, 320), align_corners=False)
                    transformed = F.grid_sample(padded, grid, mode="bilinear", align_corners=False)
                yield torch.flip(transformed, dims=(3,)) if flip else transformed


def image_batch(images, device):
    return torch.as_tensor(images, device=device).permute(0, 3, 1, 2).float() / 255.0


def imagenet_norm(images):
    mean = images.new_tensor([.485, .456, .406])[None, :, None, None]
    std = images.new_tensor([.229, .224, .225])[None, :, None, None]
    return ((images - mean) / std).contiguous(memory_format=torch.channels_last)
