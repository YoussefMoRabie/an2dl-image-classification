# %% Imports and experiment settings
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import gc
import hashlib
import json
import math
import os
import random
import shutil
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, Dataset, TensorDataset
import torchvision
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode, functional as TF

CLASSES = tuple(range(10))
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
FOUR_VIEWS = ((0, False), (1, False), (2, False), (3, False))
IDENTITY = FOUR_VIEWS[:1]
DIHEDRAL8 = FOUR_VIEWS + tuple((turn, True) for turn in range(4))
VIEW_MODES = {"identity": IDENTITY, "rotate4": FOUR_VIEWS, "dihedral8": DIHEDRAL8}


@dataclass(frozen=True)
class Config:
    name: str
    backbone: str
    pretrained: bool
    epochs: int
    frozen_epochs: int = 0
    image_size: int = 224
    batch_size: int = 48
    backbone_lr: float = 2e-4
    head_lr: float = 8e-4
    weight_decay: float = 0.02
    smoothing: float = 0.05
    augment: bool = True
    cache_features: bool = False
    patience: int = 5
    seed: int = 2627
    unfreeze_from: int = 0
    head_width: int = 0
    stronger_photometric: bool = False
    continuous_rotation: bool = False
    crop_size: int | None = None
    ema_decay: float | None = None
    layer_lr_decay: float = 1.0
    robust_loss_q: float | None = None
    mixup_alpha: float = 0.0
    distill_temperature: float = 1.0
    stochastic_depth_prob: float | None = None


BENCHMARK = (
    Config("e01_effnet_frozen", "efficientnet_b2", True, 6, frozen_epochs=6),
    Config("e02_effnet_full", "efficientnet_b2", True, 18, frozen_epochs=2),
    Config("e03_convnext_full", "convnext_tiny", True, 16, frozen_epochs=1, batch_size=32),
    Config("e04_effnet_partial", "efficientnet_b2", True, 12, frozen_epochs=1, unfreeze_from=6),
)
CPU_BASELINE = (
    Config("e00_effnet_cached", "efficientnet_b2", True, 24, frozen_epochs=24,
           image_size=160, batch_size=64, head_lr=0.002, augment=False, cache_features=True),
)
CPU_STUDY = (
    Config("e05_effnet_augmented", "efficientnet_b2", True, 24, frozen_epochs=24,
           image_size=160, batch_size=64, head_lr=0.001, cache_features=True, head_width=256),
    Config("e06_convnext_cached", "convnext_tiny", True, 24, frozen_epochs=24,
           image_size=160, batch_size=48, head_lr=0.002, augment=False, cache_features=True),
)
GPU_SHIFT = (replace(BENCHMARK[1], name="e07_effnet_photometric", stronger_photometric=True),)
GPU_NATIVE = (
    Config("e08_convnext_native", "convnext_tiny", False, 7, image_size=256,
           batch_size=24, backbone_lr=4e-5, head_lr=1.2e-4, patience=4, seed=4817),
)
GPU_SWIN = (
    Config("e09_swin_full", "swin_t", True, 13, frozen_epochs=1,
           batch_size=24, backbone_lr=1e-4, head_lr=5e-4, seed=4817),
)
WEIGHTS = {
    "efficientnet_b2": (models.efficientnet_b2, models.EfficientNet_B2_Weights.IMAGENET1K_V1),
    "convnext_tiny": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1),
    "convnext_small": (models.convnext_small, models.ConvNeXt_Small_Weights.IMAGENET1K_V1),
    "swin_t": (models.swin_t, models.Swin_T_Weights.IMAGENET1K_V1),
}
WEIGHT_SHA256 = {
    "convnext_small-0c510722.pth":
        "0c510722adfd92966a2bd72b92f785ca05966bbac03cafe2f7a90b1f54bfab9a",
}


# %% Dataset audit, grouped validation and augmentation
def find_data_root(base="/kaggle/input"):
    """Find the competition input inside Kaggle or accept the extracted local root."""
    base = Path(base)
    candidates = [base, *[p.parent for p in sorted(base.rglob("train.csv"))]]
    for root in candidates:
        if (
            (root / "train.csv").is_file() and (root / "sample_submission.csv").is_file()
            and (root / "train").is_dir() and (root / "test").is_dir()
        ):
            return root
    raise FileNotFoundError(f"No competition data directory under {base}")


def read_metadata(root, include_test=False):
    train = pd.read_csv(root / "train.csv", dtype={"id": str})
    if list(train.columns) != ["id", "label"] or train.isna().any().any():
        raise ValueError("Invalid train.csv schema or missing values")
    if train["id"].duplicated().any() or set(train["label"]) != set(CLASSES):
        raise ValueError("Expected unique training IDs and labels 0 through 9")
    if not include_test:
        return train

    sample = pd.read_csv(root / "sample_submission.csv", dtype={"id": str})
    if list(sample.columns) != ["id", "label"] or sample["id"].isna().any() or not sample["id"].is_unique:
        raise ValueError("Invalid sample submission")
    if set(train["id"]) & set(sample["id"]):
        raise ValueError("Training and test identifiers overlap")
    return train, sample


def read_rgb(path):
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
        if rgb.shape != (256, 256, 3):
            raise ValueError(f"Unexpected input image dimensions for {path}")
        return rgb


def load_images(directory, ids, threads=8):
    """Decode an image set once into a compact, ordered RGB array."""
    paths = [directory / f"{key}.png" for key in ids]
    pixels = np.empty((len(paths), 256, 256, 3), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=threads) as pool:
        # Bounded batches keep queued decoded arrays small.
        for start in range(0, len(paths), 64):
            for index, rgb in enumerate(pool.map(read_rgb, paths[start:start + 64]), start):
                pixels[index] = rgb
    return pixels


def load_training_images(root, train, threads=8):
    """Decode each training image once and group exact duplicate pixels."""
    pixels = load_images(root / "train", train["id"], threads)
    groups = np.array([hashlib.blake2b(rgb, digest_size=16).hexdigest() for rgb in pixels])
    return pixels, groups


def grouped_split(labels, groups, fold=0, seed=2627):
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_idx, val_idx = list(splitter.split(np.zeros(len(labels)), labels, groups))[fold]
    if set(groups[train_idx]) & set(groups[val_idx]):
        raise RuntimeError("A duplicate group appears in both partitions")
    if set(labels[train_idx]) != set(CLASSES) or set(labels[val_idx]) != set(CLASSES):
        raise ValueError("Both partitions must cover all ten classes")
    return train_idx, val_idx


def select_hard_pseudo(probabilities, labels, threshold=.90, size_ratio=0.0, prior_multiplier=1.5):
    """Return confident indices subject to class quotas on the final selected size."""
    if not 0 < threshold <= 1 or size_ratio < 0 or prior_multiplier < 1:
        raise ValueError("Invalid pseudo-label thresholds or quotas")
    predicted = probabilities.argmax(1)
    confidence = probabilities.max(1)
    priors = np.bincount(labels, minlength=len(CLASSES)) / len(labels)
    groups = [np.flatnonzero((predicted == k) & (confidence >= threshold)) for k in CLASSES]
    size = sum(map(len, groups))
    if size_ratio:
        size = min(size, int(size_ratio * len(labels)))
    while size > 0:
        quotas = size * prior_multiplier * priors
        caps = np.floor(quotas).astype(int)
        if prior_multiplier == 1:
            order = np.argsort(-(quotas - caps), kind="stable")
            caps[order[:size - caps.sum()]] += 1
        feasible = sum(min(len(group), cap) for group, cap in zip(groups, caps))
        if feasible >= size:
            accepted = np.concatenate([
                group[np.argsort(-confidence[group], kind="stable")[:cap]]
                for group, cap in zip(groups, caps)
            ])
            return accepted[np.argsort(-confidence[accepted], kind="stable")[:size]]
        size = feasible
    return np.empty(0, dtype=int)


def rotate_reflected(image, angle):
    """Pad far enough that the inverse rotation never samples outside the padded image."""
    size = min(image.shape[-2:]) if isinstance(image, torch.Tensor) else min(image.size)
    padding = math.ceil(size * (math.sqrt(2) - 1) / 2) + 2
    padded = TF.pad(image, padding, padding_mode="reflect")
    rotated = TF.rotate(padded, angle, interpolation=InterpolationMode.BILINEAR)
    return TF.center_crop(rotated, [size, size])


class GalaxyDataset(Dataset):
    def __init__(self, ids, size, *, images=None, directory=None, labels=None, augment=False,
                 stronger_photometric=False, continuous_rotation=False, crop_size=None):
        self.ids = list(ids)
        self.images = images
        self.directory = directory
        self.labels = None if labels is None else np.asarray(labels)
        self.augment = augment
        self.continuous_rotation = continuous_rotation
        self.crop_size = crop_size
        self.gamma_range = (0.62, 1.7) if stronger_photometric else (0.73, 1.38)
        steps = [transforms.Resize((size, size), interpolation=InterpolationMode.BICUBIC)]
        if augment:
            brightness, contrast = (0.43, 0.36) if stronger_photometric else (0.28, 0.24)
            steps += [
                transforms.RandomApply([transforms.ColorJitter(brightness=brightness, contrast=contrast,
                                                               saturation=0.12)], p=0.75),
                transforms.RandomApply([transforms.GaussianBlur(3, (0.1, 1.1))], p=0.12),
            ]
        self.transform = transforms.Compose(steps + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        key = self.ids[index]
        rgb = self.images[index] if self.images is not None else read_rgb(self.directory / f"{key}.png")
        image = Image.fromarray(rgb)
        if self.augment and random.random() < 0.5:
            image = TF.hflip(image)
        if self.augment:
            # Orthogonal rotations preserve pixel geometry and avoid resampling.
            if self.continuous_rotation:
                image = rotate_reflected(image, random.uniform(0, 360))
            else:
                image = TF.rotate(image, 90 * random.randrange(4))
            if random.random() < 0.4:
                image = TF.adjust_gamma(image, random.uniform(*self.gamma_range))
        if self.crop_size is not None:
            image = TF.center_crop(image, [self.crop_size, self.crop_size])
        target = self.labels[index] if self.labels is not None and self.labels.ndim == 2 else (
            int(self.labels[index]) if self.labels is not None else -1
        )
        return self.transform(image), target, key


def seed_process(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def make_loader(dataset, batch_size, device, workers, seed, shuffle=False):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
        pin_memory=device.type == "cuda", persistent_workers=workers > 0,
        worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(seed),
    )


# %% Backbones, training loop and validation metrics
def classifier(model):
    """Return the trained head across the convolutional and Swin backbones."""
    return model.head if hasattr(model, "head") else model.classifier


def make_model(backbone, pretrained=False, weight_root=None, head_width=0, stochastic_depth_prob=None):
    builder, weights = WEIGHTS[backbone]
    options = {} if stochastic_depth_prob is None else {"stochastic_depth_prob": stochastic_depth_prob}
    model = builder(weights=weights if pretrained and weight_root is None else None, **options)
    if pretrained and weight_root is not None:
        filename = Path(weights.url).name
        path = Path(weight_root) / filename
        if not path.is_file():
            matches = list(Path(weight_root).rglob(filename))
            if len(matches) != 1:
                raise FileNotFoundError(f"Expected one mounted official weight file named {filename}")
            path = matches[0]
        expected_hash = filename.rsplit("-", 1)[1].split(".")[0]
        with path.open("rb") as fp:
            actual_hash = hashlib.file_digest(fp, "sha256").hexdigest()
        if not actual_hash.startswith(expected_hash):
            raise ValueError(f"Official weight file checksum mismatch for {filename}")
        if filename in WEIGHT_SHA256 and actual_hash != WEIGHT_SHA256[filename]:
            raise ValueError(f"Full SHA-256 mismatch for {filename}")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    head = classifier(model)
    features = head.in_features if isinstance(head, nn.Linear) else head[-1].in_features
    if head_width:
        replacement = nn.Sequential(
            nn.LayerNorm(features), nn.Linear(features, head_width),
            nn.GELU(), nn.Dropout(0.20), nn.Linear(head_width, len(CLASSES)),
        )
    else:
        replacement = nn.Linear(features, len(CLASSES))
    if hasattr(model, "head"):
        model.head = replacement
    else:
        head[-1] = replacement
    return model


def image_batch(x, device):
    x = x.to(device, non_blocking=True)
    return x.contiguous(memory_format=torch.channels_last) if device.type in {"cuda", "cpu"} else x


def amp(device):
    return torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()


def stage_train(model, frozen, unfreeze_from):
    model.train()
    frozen_until = len(model.features) if frozen else unfreeze_from
    for index, stage in enumerate(model.features):
        enabled = index >= frozen_until
        stage.train(enabled)
        stage.requires_grad_(enabled)
    if hasattr(model, "head"):
        model.norm.requires_grad_(not frozen)
    classifier(model).requires_grad_(True)


def weighted_macro(target, probabilities):
    pred = np.asarray(probabilities).argmax(axis=1)
    return {
        "weighted_f1": float(f1_score(target, pred, labels=CLASSES, average="weighted", zero_division=0)),
        "macro_f1": float(f1_score(target, pred, labels=CLASSES, average="macro", zero_division=0)),
        "accuracy": float(np.mean(pred == target)),
    }


def train_epoch(model, loader, optimizer, loss_fn, device, scaler, ema=None, mixup_alpha=0.0,
                distill_temperature=1.0, unlabeled_loader=None, pseudo_counter=None):
    sum_loss = 0.0
    correct = 0
    count = 0
    weak_batches = iter(unlabeled_loader) if unlabeled_loader is not None else None
    for images, y, _ in loader:
        images = image_batch(images, device)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        blend = 1.0
        if y.ndim == 1 and mixup_alpha > 0 and random.random() < 0.5:
            blend = float(np.random.beta(mixup_alpha, mixup_alpha))
            permuted = torch.randperm(len(y), device=device)
            images = blend * images + (1 - blend) * images[permuted]
        with amp(device):
            logits = model(images)
            if y.ndim == 1:
                loss = blend * loss_fn(logits, y)
                if blend < 1:
                    loss = loss + (1 - blend) * loss_fn(logits, y[permuted])
                labels = y
            else:
                target = y[:, :len(CLASSES)]
                labels = target.argmax(1)
                real = y[:, -1].bool()
                loss = logits.float().sum() * 0
                if real.any():
                    loss = loss + loss_fn(logits[real], labels[real])
                if (~real).any():
                    log_student = (logits[~real].float() / distill_temperature).log_softmax(1)
                    if distill_temperature == 1:
                        loss = loss - 0.5 * (target[~real] * log_student).sum(1).mean()
                    else:
                        loss = loss + 0.5 * distill_temperature**2 * nn.functional.kl_div(
                            log_student, target[~real], reduction="batchmean")
            if weak_batches is not None:
                extra = next(weak_batches, None)
                if extra is None:
                    weak_batches = iter(unlabeled_loader)
                    extra = next(weak_batches)
                weak = torch.rot90(image_batch(extra[0], device), random.randrange(4), (2, 3))
                if random.random() < .5:
                    weak = weak.flip((3,))
                with torch.no_grad():
                    predicted = model(weak).float().softmax(1)
                    confidence, pseudo = predicted.max(1)
                accepted = confidence >= .95
                strong = weak * random.uniform(.7, 1.3) + random.uniform(-.3, .3)
                if random.random() < .5:
                    strong = nn.functional.avg_pool2d(strong, 3, stride=1, padding=1)
                width = max(1, strong.shape[-1] // 6)
                top, left = (random.randrange(d - width + 1) for d in strong.shape[-2:])
                strong[..., top:top+width,left:left+width] = 0
                if accepted.any():
                    loss = loss + nn.functional.cross_entropy(model(strong[accepted]), pseudo[accepted],
                                                              reduction="sum") / len(weak)
                    if pseudo_counter is not None:
                        pseudo_counter.update((key, label) for key, label, use in
                                              zip(extra[2], pseudo.cpu().tolist(), accepted.cpu().tolist()) if use)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        # When a scaled step is skipped, the trained weights have not changed.
        previous_scale = scaler.get_scale() if ema is not None else None
        scaler.step(optimizer)
        scaler.update()
        if ema is not None and scaler.get_scale() >= previous_scale:
            ema.update_parameters(model)
        n = len(y)
        sum_loss += loss.detach().item() * n
        correct += (logits.detach().argmax(1) == labels).sum().item()
        count += n
    return sum_loss / count, correct / count


@torch.inference_mode()
def predict(model, loader, device, views=IDENTITY, return_identity=False, return_rotate4=False):
    model.eval()
    all_probs, all_identity, all_y, all_ids = [], [], [], []
    all_rotate4 = []
    if return_rotate4 and tuple(views[:4]) != FOUR_VIEWS:
        raise ValueError("Rotation output requires the four rotation views first")
    for batch, (images, y, keys) in enumerate(loader, 1):
        images = image_batch(images, device)
        total = None
        for number, (turn, flip) in enumerate(views, 1):
            if isinstance(turn, float):
                view = rotate_reflected(images, turn)
            else:
                view = torch.rot90(images, turn, (2, 3)).contiguous(memory_format=torch.channels_last) if turn else images
            if flip:
                view = torch.flip(view, (3,))
            with amp(device):
                prob = model(view).float().softmax(1)
            if return_identity and (turn, flip) == (0, False):
                all_identity.append(prob.cpu().numpy())
            total = prob if total is None else total + prob
            if return_rotate4 and number == 4:
                all_rotate4.append((total / 4).cpu().numpy())
        all_probs.append((total / len(views)).cpu().numpy())
        all_y.extend(y.tolist())
        all_ids.extend(keys)
        if batch % 50 == 0 and len(loader) > 50 and loader.dataset.labels is None:
            print(f"Inference batches: {batch}/{len(loader)}", flush=True)
    result = np.concatenate(all_probs), np.array(all_y), all_ids, (
        np.concatenate(all_identity) if all_identity else None
    )
    return (*result, np.concatenate(all_rotate4)) if return_rotate4 else result


def preferred_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def dump_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def save_checkpoint(path, model, cfg, epoch, score):
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    temp = path.with_suffix(".part")
    torch.save({"model": state, "config": asdict(cfg), "epoch": epoch, "weighted_f1": score}, temp)
    temp.replace(path)


def load_checkpoint(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    config = Config(**payload["config"])
    model = make_model(config.backbone, head_width=config.head_width,
                       stochastic_depth_prob=config.stochastic_depth_prob)
    model.load_state_dict(payload["model"])
    model.to(device)
    if device.type in {"cuda", "cpu"}:
        model.to(memory_format=torch.channels_last)
    return model, config


@torch.no_grad()
def capture_features(model, loader, device):
    """Reuse one frozen backbone pass per split for the CPU reference model."""
    model.eval()
    features, targets = [], []
    for step, (images, target, _) in enumerate(loader, 1):
        values = model.features(image_batch(images, device))
        pooled = model.avgpool(values)
        features.append((pooled.flatten(1) if isinstance(model, models.EfficientNet) else pooled).cpu())
        targets.append(target)
        if step % 10 == 0 or step == len(loader):
            print(f"Cached feature batches: {step}/{len(loader)}", flush=True)
    return torch.cat(features), torch.cat(targets)


def fit_cached_head(cfg, model, train_batches, val_batches, out, device, plain_batches=None):
    train_x, train_y = capture_features(model, train_batches, device)
    if plain_batches is not None:
        plain_x, plain_y = capture_features(model, plain_batches, device)
        train_x, train_y = torch.cat((train_x, plain_x)), torch.cat((train_y, plain_y))
    val_x, val_y = capture_features(model, val_batches, device)
    val_x = val_x.to(device)
    batches = DataLoader(TensorDataset(train_x, train_y), batch_size=cfg.batch_size,
                         shuffle=True, generator=torch.Generator().manual_seed(cfg.seed))
    head = model.classifier
    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg.head_lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg.epochs, eta_min=cfg.head_lr * 0.08)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.smoothing)
    history, best, best_epoch = [], -1., 0
    for epoch in range(1, cfg.epochs + 1):
        start = time.monotonic()
        head.train()
        total_loss = 0.
        correct = 0
        for x, y in batches:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = head(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
        head.eval()
        with torch.no_grad():
            pred = head(val_x).softmax(1).cpu().numpy()
        metrics = weighted_macro(val_y.numpy(), pred)
        row = dict(epoch=epoch, frozen=True, train_loss=total_loss / len(train_y),
                   train_accuracy=correct / len(train_y), backbone_lr=0.0,
                   head_lr=scheduler.get_last_lr()[0], seconds=round(time.monotonic() - start, 2), **metrics)
        history.append(row)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        print(f"{cfg.name} epoch={epoch:02d} weighted_f1={metrics['weighted_f1']:.5f} "
              f"macro_f1={metrics['macro_f1']:.5f}", flush=True)
        if metrics["weighted_f1"] > best:
            best, best_epoch = metrics["weighted_f1"], epoch
            save_checkpoint(out / "best.pt", model, cfg, epoch, best)
        scheduler.step()
    return history, best_epoch


def train_one(cfg, train_frame, train_images, val_frame, val_images, out, device, workers, weight_root,
              initial_checkpoint=None, report_dihedral=False, train_targets=None, unlabeled=None):
    out.mkdir(parents=True, exist_ok=True)
    dump_json(out / "config.json", asdict(cfg))
    seed_process(cfg.seed)
    model = make_model(cfg.backbone, cfg.pretrained, weight_root, cfg.head_width,
                       cfg.stochastic_depth_prob).to(device)
    if initial_checkpoint is not None:
        payload = torch.load(initial_checkpoint, map_location="cpu", weights_only=True)
        if payload["config"]["backbone"] != cfg.backbone:
            raise ValueError("Initial checkpoint uses another backbone")
        model.load_state_dict(payload["model"])
        dump_json(out / "initialization.json", {
            "run": payload["config"]["name"], "epoch": payload["epoch"],
            "source_weighted_f1": payload["weighted_f1"],
        })
    if device.type in {"cuda", "cpu"}:
        model.to(memory_format=torch.channels_last)
    train_set = GalaxyDataset(train_frame.id, cfg.image_size, images=train_images,
                              labels=train_frame.label.to_numpy() if train_targets is None else train_targets,
                              augment=cfg.augment,
                              stronger_photometric=cfg.stronger_photometric,
                              continuous_rotation=cfg.continuous_rotation, crop_size=cfg.crop_size)
    train_batches = make_loader(train_set, cfg.batch_size, device, workers, cfg.seed, shuffle=True)
    val_batches = None
    if val_frame is not None:
        val_set = GalaxyDataset(val_frame.id, cfg.image_size, images=val_images,
                                labels=val_frame.label.to_numpy(), crop_size=cfg.crop_size)
        val_batches = make_loader(val_set, cfg.batch_size, device, workers, cfg.seed)
    if cfg.cache_features:
        if val_batches is None:
            raise ValueError("Cached head training requires validation")
        plain_batches = None
        if cfg.augment:
            plain_set = GalaxyDataset(train_frame.id, cfg.image_size, images=train_images,
                                      labels=train_frame.label.to_numpy(), crop_size=cfg.crop_size)
            plain_batches = make_loader(plain_set, cfg.batch_size, device, workers, cfg.seed)
        history, best_epoch = fit_cached_head(cfg, model, train_batches, val_batches, out, device, plain_batches)
        del plain_batches
    else:
        unlabeled_loader = (make_loader(unlabeled, 3 * cfg.batch_size, device, workers, cfg.seed + 1, shuffle=True)
                            if unlabeled is not None else None)
        history, best_epoch = fit_full_model(cfg, model, train_batches, val_batches, out, device, unlabeled_loader)
    del model, train_batches
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if val_batches is None:
        summary = {"name": cfg.name, "best_epoch": None, "epochs_run": len(history),
                   "training_seconds": round(sum(row["seconds"] for row in history), 2)}
        dump_json(out / "summary.json", summary)
        return summary
    model, _ = load_checkpoint(out / "best.pt", device)
    view_name = "dihedral8" if report_dihedral else "rotate4"
    views, target, keys, plain = predict(model, val_batches, device, VIEW_MODES[view_name],
                                         return_identity=True)
    for kind, values in (("identity", plain), (view_name, views)):
        scores = pd.DataFrame(values, columns=[f"p{i}" for i in CLASSES])
        scores.insert(0, "label", target)
        scores.insert(0, "id", keys)
        scores.to_csv(out / f"validation_{kind}.csv", index=False)
        if report_dihedral:
            pred = values.argmax(1)
            matrix = confusion_matrix(target, pred, labels=CLASSES)
            pd.DataFrame(matrix, index=CLASSES, columns=CLASSES).to_csv(out / f"confusion_{kind}.csv")
            pd.DataFrame({"label": CLASSES, "support": matrix.sum(1),
                          "f1": f1_score(target, pred, labels=CLASSES, average=None,
                                         zero_division=0)}).to_csv(out / f"per_class_{kind}.csv", index=False)
    summary = {"name": cfg.name, "best_epoch": best_epoch, "epochs_run": len(history),
               "identity": weighted_macro(target, plain), view_name: weighted_macro(target, views),
               "training_seconds": round(sum(row["seconds"] for row in history), 2)}
    dump_json(out / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    return summary


def training_groups(model, cfg):
    head_params = list(classifier(model).parameters())
    head_ids = {id(p) for p in head_params}
    head = {"params": head_params, "base_lr": cfg.head_lr, "head": True}
    if cfg.layer_lr_decay == 1.0:
        return [{"params": [p for p in model.parameters() if id(p) not in head_ids],
                 "base_lr": cfg.backbone_lr, "head": False}, head]
    if not cfg.backbone.startswith("convnext") or not 0 < cfg.layer_lr_decay < 1:
        raise ValueError("Layer-wise decay requires a ConvNeXt backbone and a factor in (0, 1)")
    groups = []
    final_stage = (len(model.features) - 1) // 2
    for index, module in enumerate(model.features):
        exponent = final_stage - index // 2
        groups.append({"params": list(module.parameters()),
                       "base_lr": cfg.backbone_lr * cfg.layer_lr_decay ** exponent,
                       "head": False})
    groups.append(head)
    assert {id(p) for g in groups for p in g["params"]} == {id(p) for p in model.parameters()}
    return groups


class MixedGeneralizedCrossEntropy(nn.Module):
    """Blend the original smoothed loss with bounded generalized cross-entropy."""
    def __init__(self, q, smoothing):
        super().__init__()
        if not 0 < q <= 1:
            raise ValueError("Generalized cross-entropy requires 0 < q <= 1")
        self.q = q
        self.cross_entropy = nn.CrossEntropyLoss(label_smoothing=smoothing)

    def forward(self, logits, labels):
        logits = logits.float()
        log_p = logits.log_softmax(dim=1).gather(1, labels[:, None])
        generalized = -torch.expm1(self.q * log_p).mean() / self.q
        return 0.5 * (self.cross_entropy(logits, labels) + generalized)


def fit_full_model(cfg, model, train_batches, val_batches, out, device, unlabeled_loader=None):
    optimizer = torch.optim.AdamW(training_groups(model, cfg), lr=cfg.head_lr,
                                  weight_decay=cfg.weight_decay)
    ema = None if cfg.ema_decay is None else AveragedModel(
        model, multi_avg_fn=get_ema_multi_avg_fn(cfg.ema_decay), use_buffers=True)
    loss = (nn.CrossEntropyLoss(label_smoothing=cfg.smoothing) if cfg.robust_loss_q is None
            else MixedGeneralizedCrossEntropy(cfg.robust_loss_q, cfg.smoothing))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history, best, best_epoch = [], -1.0, 0
    accepted_labels = {} if unlabeled_loader is not None else None
    for epoch in range(1, cfg.epochs + 1):
        start = time.monotonic()
        frozen = epoch <= cfg.frozen_epochs
        stage_train(model, frozen, cfg.unfreeze_from)
        if frozen:
            factor = 1.0 if cfg.frozen_epochs <= 2 else 0.20 + 0.80 * (1 + math.cos(math.pi * (epoch - 1) / cfg.frozen_epochs)) / 2
        else:
            progress = (epoch - cfg.frozen_epochs - 1) / max(1, cfg.epochs - cfg.frozen_epochs - 1)
            factor = 0.08 + 0.92 * (1 + math.cos(math.pi * progress)) / 2
        for group in optimizer.param_groups:
            group["lr"] = 0.0 if frozen and not group["head"] else group["base_lr"] * factor
        train_loss, train_acc = train_epoch(model, train_batches, optimizer, loss, device, scaler, ema,
                                             mixup_alpha=cfg.mixup_alpha,
                                             distill_temperature=cfg.distill_temperature,
                                             unlabeled_loader=unlabeled_loader, pseudo_counter=accepted_labels)
        eval_model = model if ema is None else ema.module
        metrics = {}
        if val_batches is not None:
            pred, target, _, _ = predict(eval_model, val_batches, device)
            metrics = weighted_macro(target, pred)
        row = dict(epoch=epoch, frozen=frozen, train_loss=train_loss, train_accuracy=train_acc,
                   backbone_lr=0.0 if frozen else cfg.backbone_lr * factor, head_lr=cfg.head_lr * factor,
                   seconds=round(time.monotonic() - start, 2), **metrics)
        history.append(row)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        if val_batches is None:
            print(f"{cfg.name} epoch={epoch:02d} train_loss={train_loss:.4f} seconds={row['seconds']:.1f}", flush=True)
            if epoch == cfg.epochs:
                save_checkpoint(out / "best.pt", eval_model, cfg, epoch, None)
            continue
        print(f"{cfg.name} epoch={epoch:02d} train_loss={train_loss:.4f} "
              f"weighted_f1={metrics['weighted_f1']:.5f} macro_f1={metrics['macro_f1']:.5f} "
              f"seconds={row['seconds']:.1f}", flush=True)
        if metrics["weighted_f1"] > best:
            best, best_epoch = metrics["weighted_f1"], epoch
            save_checkpoint(out / "best.pt", eval_model, cfg, epoch, best)
            if accepted_labels is not None:
                dump_json(out / "pseudo_counts.json",
                          {"per_class": np.bincount(np.array(list(accepted_labels.values()), dtype=int), minlength=10).tolist(),
                           "threshold": 0.95, "type": "distinct accepted IDs through selected epoch"})
        if not frozen and epoch - max(best_epoch, cfg.frozen_epochs) >= cfg.patience:
            break

    return history, best_epoch


# %% Selection, figures and end-to-end entry points
def choose_model(runs_dir, summaries, out):
    candidates = []
    probs = {}
    ids, target = None, None
    for summary in summaries:
        name = summary["name"]
        for view in ("identity", "rotate4"):
            frame = pd.read_csv(runs_dir / name / f"validation_{view}.csv")
            if ids is None:
                ids, target = frame.id.to_numpy(), frame.label.to_numpy()
            if not np.array_equal(frame.id, ids) or not np.array_equal(frame.label, target):
                raise ValueError("Validation runs disagree on the validation split or ID order")
            key = (name, view)
            probs[key] = frame[[f"p{i}" for i in CLASSES]].to_numpy()
            candidates.append({"members": [[name, view]], **weighted_macro(target, probs[key])})
    architectures = {
        run["name"]: json.loads((runs_dir / run["name"] / "config.json").read_text())["backbone"]
        for run in summaries
    }
    best_by_model = {}
    for entry in sorted(candidates, key=lambda x: x["weighted_f1"], reverse=True):
        name, view = entry["members"][0]
        best_by_model.setdefault(architectures[name], [name, view])
    if len(best_by_model) >= 2:
        members = list(best_by_model.values())
        avg = np.mean([probs[tuple(member)] for member in members], axis=0)
        candidates.append({"members": members, **weighted_macro(target, avg)})
    single = max((c for c in candidates if len(c["members"]) == 1), key=lambda c: c["weighted_f1"])
    winner = max(candidates, key=lambda c: c["weighted_f1"])
    if len(winner["members"]) > 1 and winner["weighted_f1"] - single["weighted_f1"] < 0.002:
        winner = single
    dump_json(out / "selection.json", {"winner": winner, "candidates": candidates})
    pred = np.mean([probs[tuple(member)] for member in winner["members"]], axis=0).argmax(1)
    pd.DataFrame({"id": ids, "label": target, "prediction": pred}).to_csv(
        out / "selected_validation.csv", index=False
    )
    matrix = confusion_matrix(target, pred, labels=CLASSES)
    pd.DataFrame(matrix, index=CLASSES, columns=CLASSES).to_csv(out / "confusion_matrix.csv")
    pd.DataFrame({
        "label": CLASSES, "support": matrix.sum(axis=1),
        "f1": f1_score(target, pred, labels=CLASSES, average=None, zero_division=0),
    }).to_csv(out / "per_class.csv", index=False)
    return winner


def plot_results(output, summaries):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    for summary in summaries:
        name = summary["name"]
        df = pd.read_csv(output / "runs" / name / "history.csv")
        label = name.split("_", 1)[0].upper()
        axes[0].plot(df.epoch, df.train_loss, label=label)
        axes[1].plot(df.epoch, df.weighted_f1, label=label)
    axes[0].set(ylabel="Cross-entropy", xlabel="Epoch", title="Training loss")
    axes[1].set(ylabel="Weighted F1", xlabel="Epoch", title="Validation performance")
    axes[1].legend(fontsize=8)
    fig.savefig(output / "learning_curves.png", dpi=170)
    plt.show()
    plt.close(fig)

    matrix = pd.read_csv(output / "confusion_matrix.csv", index_col=0).to_numpy()
    row_counts = matrix.sum(axis=1, keepdims=True)
    values = np.divide(matrix, row_counts, out=np.zeros_like(matrix, dtype=float), where=row_counts != 0)
    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    img = ax.imshow(values, cmap="Blues", vmin=0, vmax=1)
    ax.set(xticks=CLASSES, yticks=CLASSES, xlabel="Predicted class", ylabel="True class",
           title="Validation confusion by true class")
    fig.colorbar(img, ax=ax, label="Fraction")
    fig.savefig(output / "confusion_matrix.png", dpi=170)
    plt.show()
    plt.close(fig)


def combine_benchmarks(sources, output):
    """Re-score compatible saved predictions without retraining or copying checkpoints."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    runs = output / "runs"
    runs.mkdir()
    summaries = []
    reference_split = None
    for source in map(Path, sources):
        split = pd.read_csv(source / "split.csv")
        if reference_split is None:
            reference_split = split
            shutil.copyfile(source / "dataset_audit.json", output / "dataset_audit.json")
            shutil.copyfile(source / "split.csv", output / "split.csv")
        elif not reference_split.equals(split):
            raise ValueError(f"Run split differs from the reference: {source}")
        for summary in json.loads((source / "experiment_summary.json").read_text()):
            name = summary["name"]
            existing = runs / name
            run = source / "runs" / name
            if existing.exists():
                if (existing / "summary.json").read_bytes() != (run / "summary.json").read_bytes():
                    raise ValueError(f"Conflicting results for {name}")
                continue
            existing.symlink_to(run.resolve(), target_is_directory=True)
            summaries.append(summary)
    if not summaries:
        raise ValueError("No completed benchmark results to compare")
    summaries.sort(key=lambda row: row["name"])
    winner = choose_model(runs, summaries, output)
    dump_json(output / "experiment_summary.json", summaries)
    plot_results(output, summaries)
    return winner


def run_benchmark(root, output, configs=BENCHMARK, fold=0, workers=4, weight_root=None, device=None,
                  reference_dir=None, warm_start=None):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "selection.json").exists():
        raise FileExistsError(f"Use a new output directory instead of overwriting {output}")
    device = preferred_device() if device is None else torch.device(device)
    if device.type == "cpu":
        torch.set_num_threads(min(6, os.cpu_count() or 1))
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
    print(f"torch={torch.__version__} torchvision={torchvision.__version__} device={gpu}", flush=True)
    frame = read_metadata(root)
    images, groups = load_training_images(root, frame)
    labels = frame.label.to_numpy()
    train_idx, val_idx = grouped_split(labels, groups, fold=fold)
    train_frame, val_frame = frame.iloc[train_idx], frame.iloc[val_idx]
    train_images, val_images = images[train_idx], images[val_idx]
    del images
    parts = np.full(len(frame), "train", dtype=object)
    parts[val_idx] = "validation"
    frame.assign(split=parts, group=groups).to_csv(output / "split.csv", index=False)
    distinct = frame.assign(group=groups).groupby("group")["label"].nunique()
    audit = {"training_rows": len(frame), "split_seed": 2627, "fold": fold,
             "fit_rows": len(train_frame), "validation_rows": len(val_frame),
             "duplicate_rows_beyond_first": int(len(groups) - len(distinct)),
             "conflicting_label_groups": int((distinct > 1).sum()),
             "fit_class_counts": train_frame.label.value_counts().sort_index().to_dict(),
             "validation_class_counts": val_frame.label.value_counts().sort_index().to_dict(),
             "device": gpu, "torch": str(torch.__version__), "torchvision": str(torchvision.__version__)}
    dump_json(output / "dataset_audit.json", audit)
    print(json.dumps(audit), flush=True)

    runs_dir = output / "runs"
    summaries = []
    initial = None
    if warm_start is not None:
        source_dir, source_run = warm_start
        source_dir = Path(source_dir)
        warm_split = pd.read_csv(source_dir / "split.csv")
        if not warm_split.equals(pd.read_csv(output / "split.csv")):
            raise ValueError("Warm start was trained on a different split")
        initial = source_dir / "runs" / source_run / "best.pt"
    if reference_dir is not None:
        reference_dir = Path(reference_dir)
        reference_split = pd.read_csv(reference_dir / "split.csv")
        current_split = pd.read_csv(output / "split.csv")
        if not reference_split.equals(current_split):
            raise ValueError("Reference checkpoint was measured on a different validation split")
        for summary in json.loads((reference_dir / "experiment_summary.json").read_text()):
            name = summary["name"]
            shutil.copytree(reference_dir / "runs" / name, runs_dir / name, dirs_exist_ok=True)
            summaries.append(summary)
    for cfg in configs:
        summaries.append(train_one(cfg, train_frame, train_images, val_frame, val_images,
                                   runs_dir / cfg.name, device, workers, weight_root, initial))
    winner = choose_model(runs_dir, summaries, output)
    dump_json(output / "experiment_summary.json", summaries)
    print("Selected validation configuration:", json.dumps(winner), flush=True)
    plot_results(output, summaries)
    return winner


def validate_submission(path, sample, exact_count=14736, *, include_label_counts=True):
    pred = pd.read_csv(path, dtype={"id": str})
    if list(pred.columns) != ["id", "label"] or len(pred) != exact_count or len(pred) != len(sample):
        raise ValueError("Submission has incorrect column names or row count")
    if not pred.id.is_unique or not pred.id.equals(sample.id) or pred.isna().any().any():
        raise ValueError("Submission IDs or missing values fail validation")
    if not pd.api.types.is_integer_dtype(pred.label) or not pred.label.isin(CLASSES).all():
        raise ValueError("Submission labels must be integers from 0 to 9")
    manifest = {"rows": len(pred), "columns": list(pred.columns),
                "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}
    if include_label_counts:
        manifest["label_counts"] = pred.label.value_counts().sort_index().to_dict()
    return manifest


def run_inference(root, experiment_dir, output, workers=4, exact_count=14736, device=None,
                  cache_test=False, include_label_counts=True):
    root, experiment_dir, output = Path(root), Path(experiment_dir), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    device = preferred_device() if device is None else torch.device(device)
    _, sample = read_metadata(root, include_test=True)
    selection = json.loads((experiment_dir / "selection.json").read_text())["winner"]
    images = None
    if cache_test and len(selection["members"]) > 1:
        print(f"Decoding {len(sample)} test images once for all models", flush=True)
        images = load_images(root / "test", sample.id, threads=12)
    probabilities = []
    for name, view in selection["members"]:
        model, cfg = load_checkpoint(experiment_dir / "runs" / name / "best.pt", device)
        dataset = GalaxyDataset(sample.id, cfg.image_size, directory=root / "test", images=images,
                                crop_size=cfg.crop_size)
        batches = make_loader(dataset, cfg.batch_size, device, workers, cfg.seed)
        prob, _, ids, _ = predict(model, batches, device, VIEW_MODES[view])
        if list(sample.id) != ids or not np.isfinite(prob).all():
            raise ValueError("Inference IDs or probabilities fail validation")
        probabilities.append(prob)
        print(f"Inferred {len(ids)} images with {name}/{view}", flush=True)
        del model, batches
        if device.type == "cuda":
            torch.cuda.empty_cache()
    weights = selection.get("weights")
    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (len(probabilities),) or not np.isfinite(weights).all() or (
            weights < 0
        ).any() or weights.sum() <= 0:
            raise ValueError("Invalid ensemble weights")
    values = np.average(probabilities, axis=0, weights=weights)
    offsets = selection.get("log_probability_offsets")
    if offsets is None:
        labels = values.argmax(1)
    else:
        offsets = np.asarray(offsets, dtype=float)
        if offsets.shape != (len(CLASSES),) or not np.isfinite(offsets).all():
            raise ValueError("Invalid calibration offsets")
        labels = (np.log(values.clip(min=1e-9)) + offsets).argmax(1)
    predictions = pd.DataFrame({"id": sample.id, "label": labels})
    final = output / "submission.csv"
    temp = output / "submission.part.csv"
    predictions.to_csv(temp, index=False)
    verified = validate_submission(temp, sample, exact_count=exact_count,
                                   include_label_counts=include_label_counts)
    temp.replace(final)
    dump_json(output / "submission_validation.json", {"selection": selection, **verified})
    print("Submission validated:", json.dumps(verified), flush=True)
    return final
