ARCHIVE_SHA='e3d25fb1aff5a495108fe5d52e23ec312c6aafbc6164c555a60ae0b5ed2620e5'



import os
import torch
from pathlib import Path
from zipfile import ZipFile

assert torch.cuda.is_available(), "A CUDA GPU runtime is required."
gpu = torch.cuda.get_device_properties(0)
assert gpu.total_memory >= 15_000_000_000, "The GPU needs at least 15 GB of memory."
print(f"CUDA device {gpu.name}, {gpu.total_memory / 1e9:.2f} GB", flush=True)
data_root = Path("/content/an2dl/input")
assets = Path("/content/an2dl/assets")
data_root.mkdir(parents=True, exist_ok=True)
archive = assets / "an2dl2627.zip"
bundle = data_root / "investment_teacher_bundle.npz"
assert archive.is_file() and bundle.is_file(), "Place the verified competition ZIP and teacher bundle on this private runtime."

def archive_sha(path):
    import hashlib
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

assert archive_sha(archive) == ARCHIVE_SHA, "The competition archive differs from the verified local copy."
with ZipFile(archive) as z:
    members = [Path(name) for name in z.namelist()]
    assert all(not p.is_absolute() and ".." not in p.parts for p in members)
    z.extractall(data_root)
os.environ["AN2DL_INPUT_ROOT"] = str(data_root)
os.environ["AN2DL_OUTPUT_ROOT"] = "/content/an2dl/results"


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


MODE='single'
SPEC={'model': 'convnextv2_base.fcmae_ft_in22k_in1k_384', 'size': 384, 'batch': 8, 'revision': 'bea9dc139d5981aff6ce4d6d9690086e45ad8b56', 'weight_sha': '972bcbb8d9965eca7a2f72d9592f54dfc890f9e6aef920cea4269963f46f2f42', 'lr': 0.0001, 'head_lr': 0.001, 'drop_path': 0.1, 'transformer': False, 'layer_decay': 1.0, 'weight_decay': 0.05}
TEACHERS={'an2dl-h1-r4-cv-f0': {'exp': 'H1', 'fold': 0, 'test_sha': '802c014888131b782af75e3bd645af2769ed52b859646218ad6e295b15f220a4'}, 'an2dl-h1-r4-cv-f1': {'exp': 'H1', 'fold': 1, 'test_sha': '4442256fbe37c0b3b909bfc40ec577c8b453910f5ed496d35720d2fe4b60b491'}, 'an2dl-h1-r4-cv-f2': {'exp': 'H1', 'fold': 2, 'test_sha': '673ce24f298131a6b52d7ce46c429e1c0978ab87d486fb7ec56d5aa7e1327adb'}, 'an2dl-h1-r4-cv-f3': {'exp': 'H1', 'fold': 3, 'test_sha': '4dd65f9b30f2c2a1f2d7f58ab94a144782e313d645d56f6adfd1f5ceeb6772ac'}, 'an2dl-h1-r4-cv-f4': {'exp': 'H1', 'fold': 4, 'test_sha': '330b4914f9949febaad806f772f7fb6d5b8c1dfeecb5890152596ce7019365ca'}, 'an2dl-h2-r4-cv-f0': {'exp': 'H2', 'fold': 0, 'test_sha': 'c08073845ebdca05f2013aa5cc94c6ddc98201c822b361708ad25370007789a6'}, 'an2dl-h2-r4-cv-f2': {'exp': 'H2', 'fold': 2, 'test_sha': 'e509b01395df30dacf25372352bb0c6ab0f8acc81cb7b7011c8a66d4b256c429'}}
PLAN_SHA='5aca09b9aa3fa54576c9073095751580f059a08e8139a8d7fd3e121bfea693be'
PORTABLE_SHA='47f13e4566fdb756a7e278a76d04121f65f8b37271869c3cbf286eea25e51be5'
WORKER_SOURCE='# %% Imports and experiment settings\nfrom dataclasses import asdict, dataclass, replace\nfrom pathlib import Path\nfrom concurrent.futures import ThreadPoolExecutor\nfrom contextlib import nullcontext\nimport gc\nimport hashlib\nimport json\nimport math\nimport os\nimport random\nimport shutil\nimport time\n\nimport matplotlib.pyplot as plt\nimport numpy as np\nimport pandas as pd\nfrom PIL import Image\nfrom sklearn.metrics import confusion_matrix, f1_score\nfrom sklearn.model_selection import StratifiedGroupKFold\nimport torch\nfrom torch import nn\nfrom torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn\nfrom torch.utils.data import DataLoader, Dataset, TensorDataset\nimport torchvision\nfrom torchvision import models, transforms\nfrom torchvision.transforms import InterpolationMode, functional as TF\n\nCLASSES = tuple(range(10))\nMEAN = (0.485, 0.456, 0.406)\nSTD = (0.229, 0.224, 0.225)\nFOUR_VIEWS = ((0, False), (1, False), (2, False), (3, False))\nIDENTITY = FOUR_VIEWS[:1]\nDIHEDRAL8 = FOUR_VIEWS + tuple((turn, True) for turn in range(4))\nVIEW_MODES = {"identity": IDENTITY, "rotate4": FOUR_VIEWS, "dihedral8": DIHEDRAL8}\n\n\n@dataclass(frozen=True)\nclass Config:\n    name: str\n    backbone: str\n    pretrained: bool\n    epochs: int\n    frozen_epochs: int = 0\n    image_size: int = 224\n    batch_size: int = 48\n    backbone_lr: float = 2e-4\n    head_lr: float = 8e-4\n    weight_decay: float = 0.02\n    smoothing: float = 0.05\n    augment: bool = True\n    cache_features: bool = False\n    patience: int = 5\n    seed: int = 2627\n    unfreeze_from: int = 0\n    head_width: int = 0\n    stronger_photometric: bool = False\n    continuous_rotation: bool = False\n    crop_size: int | None = None\n    ema_decay: float | None = None\n    layer_lr_decay: float = 1.0\n    robust_loss_q: float | None = None\n    mixup_alpha: float = 0.0\n    distill_temperature: float = 1.0\n    stochastic_depth_prob: float | None = None\n\n\nBENCHMARK = (\n    Config("e01_effnet_frozen", "efficientnet_b2", True, 6, frozen_epochs=6),\n    Config("e02_effnet_full", "efficientnet_b2", True, 18, frozen_epochs=2),\n    Config("e03_convnext_full", "convnext_tiny", True, 16, frozen_epochs=1, batch_size=32),\n    Config("e04_effnet_partial", "efficientnet_b2", True, 12, frozen_epochs=1, unfreeze_from=6),\n)\nCPU_BASELINE = (\n    Config("e00_effnet_cached", "efficientnet_b2", True, 24, frozen_epochs=24,\n           image_size=160, batch_size=64, head_lr=0.002, augment=False, cache_features=True),\n)\nCPU_STUDY = (\n    Config("e05_effnet_augmented", "efficientnet_b2", True, 24, frozen_epochs=24,\n           image_size=160, batch_size=64, head_lr=0.001, cache_features=True, head_width=256),\n    Config("e06_convnext_cached", "convnext_tiny", True, 24, frozen_epochs=24,\n           image_size=160, batch_size=48, head_lr=0.002, augment=False, cache_features=True),\n)\nGPU_SHIFT = (replace(BENCHMARK[1], name="e07_effnet_photometric", stronger_photometric=True),)\nGPU_NATIVE = (\n    Config("e08_convnext_native", "convnext_tiny", False, 7, image_size=256,\n           batch_size=24, backbone_lr=4e-5, head_lr=1.2e-4, patience=4, seed=4817),\n)\nGPU_SWIN = (\n    Config("e09_swin_full", "swin_t", True, 13, frozen_epochs=1,\n           batch_size=24, backbone_lr=1e-4, head_lr=5e-4, seed=4817),\n)\nWEIGHTS = {\n    "efficientnet_b2": (models.efficientnet_b2, models.EfficientNet_B2_Weights.IMAGENET1K_V1),\n    "convnext_tiny": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1),\n    "convnext_small": (models.convnext_small, models.ConvNeXt_Small_Weights.IMAGENET1K_V1),\n    "swin_t": (models.swin_t, models.Swin_T_Weights.IMAGENET1K_V1),\n}\nWEIGHT_SHA256 = {\n    "convnext_small-0c510722.pth":\n        "0c510722adfd92966a2bd72b92f785ca05966bbac03cafe2f7a90b1f54bfab9a",\n}\n\n\n# %% Dataset audit, grouped validation and augmentation\ndef find_data_root(base="/kaggle/input"):\n    """Find the competition input inside Kaggle or accept the extracted local root."""\n    base = Path(base)\n    candidates = [base, *[p.parent for p in sorted(base.rglob("train.csv"))]]\n    for root in candidates:\n        if (\n            (root / "train.csv").is_file() and (root / "sample_submission.csv").is_file()\n            and (root / "train").is_dir() and (root / "test").is_dir()\n        ):\n            return root\n    raise FileNotFoundError(f"No competition data directory under {base}")\n\n\ndef read_metadata(root, include_test=False):\n    train = pd.read_csv(root / "train.csv", dtype={"id": str})\n    if list(train.columns) != ["id", "label"] or train.isna().any().any():\n        raise ValueError("Invalid train.csv schema or missing values")\n    if train["id"].duplicated().any() or set(train["label"]) != set(CLASSES):\n        raise ValueError("Expected unique training IDs and labels 0 through 9")\n    if not include_test:\n        return train\n\n    sample = pd.read_csv(root / "sample_submission.csv", dtype={"id": str})\n    if list(sample.columns) != ["id", "label"] or sample["id"].isna().any() or not sample["id"].is_unique:\n        raise ValueError("Invalid sample submission")\n    if set(train["id"]) & set(sample["id"]):\n        raise ValueError("Training and test identifiers overlap")\n    return train, sample\n\n\ndef read_rgb(path):\n    with Image.open(path) as image:\n        rgb = np.asarray(image.convert("RGB"))\n        if rgb.shape != (256, 256, 3):\n            raise ValueError(f"Unexpected input image dimensions for {path}")\n        return rgb\n\n\ndef load_images(directory, ids, threads=8):\n    """Decode an image set once into a compact, ordered RGB array."""\n    paths = [directory / f"{key}.png" for key in ids]\n    pixels = np.empty((len(paths), 256, 256, 3), dtype=np.uint8)\n    with ThreadPoolExecutor(max_workers=threads) as pool:\n        # Bounded batches keep queued decoded arrays small.\n        for start in range(0, len(paths), 64):\n            for index, rgb in enumerate(pool.map(read_rgb, paths[start:start + 64]), start):\n                pixels[index] = rgb\n    return pixels\n\n\ndef load_training_images(root, train, threads=8):\n    """Decode each training image once and group exact duplicate pixels."""\n    pixels = load_images(root / "train", train["id"], threads)\n    groups = np.array([hashlib.blake2b(rgb, digest_size=16).hexdigest() for rgb in pixels])\n    return pixels, groups\n\n\ndef grouped_split(labels, groups, fold=0, seed=2627):\n    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)\n    train_idx, val_idx = list(splitter.split(np.zeros(len(labels)), labels, groups))[fold]\n    if set(groups[train_idx]) & set(groups[val_idx]):\n        raise RuntimeError("A duplicate group appears in both partitions")\n    if set(labels[train_idx]) != set(CLASSES) or set(labels[val_idx]) != set(CLASSES):\n        raise ValueError("Both partitions must cover all ten classes")\n    return train_idx, val_idx\n\n\ndef select_hard_pseudo(probabilities, labels, threshold=.90, size_ratio=0.0, prior_multiplier=1.5):\n    """Return confident indices subject to class quotas on the final selected size."""\n    if not 0 < threshold <= 1 or size_ratio < 0 or prior_multiplier < 1:\n        raise ValueError("Invalid pseudo-label thresholds or quotas")\n    predicted = probabilities.argmax(1)\n    confidence = probabilities.max(1)\n    priors = np.bincount(labels, minlength=len(CLASSES)) / len(labels)\n    groups = [np.flatnonzero((predicted == k) & (confidence >= threshold)) for k in CLASSES]\n    size = sum(map(len, groups))\n    if size_ratio:\n        size = min(size, int(size_ratio * len(labels)))\n    while size > 0:\n        quotas = size * prior_multiplier * priors\n        caps = np.floor(quotas).astype(int)\n        if prior_multiplier == 1:\n            order = np.argsort(-(quotas - caps), kind="stable")\n            caps[order[:size - caps.sum()]] += 1\n        feasible = sum(min(len(group), cap) for group, cap in zip(groups, caps))\n        if feasible >= size:\n            accepted = np.concatenate([\n                group[np.argsort(-confidence[group], kind="stable")[:cap]]\n                for group, cap in zip(groups, caps)\n            ])\n            return accepted[np.argsort(-confidence[accepted], kind="stable")[:size]]\n        size = feasible\n    return np.empty(0, dtype=int)\n\n\ndef rotate_reflected(image, angle):\n    """Pad far enough that the inverse rotation never samples outside the padded image."""\n    size = min(image.shape[-2:]) if isinstance(image, torch.Tensor) else min(image.size)\n    padding = math.ceil(size * (math.sqrt(2) - 1) / 2) + 2\n    padded = TF.pad(image, padding, padding_mode="reflect")\n    rotated = TF.rotate(padded, angle, interpolation=InterpolationMode.BILINEAR)\n    return TF.center_crop(rotated, [size, size])\n\n\nclass GalaxyDataset(Dataset):\n    def __init__(self, ids, size, *, images=None, directory=None, labels=None, augment=False,\n                 stronger_photometric=False, continuous_rotation=False, crop_size=None):\n        self.ids = list(ids)\n        self.images = images\n        self.directory = directory\n        self.labels = None if labels is None else np.asarray(labels)\n        self.augment = augment\n        self.continuous_rotation = continuous_rotation\n        self.crop_size = crop_size\n        self.gamma_range = (0.62, 1.7) if stronger_photometric else (0.73, 1.38)\n        steps = [transforms.Resize((size, size), interpolation=InterpolationMode.BICUBIC)]\n        if augment:\n            brightness, contrast = (0.43, 0.36) if stronger_photometric else (0.28, 0.24)\n            steps += [\n                transforms.RandomApply([transforms.ColorJitter(brightness=brightness, contrast=contrast,\n                                                               saturation=0.12)], p=0.75),\n                transforms.RandomApply([transforms.GaussianBlur(3, (0.1, 1.1))], p=0.12),\n            ]\n        self.transform = transforms.Compose(steps + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])\n\n    def __len__(self):\n        return len(self.ids)\n\n    def __getitem__(self, index):\n        key = self.ids[index]\n        rgb = self.images[index] if self.images is not None else read_rgb(self.directory / f"{key}.png")\n        image = Image.fromarray(rgb)\n        if self.augment and random.random() < 0.5:\n            image = TF.hflip(image)\n        if self.augment:\n            # Orthogonal rotations preserve pixel geometry and avoid resampling.\n            if self.continuous_rotation:\n                image = rotate_reflected(image, random.uniform(0, 360))\n            else:\n                image = TF.rotate(image, 90 * random.randrange(4))\n            if random.random() < 0.4:\n                image = TF.adjust_gamma(image, random.uniform(*self.gamma_range))\n        if self.crop_size is not None:\n            image = TF.center_crop(image, [self.crop_size, self.crop_size])\n        target = self.labels[index] if self.labels is not None and self.labels.ndim == 2 else (\n            int(self.labels[index]) if self.labels is not None else -1\n        )\n        return self.transform(image), target, key\n\n\ndef seed_process(seed):\n    random.seed(seed)\n    np.random.seed(seed)\n    torch.manual_seed(seed)\n    torch.backends.cudnn.benchmark = False\n    torch.backends.cudnn.deterministic = True\n    if torch.cuda.is_available():\n        torch.cuda.manual_seed_all(seed)\n\n\ndef seed_worker(worker_id):\n    seed = torch.initial_seed() % (2 ** 32)\n    random.seed(seed)\n    np.random.seed(seed)\n\n\ndef make_loader(dataset, batch_size, device, workers, seed, shuffle=False):\n    return DataLoader(\n        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,\n        pin_memory=device.type == "cuda", persistent_workers=workers > 0,\n        worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(seed),\n    )\n\n\n# %% Backbones, training loop and validation metrics\ndef classifier(model):\n    """Return the trained head across the convolutional and Swin backbones."""\n    return model.head if hasattr(model, "head") else model.classifier\n\n\ndef make_model(backbone, pretrained=False, weight_root=None, head_width=0, stochastic_depth_prob=None):\n    builder, weights = WEIGHTS[backbone]\n    options = {} if stochastic_depth_prob is None else {"stochastic_depth_prob": stochastic_depth_prob}\n    model = builder(weights=weights if pretrained and weight_root is None else None, **options)\n    if pretrained and weight_root is not None:\n        filename = Path(weights.url).name\n        path = Path(weight_root) / filename\n        if not path.is_file():\n            matches = list(Path(weight_root).rglob(filename))\n            if len(matches) != 1:\n                raise FileNotFoundError(f"Expected one mounted official weight file named {filename}")\n            path = matches[0]\n        expected_hash = filename.rsplit("-", 1)[1].split(".")[0]\n        with path.open("rb") as fp:\n            actual_hash = hashlib.file_digest(fp, "sha256").hexdigest()\n        if not actual_hash.startswith(expected_hash):\n            raise ValueError(f"Official weight file checksum mismatch for {filename}")\n        if filename in WEIGHT_SHA256 and actual_hash != WEIGHT_SHA256[filename]:\n            raise ValueError(f"Full SHA-256 mismatch for {filename}")\n        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))\n    head = classifier(model)\n    features = head.in_features if isinstance(head, nn.Linear) else head[-1].in_features\n    if head_width:\n        replacement = nn.Sequential(\n            nn.LayerNorm(features), nn.Linear(features, head_width),\n            nn.GELU(), nn.Dropout(0.20), nn.Linear(head_width, len(CLASSES)),\n        )\n    else:\n        replacement = nn.Linear(features, len(CLASSES))\n    if hasattr(model, "head"):\n        model.head = replacement\n    else:\n        head[-1] = replacement\n    return model\n\n\ndef image_batch(x, device):\n    x = x.to(device, non_blocking=True)\n    return x.contiguous(memory_format=torch.channels_last) if device.type in {"cuda", "cpu"} else x\n\n\ndef amp(device):\n    return torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()\n\n\ndef stage_train(model, frozen, unfreeze_from):\n    model.train()\n    frozen_until = len(model.features) if frozen else unfreeze_from\n    for index, stage in enumerate(model.features):\n        enabled = index >= frozen_until\n        stage.train(enabled)\n        stage.requires_grad_(enabled)\n    if hasattr(model, "head"):\n        model.norm.requires_grad_(not frozen)\n    classifier(model).requires_grad_(True)\n\n\ndef weighted_macro(target, probabilities):\n    pred = np.asarray(probabilities).argmax(axis=1)\n    return {\n        "weighted_f1": float(f1_score(target, pred, labels=CLASSES, average="weighted", zero_division=0)),\n        "macro_f1": float(f1_score(target, pred, labels=CLASSES, average="macro", zero_division=0)),\n        "accuracy": float(np.mean(pred == target)),\n    }\n\n\ndef train_epoch(model, loader, optimizer, loss_fn, device, scaler, ema=None, mixup_alpha=0.0,\n                distill_temperature=1.0, unlabeled_loader=None, pseudo_counter=None):\n    sum_loss = 0.0\n    correct = 0\n    count = 0\n    weak_batches = iter(unlabeled_loader) if unlabeled_loader is not None else None\n    for images, y, _ in loader:\n        images = image_batch(images, device)\n        y = y.to(device, non_blocking=True)\n        optimizer.zero_grad(set_to_none=True)\n        blend = 1.0\n        if y.ndim == 1 and mixup_alpha > 0 and random.random() < 0.5:\n            blend = float(np.random.beta(mixup_alpha, mixup_alpha))\n            permuted = torch.randperm(len(y), device=device)\n            images = blend * images + (1 - blend) * images[permuted]\n        with amp(device):\n            logits = model(images)\n            if y.ndim == 1:\n                loss = blend * loss_fn(logits, y)\n                if blend < 1:\n                    loss = loss + (1 - blend) * loss_fn(logits, y[permuted])\n                labels = y\n            else:\n                target = y[:, :len(CLASSES)]\n                labels = target.argmax(1)\n                real = y[:, -1].bool()\n                loss = logits.float().sum() * 0\n                if real.any():\n                    loss = loss + loss_fn(logits[real], labels[real])\n                if (~real).any():\n                    log_student = (logits[~real].float() / distill_temperature).log_softmax(1)\n                    if distill_temperature == 1:\n                        loss = loss - 0.5 * (target[~real] * log_student).sum(1).mean()\n                    else:\n                        loss = loss + 0.5 * distill_temperature**2 * nn.functional.kl_div(\n                            log_student, target[~real], reduction="batchmean")\n            if weak_batches is not None:\n                extra = next(weak_batches, None)\n                if extra is None:\n                    weak_batches = iter(unlabeled_loader)\n                    extra = next(weak_batches)\n                weak = torch.rot90(image_batch(extra[0], device), random.randrange(4), (2, 3))\n                if random.random() < .5:\n                    weak = weak.flip((3,))\n                with torch.no_grad():\n                    predicted = model(weak).float().softmax(1)\n                    confidence, pseudo = predicted.max(1)\n                accepted = confidence >= .95\n                strong = weak * random.uniform(.7, 1.3) + random.uniform(-.3, .3)\n                if random.random() < .5:\n                    strong = nn.functional.avg_pool2d(strong, 3, stride=1, padding=1)\n                width = max(1, strong.shape[-1] // 6)\n                top, left = (random.randrange(d - width + 1) for d in strong.shape[-2:])\n                strong[..., top:top+width,left:left+width] = 0\n                if accepted.any():\n                    loss = loss + nn.functional.cross_entropy(model(strong[accepted]), pseudo[accepted],\n                                                              reduction="sum") / len(weak)\n                    if pseudo_counter is not None:\n                        pseudo_counter.update((key, label) for key, label, use in\n                                              zip(extra[2], pseudo.cpu().tolist(), accepted.cpu().tolist()) if use)\n        scaler.scale(loss).backward()\n        scaler.unscale_(optimizer)\n        nn.utils.clip_grad_norm_(model.parameters(), 5.0)\n        # When a scaled step is skipped, the trained weights have not changed.\n        previous_scale = scaler.get_scale() if ema is not None else None\n        scaler.step(optimizer)\n        scaler.update()\n        if ema is not None and scaler.get_scale() >= previous_scale:\n            ema.update_parameters(model)\n        n = len(y)\n        sum_loss += loss.detach().item() * n\n        correct += (logits.detach().argmax(1) == labels).sum().item()\n        count += n\n    return sum_loss / count, correct / count\n\n\n@torch.inference_mode()\ndef predict(model, loader, device, views=IDENTITY, return_identity=False, return_rotate4=False):\n    model.eval()\n    all_probs, all_identity, all_y, all_ids = [], [], [], []\n    all_rotate4 = []\n    if return_rotate4 and tuple(views[:4]) != FOUR_VIEWS:\n        raise ValueError("Rotation output requires the four rotation views first")\n    for batch, (images, y, keys) in enumerate(loader, 1):\n        images = image_batch(images, device)\n        total = None\n        for number, (turn, flip) in enumerate(views, 1):\n            if isinstance(turn, float):\n                view = rotate_reflected(images, turn)\n            else:\n                view = torch.rot90(images, turn, (2, 3)).contiguous(memory_format=torch.channels_last) if turn else images\n            if flip:\n                view = torch.flip(view, (3,))\n            with amp(device):\n                prob = model(view).float().softmax(1)\n            if return_identity and (turn, flip) == (0, False):\n                all_identity.append(prob.cpu().numpy())\n            total = prob if total is None else total + prob\n            if return_rotate4 and number == 4:\n                all_rotate4.append((total / 4).cpu().numpy())\n        all_probs.append((total / len(views)).cpu().numpy())\n        all_y.extend(y.tolist())\n        all_ids.extend(keys)\n        if batch % 50 == 0 and len(loader) > 50 and loader.dataset.labels is None:\n            print(f"Inference batches: {batch}/{len(loader)}", flush=True)\n    result = np.concatenate(all_probs), np.array(all_y), all_ids, (\n        np.concatenate(all_identity) if all_identity else None\n    )\n    return (*result, np.concatenate(all_rotate4)) if return_rotate4 else result\n\n\ndef preferred_device():\n    if torch.cuda.is_available():\n        return torch.device("cuda")\n    return torch.device("cpu")\n\n\ndef dump_json(path, data):\n    path.parent.mkdir(parents=True, exist_ok=True)\n    temp = path.with_suffix(path.suffix + ".part")\n    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\\n")\n    temp.replace(path)\n\n\ndef save_checkpoint(path, model, cfg, epoch, score):\n    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}\n    temp = path.with_suffix(".part")\n    torch.save({"model": state, "config": asdict(cfg), "epoch": epoch, "weighted_f1": score}, temp)\n    temp.replace(path)\n\n\ndef load_checkpoint(path, device):\n    payload = torch.load(path, map_location="cpu", weights_only=True)\n    config = Config(**payload["config"])\n    model = make_model(config.backbone, head_width=config.head_width,\n                       stochastic_depth_prob=config.stochastic_depth_prob)\n    model.load_state_dict(payload["model"])\n    model.to(device)\n    if device.type in {"cuda", "cpu"}:\n        model.to(memory_format=torch.channels_last)\n    return model, config\n\n\n@torch.no_grad()\ndef capture_features(model, loader, device):\n    """Reuse one frozen backbone pass per split for the CPU reference model."""\n    model.eval()\n    features, targets = [], []\n    for step, (images, target, _) in enumerate(loader, 1):\n        values = model.features(image_batch(images, device))\n        pooled = model.avgpool(values)\n        features.append((pooled.flatten(1) if isinstance(model, models.EfficientNet) else pooled).cpu())\n        targets.append(target)\n        if step % 10 == 0 or step == len(loader):\n            print(f"Cached feature batches: {step}/{len(loader)}", flush=True)\n    return torch.cat(features), torch.cat(targets)\n\n\ndef fit_cached_head(cfg, model, train_batches, val_batches, out, device, plain_batches=None):\n    train_x, train_y = capture_features(model, train_batches, device)\n    if plain_batches is not None:\n        plain_x, plain_y = capture_features(model, plain_batches, device)\n        train_x, train_y = torch.cat((train_x, plain_x)), torch.cat((train_y, plain_y))\n    val_x, val_y = capture_features(model, val_batches, device)\n    val_x = val_x.to(device)\n    batches = DataLoader(TensorDataset(train_x, train_y), batch_size=cfg.batch_size,\n                         shuffle=True, generator=torch.Generator().manual_seed(cfg.seed))\n    head = model.classifier\n    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg.head_lr, weight_decay=cfg.weight_decay)\n    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg.epochs, eta_min=cfg.head_lr * 0.08)\n    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.smoothing)\n    history, best, best_epoch = [], -1., 0\n    for epoch in range(1, cfg.epochs + 1):\n        start = time.monotonic()\n        head.train()\n        total_loss = 0.\n        correct = 0\n        for x, y in batches:\n            x, y = x.to(device), y.to(device)\n            optimizer.zero_grad(set_to_none=True)\n            logits = head(x)\n            loss = criterion(logits, y)\n            loss.backward()\n            optimizer.step()\n            total_loss += loss.item() * len(y)\n            correct += (logits.argmax(1) == y).sum().item()\n        head.eval()\n        with torch.no_grad():\n            pred = head(val_x).softmax(1).cpu().numpy()\n        metrics = weighted_macro(val_y.numpy(), pred)\n        row = dict(epoch=epoch, frozen=True, train_loss=total_loss / len(train_y),\n                   train_accuracy=correct / len(train_y), backbone_lr=0.0,\n                   head_lr=scheduler.get_last_lr()[0], seconds=round(time.monotonic() - start, 2), **metrics)\n        history.append(row)\n        pd.DataFrame(history).to_csv(out / "history.csv", index=False)\n        print(f"{cfg.name} epoch={epoch:02d} weighted_f1={metrics[\'weighted_f1\']:.5f} "\n              f"macro_f1={metrics[\'macro_f1\']:.5f}", flush=True)\n        if metrics["weighted_f1"] > best:\n            best, best_epoch = metrics["weighted_f1"], epoch\n            save_checkpoint(out / "best.pt", model, cfg, epoch, best)\n        scheduler.step()\n    return history, best_epoch\n\n\ndef train_one(cfg, train_frame, train_images, val_frame, val_images, out, device, workers, weight_root,\n              initial_checkpoint=None, report_dihedral=False, train_targets=None, unlabeled=None):\n    out.mkdir(parents=True, exist_ok=True)\n    dump_json(out / "config.json", asdict(cfg))\n    seed_process(cfg.seed)\n    model = make_model(cfg.backbone, cfg.pretrained, weight_root, cfg.head_width,\n                       cfg.stochastic_depth_prob).to(device)\n    if initial_checkpoint is not None:\n        payload = torch.load(initial_checkpoint, map_location="cpu", weights_only=True)\n        if payload["config"]["backbone"] != cfg.backbone:\n            raise ValueError("Initial checkpoint uses another backbone")\n        model.load_state_dict(payload["model"])\n        dump_json(out / "initialization.json", {\n            "run": payload["config"]["name"], "epoch": payload["epoch"],\n            "source_weighted_f1": payload["weighted_f1"],\n        })\n    if device.type in {"cuda", "cpu"}:\n        model.to(memory_format=torch.channels_last)\n    train_set = GalaxyDataset(train_frame.id, cfg.image_size, images=train_images,\n                              labels=train_frame.label.to_numpy() if train_targets is None else train_targets,\n                              augment=cfg.augment,\n                              stronger_photometric=cfg.stronger_photometric,\n                              continuous_rotation=cfg.continuous_rotation, crop_size=cfg.crop_size)\n    train_batches = make_loader(train_set, cfg.batch_size, device, workers, cfg.seed, shuffle=True)\n    val_batches = None\n    if val_frame is not None:\n        val_set = GalaxyDataset(val_frame.id, cfg.image_size, images=val_images,\n                                labels=val_frame.label.to_numpy(), crop_size=cfg.crop_size)\n        val_batches = make_loader(val_set, cfg.batch_size, device, workers, cfg.seed)\n    if cfg.cache_features:\n        if val_batches is None:\n            raise ValueError("Cached head training requires validation")\n        plain_batches = None\n        if cfg.augment:\n            plain_set = GalaxyDataset(train_frame.id, cfg.image_size, images=train_images,\n                                      labels=train_frame.label.to_numpy(), crop_size=cfg.crop_size)\n            plain_batches = make_loader(plain_set, cfg.batch_size, device, workers, cfg.seed)\n        history, best_epoch = fit_cached_head(cfg, model, train_batches, val_batches, out, device, plain_batches)\n        del plain_batches\n    else:\n        unlabeled_loader = (make_loader(unlabeled, 3 * cfg.batch_size, device, workers, cfg.seed + 1, shuffle=True)\n                            if unlabeled is not None else None)\n        history, best_epoch = fit_full_model(cfg, model, train_batches, val_batches, out, device, unlabeled_loader)\n    del model, train_batches\n    gc.collect()\n    if device.type == "cuda":\n        torch.cuda.empty_cache()\n    if val_batches is None:\n        summary = {"name": cfg.name, "best_epoch": None, "epochs_run": len(history),\n                   "training_seconds": round(sum(row["seconds"] for row in history), 2)}\n        dump_json(out / "summary.json", summary)\n        return summary\n    model, _ = load_checkpoint(out / "best.pt", device)\n    view_name = "dihedral8" if report_dihedral else "rotate4"\n    views, target, keys, plain = predict(model, val_batches, device, VIEW_MODES[view_name],\n                                         return_identity=True)\n    for kind, values in (("identity", plain), (view_name, views)):\n        scores = pd.DataFrame(values, columns=[f"p{i}" for i in CLASSES])\n        scores.insert(0, "label", target)\n        scores.insert(0, "id", keys)\n        scores.to_csv(out / f"validation_{kind}.csv", index=False)\n        if report_dihedral:\n            pred = values.argmax(1)\n            matrix = confusion_matrix(target, pred, labels=CLASSES)\n            pd.DataFrame(matrix, index=CLASSES, columns=CLASSES).to_csv(out / f"confusion_{kind}.csv")\n            pd.DataFrame({"label": CLASSES, "support": matrix.sum(1),\n                          "f1": f1_score(target, pred, labels=CLASSES, average=None,\n                                         zero_division=0)}).to_csv(out / f"per_class_{kind}.csv", index=False)\n    summary = {"name": cfg.name, "best_epoch": best_epoch, "epochs_run": len(history),\n               "identity": weighted_macro(target, plain), view_name: weighted_macro(target, views),\n               "training_seconds": round(sum(row["seconds"] for row in history), 2)}\n    dump_json(out / "summary.json", summary)\n    print(json.dumps(summary), flush=True)\n    return summary\n\n\ndef training_groups(model, cfg):\n    head_params = list(classifier(model).parameters())\n    head_ids = {id(p) for p in head_params}\n    head = {"params": head_params, "base_lr": cfg.head_lr, "head": True}\n    if cfg.layer_lr_decay == 1.0:\n        return [{"params": [p for p in model.parameters() if id(p) not in head_ids],\n                 "base_lr": cfg.backbone_lr, "head": False}, head]\n    if not cfg.backbone.startswith("convnext") or not 0 < cfg.layer_lr_decay < 1:\n        raise ValueError("Layer-wise decay requires a ConvNeXt backbone and a factor in (0, 1)")\n    groups = []\n    final_stage = (len(model.features) - 1) // 2\n    for index, module in enumerate(model.features):\n        exponent = final_stage - index // 2\n        groups.append({"params": list(module.parameters()),\n                       "base_lr": cfg.backbone_lr * cfg.layer_lr_decay ** exponent,\n                       "head": False})\n    groups.append(head)\n    assert {id(p) for g in groups for p in g["params"]} == {id(p) for p in model.parameters()}\n    return groups\n\n\nclass MixedGeneralizedCrossEntropy(nn.Module):\n    """Blend the original smoothed loss with bounded generalized cross-entropy."""\n    def __init__(self, q, smoothing):\n        super().__init__()\n        if not 0 < q <= 1:\n            raise ValueError("Generalized cross-entropy requires 0 < q <= 1")\n        self.q = q\n        self.cross_entropy = nn.CrossEntropyLoss(label_smoothing=smoothing)\n\n    def forward(self, logits, labels):\n        logits = logits.float()\n        log_p = logits.log_softmax(dim=1).gather(1, labels[:, None])\n        generalized = -torch.expm1(self.q * log_p).mean() / self.q\n        return 0.5 * (self.cross_entropy(logits, labels) + generalized)\n\n\ndef fit_full_model(cfg, model, train_batches, val_batches, out, device, unlabeled_loader=None):\n    optimizer = torch.optim.AdamW(training_groups(model, cfg), lr=cfg.head_lr,\n                                  weight_decay=cfg.weight_decay)\n    ema = None if cfg.ema_decay is None else AveragedModel(\n        model, multi_avg_fn=get_ema_multi_avg_fn(cfg.ema_decay), use_buffers=True)\n    loss = (nn.CrossEntropyLoss(label_smoothing=cfg.smoothing) if cfg.robust_loss_q is None\n            else MixedGeneralizedCrossEntropy(cfg.robust_loss_q, cfg.smoothing))\n    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")\n    history, best, best_epoch = [], -1.0, 0\n    accepted_labels = {} if unlabeled_loader is not None else None\n    for epoch in range(1, cfg.epochs + 1):\n        start = time.monotonic()\n        frozen = epoch <= cfg.frozen_epochs\n        stage_train(model, frozen, cfg.unfreeze_from)\n        if frozen:\n            factor = 1.0 if cfg.frozen_epochs <= 2 else 0.20 + 0.80 * (1 + math.cos(math.pi * (epoch - 1) / cfg.frozen_epochs)) / 2\n        else:\n            progress = (epoch - cfg.frozen_epochs - 1) / max(1, cfg.epochs - cfg.frozen_epochs - 1)\n            factor = 0.08 + 0.92 * (1 + math.cos(math.pi * progress)) / 2\n        for group in optimizer.param_groups:\n            group["lr"] = 0.0 if frozen and not group["head"] else group["base_lr"] * factor\n        train_loss, train_acc = train_epoch(model, train_batches, optimizer, loss, device, scaler, ema,\n                                             mixup_alpha=cfg.mixup_alpha,\n                                             distill_temperature=cfg.distill_temperature,\n                                             unlabeled_loader=unlabeled_loader, pseudo_counter=accepted_labels)\n        eval_model = model if ema is None else ema.module\n        metrics = {}\n        if val_batches is not None:\n            pred, target, _, _ = predict(eval_model, val_batches, device)\n            metrics = weighted_macro(target, pred)\n        row = dict(epoch=epoch, frozen=frozen, train_loss=train_loss, train_accuracy=train_acc,\n                   backbone_lr=0.0 if frozen else cfg.backbone_lr * factor, head_lr=cfg.head_lr * factor,\n                   seconds=round(time.monotonic() - start, 2), **metrics)\n        history.append(row)\n        pd.DataFrame(history).to_csv(out / "history.csv", index=False)\n        if val_batches is None:\n            print(f"{cfg.name} epoch={epoch:02d} train_loss={train_loss:.4f} seconds={row[\'seconds\']:.1f}", flush=True)\n            if epoch == cfg.epochs:\n                save_checkpoint(out / "best.pt", eval_model, cfg, epoch, None)\n            continue\n        print(f"{cfg.name} epoch={epoch:02d} train_loss={train_loss:.4f} "\n              f"weighted_f1={metrics[\'weighted_f1\']:.5f} macro_f1={metrics[\'macro_f1\']:.5f} "\n              f"seconds={row[\'seconds\']:.1f}", flush=True)\n        if metrics["weighted_f1"] > best:\n            best, best_epoch = metrics["weighted_f1"], epoch\n            save_checkpoint(out / "best.pt", eval_model, cfg, epoch, best)\n            if accepted_labels is not None:\n                dump_json(out / "pseudo_counts.json",\n                          {"per_class": np.bincount(np.array(list(accepted_labels.values()), dtype=int), minlength=10).tolist(),\n                           "threshold": 0.95, "type": "distinct accepted IDs through selected epoch"})\n        if not frozen and epoch - max(best_epoch, cfg.frozen_epochs) >= cfg.patience:\n            break\n\n    return history, best_epoch\n\n\n# %% Selection, figures and end-to-end entry points\ndef choose_model(runs_dir, summaries, out):\n    candidates = []\n    probs = {}\n    ids, target = None, None\n    for summary in summaries:\n        name = summary["name"]\n        for view in ("identity", "rotate4"):\n            frame = pd.read_csv(runs_dir / name / f"validation_{view}.csv")\n            if ids is None:\n                ids, target = frame.id.to_numpy(), frame.label.to_numpy()\n            if not np.array_equal(frame.id, ids) or not np.array_equal(frame.label, target):\n                raise ValueError("Validation runs disagree on the validation split or ID order")\n            key = (name, view)\n            probs[key] = frame[[f"p{i}" for i in CLASSES]].to_numpy()\n            candidates.append({"members": [[name, view]], **weighted_macro(target, probs[key])})\n    architectures = {\n        run["name"]: json.loads((runs_dir / run["name"] / "config.json").read_text())["backbone"]\n        for run in summaries\n    }\n    best_by_model = {}\n    for entry in sorted(candidates, key=lambda x: x["weighted_f1"], reverse=True):\n        name, view = entry["members"][0]\n        best_by_model.setdefault(architectures[name], [name, view])\n    if len(best_by_model) >= 2:\n        members = list(best_by_model.values())\n        avg = np.mean([probs[tuple(member)] for member in members], axis=0)\n        candidates.append({"members": members, **weighted_macro(target, avg)})\n    single = max((c for c in candidates if len(c["members"]) == 1), key=lambda c: c["weighted_f1"])\n    winner = max(candidates, key=lambda c: c["weighted_f1"])\n    if len(winner["members"]) > 1 and winner["weighted_f1"] - single["weighted_f1"] < 0.002:\n        winner = single\n    dump_json(out / "selection.json", {"winner": winner, "candidates": candidates})\n    pred = np.mean([probs[tuple(member)] for member in winner["members"]], axis=0).argmax(1)\n    pd.DataFrame({"id": ids, "label": target, "prediction": pred}).to_csv(\n        out / "selected_validation.csv", index=False\n    )\n    matrix = confusion_matrix(target, pred, labels=CLASSES)\n    pd.DataFrame(matrix, index=CLASSES, columns=CLASSES).to_csv(out / "confusion_matrix.csv")\n    pd.DataFrame({\n        "label": CLASSES, "support": matrix.sum(axis=1),\n        "f1": f1_score(target, pred, labels=CLASSES, average=None, zero_division=0),\n    }).to_csv(out / "per_class.csv", index=False)\n    return winner\n\n\ndef plot_results(output, summaries):\n    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")\n    for summary in summaries:\n        name = summary["name"]\n        df = pd.read_csv(output / "runs" / name / "history.csv")\n        label = name.split("_", 1)[0].upper()\n        axes[0].plot(df.epoch, df.train_loss, label=label)\n        axes[1].plot(df.epoch, df.weighted_f1, label=label)\n    axes[0].set(ylabel="Cross-entropy", xlabel="Epoch", title="Training loss")\n    axes[1].set(ylabel="Weighted F1", xlabel="Epoch", title="Validation performance")\n    axes[1].legend(fontsize=8)\n    fig.savefig(output / "learning_curves.png", dpi=170)\n    plt.show()\n    plt.close(fig)\n\n    matrix = pd.read_csv(output / "confusion_matrix.csv", index_col=0).to_numpy()\n    row_counts = matrix.sum(axis=1, keepdims=True)\n    values = np.divide(matrix, row_counts, out=np.zeros_like(matrix, dtype=float), where=row_counts != 0)\n    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")\n    img = ax.imshow(values, cmap="Blues", vmin=0, vmax=1)\n    ax.set(xticks=CLASSES, yticks=CLASSES, xlabel="Predicted class", ylabel="True class",\n           title="Validation confusion by true class")\n    fig.colorbar(img, ax=ax, label="Fraction")\n    fig.savefig(output / "confusion_matrix.png", dpi=170)\n    plt.show()\n    plt.close(fig)\n\n\ndef combine_benchmarks(sources, output):\n    """Re-score compatible saved predictions without retraining or copying checkpoints."""\n    output = Path(output)\n    output.mkdir(parents=True, exist_ok=False)\n    runs = output / "runs"\n    runs.mkdir()\n    summaries = []\n    reference_split = None\n    for source in map(Path, sources):\n        split = pd.read_csv(source / "split.csv")\n        if reference_split is None:\n            reference_split = split\n            shutil.copyfile(source / "dataset_audit.json", output / "dataset_audit.json")\n            shutil.copyfile(source / "split.csv", output / "split.csv")\n        elif not reference_split.equals(split):\n            raise ValueError(f"Run split differs from the reference: {source}")\n        for summary in json.loads((source / "experiment_summary.json").read_text()):\n            name = summary["name"]\n            existing = runs / name\n            run = source / "runs" / name\n            if existing.exists():\n                if (existing / "summary.json").read_bytes() != (run / "summary.json").read_bytes():\n                    raise ValueError(f"Conflicting results for {name}")\n                continue\n            existing.symlink_to(run.resolve(), target_is_directory=True)\n            summaries.append(summary)\n    if not summaries:\n        raise ValueError("No completed benchmark results to compare")\n    summaries.sort(key=lambda row: row["name"])\n    winner = choose_model(runs, summaries, output)\n    dump_json(output / "experiment_summary.json", summaries)\n    plot_results(output, summaries)\n    return winner\n\n\ndef run_benchmark(root, output, configs=BENCHMARK, fold=0, workers=4, weight_root=None, device=None,\n                  reference_dir=None, warm_start=None):\n    root, output = Path(root), Path(output)\n    output.mkdir(parents=True, exist_ok=True)\n    if (output / "selection.json").exists():\n        raise FileExistsError(f"Use a new output directory instead of overwriting {output}")\n    device = preferred_device() if device is None else torch.device(device)\n    if device.type == "cpu":\n        torch.set_num_threads(min(6, os.cpu_count() or 1))\n    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)\n    print(f"torch={torch.__version__} torchvision={torchvision.__version__} device={gpu}", flush=True)\n    frame = read_metadata(root)\n    images, groups = load_training_images(root, frame)\n    labels = frame.label.to_numpy()\n    train_idx, val_idx = grouped_split(labels, groups, fold=fold)\n    train_frame, val_frame = frame.iloc[train_idx], frame.iloc[val_idx]\n    train_images, val_images = images[train_idx], images[val_idx]\n    del images\n    parts = np.full(len(frame), "train", dtype=object)\n    parts[val_idx] = "validation"\n    frame.assign(split=parts, group=groups).to_csv(output / "split.csv", index=False)\n    distinct = frame.assign(group=groups).groupby("group")["label"].nunique()\n    audit = {"training_rows": len(frame), "split_seed": 2627, "fold": fold,\n             "fit_rows": len(train_frame), "validation_rows": len(val_frame),\n             "duplicate_rows_beyond_first": int(len(groups) - len(distinct)),\n             "conflicting_label_groups": int((distinct > 1).sum()),\n             "fit_class_counts": train_frame.label.value_counts().sort_index().to_dict(),\n             "validation_class_counts": val_frame.label.value_counts().sort_index().to_dict(),\n             "device": gpu, "torch": str(torch.__version__), "torchvision": str(torchvision.__version__)}\n    dump_json(output / "dataset_audit.json", audit)\n    print(json.dumps(audit), flush=True)\n\n    runs_dir = output / "runs"\n    summaries = []\n    initial = None\n    if warm_start is not None:\n        source_dir, source_run = warm_start\n        source_dir = Path(source_dir)\n        warm_split = pd.read_csv(source_dir / "split.csv")\n        if not warm_split.equals(pd.read_csv(output / "split.csv")):\n            raise ValueError("Warm start was trained on a different split")\n        initial = source_dir / "runs" / source_run / "best.pt"\n    if reference_dir is not None:\n        reference_dir = Path(reference_dir)\n        reference_split = pd.read_csv(reference_dir / "split.csv")\n        current_split = pd.read_csv(output / "split.csv")\n        if not reference_split.equals(current_split):\n            raise ValueError("Reference checkpoint was measured on a different validation split")\n        for summary in json.loads((reference_dir / "experiment_summary.json").read_text()):\n            name = summary["name"]\n            shutil.copytree(reference_dir / "runs" / name, runs_dir / name, dirs_exist_ok=True)\n            summaries.append(summary)\n    for cfg in configs:\n        summaries.append(train_one(cfg, train_frame, train_images, val_frame, val_images,\n                                   runs_dir / cfg.name, device, workers, weight_root, initial))\n    winner = choose_model(runs_dir, summaries, output)\n    dump_json(output / "experiment_summary.json", summaries)\n    print("Selected validation configuration:", json.dumps(winner), flush=True)\n    plot_results(output, summaries)\n    return winner\n\n\ndef validate_submission(path, sample, exact_count=14736, *, include_label_counts=True):\n    pred = pd.read_csv(path, dtype={"id": str})\n    if list(pred.columns) != ["id", "label"] or len(pred) != exact_count or len(pred) != len(sample):\n        raise ValueError("Submission has incorrect column names or row count")\n    if not pred.id.is_unique or not pred.id.equals(sample.id) or pred.isna().any().any():\n        raise ValueError("Submission IDs or missing values fail validation")\n    if not pd.api.types.is_integer_dtype(pred.label) or not pred.label.isin(CLASSES).all():\n        raise ValueError("Submission labels must be integers from 0 to 9")\n    manifest = {"rows": len(pred), "columns": list(pred.columns),\n                "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}\n    if include_label_counts:\n        manifest["label_counts"] = pred.label.value_counts().sort_index().to_dict()\n    return manifest\n\n\ndef run_inference(root, experiment_dir, output, workers=4, exact_count=14736, device=None,\n                  cache_test=False, include_label_counts=True):\n    root, experiment_dir, output = Path(root), Path(experiment_dir), Path(output)\n    output.mkdir(parents=True, exist_ok=True)\n    device = preferred_device() if device is None else torch.device(device)\n    _, sample = read_metadata(root, include_test=True)\n    selection = json.loads((experiment_dir / "selection.json").read_text())["winner"]\n    images = None\n    if cache_test and len(selection["members"]) > 1:\n        print(f"Decoding {len(sample)} test images once for all models", flush=True)\n        images = load_images(root / "test", sample.id, threads=12)\n    probabilities = []\n    for name, view in selection["members"]:\n        model, cfg = load_checkpoint(experiment_dir / "runs" / name / "best.pt", device)\n        dataset = GalaxyDataset(sample.id, cfg.image_size, directory=root / "test", images=images,\n                                crop_size=cfg.crop_size)\n        batches = make_loader(dataset, cfg.batch_size, device, workers, cfg.seed)\n        prob, _, ids, _ = predict(model, batches, device, VIEW_MODES[view])\n        if list(sample.id) != ids or not np.isfinite(prob).all():\n            raise ValueError("Inference IDs or probabilities fail validation")\n        probabilities.append(prob)\n        print(f"Inferred {len(ids)} images with {name}/{view}", flush=True)\n        del model, batches\n        if device.type == "cuda":\n            torch.cuda.empty_cache()\n    weights = selection.get("weights")\n    if weights is not None:\n        weights = np.asarray(weights, dtype=float)\n        if weights.shape != (len(probabilities),) or not np.isfinite(weights).all() or (\n            weights < 0\n        ).any() or weights.sum() <= 0:\n            raise ValueError("Invalid ensemble weights")\n    values = np.average(probabilities, axis=0, weights=weights)\n    offsets = selection.get("log_probability_offsets")\n    if offsets is None:\n        labels = values.argmax(1)\n    else:\n        offsets = np.asarray(offsets, dtype=float)\n        if offsets.shape != (len(CLASSES),) or not np.isfinite(offsets).all():\n            raise ValueError("Invalid calibration offsets")\n        labels = (np.log(values.clip(min=1e-9)) + offsets).argmax(1)\n    predictions = pd.DataFrame({"id": sample.id, "label": labels})\n    final = output / "submission.csv"\n    temp = output / "submission.part.csv"\n    predictions.to_csv(temp, index=False)\n    verified = validate_submission(temp, sample, exact_count=exact_count,\n                                   include_label_counts=include_label_counts)\n    temp.replace(final)\n    dump_json(output / "submission_validation.json", {"selection": selection, **verified})\n    print("Submission validated:", json.dumps(verified), flush=True)\n    return final\n\nTIMM_VERSION=\'1.0.22\'\n\nfrom importlib.metadata import PackageNotFoundError, version\nimport subprocess\nimport sys\n\ntry:\n    installed = version("timm")\nexcept PackageNotFoundError:\n    installed = None\nif installed != TIMM_VERSION:\n    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps",\n                    f"timm=={TIMM_VERSION}"], check=True)\nos.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"\nos.environ["HF_HUB_DISABLE_XET"] = "1"\nimport timm\nfrom huggingface_hub import hf_hub_download\nassert timm.__version__ == TIMM_VERSION\n"""Stage H runtime, appended to the shared competition helpers in Kaggle notebooks."""\n\n\ndef stage_h_digest(path):\n    with path.open("rb") as file:\n        return hashlib.file_digest(file,"sha256").hexdigest()\n\n\ndef stage_h_model(inputs):\n    if SPEC["revision"] is None:\n        file, = inputs.rglob("convnext_tiny-983f1562.pth")\n        root = file.parent\n    else:\n        file = Path(hf_hub_download(repo_id=f"timm/{SPEC[\'model\']}", filename="model.safetensors",\n                                    revision=SPEC["revision"], token=False, cache_dir="/tmp/an2dl-hf"))\n    actual_sha = stage_h_digest(file)\n    if actual_sha != SPEC["weight_sha"]:\n        raise ValueError(f"Unexpected weights SHA-256 for {SPEC[\'model\']}: {actual_sha}")\n    print(f"Pretrained {SPEC[\'model\']} {file.name} sha256={actual_sha}",flush=True)\n    if SPEC["revision"] is None:\n        return make_model(SPEC["model"],True,root,stochastic_depth_prob=SPEC["drop_path"])\n    options = {"img_size":SPEC["size"]} if SPEC["model"].startswith(("vit_","eva02_")) else {}\n    return timm.create_model(SPEC["model"],pretrained=True,num_classes=len(CLASSES),\n                             drop_path_rate=SPEC["drop_path"],\n                             pretrained_cfg_overlay={"file":str(file),"custom_load":False},**options)\n\n\ndef stage_h_groups(model):\n    named = list(model.named_parameters())\n    classifier = model.classifier if SPEC["revision"] is None else model.get_classifier()\n    head_params = list(classifier.parameters())\n    head = {id(p) for p in head_params}\n    no_decay = model.no_weight_decay() if hasattr(model,"no_weight_decay") else set()\n    transformer = SPEC["transformer"]\n    depth = len(model.blocks) if transformer else 0\n    first_name, first = next((name,p) for name,p in named\n                            if id(p) not in head and (not transformer or name.startswith("blocks.0.")))\n    groups = {}\n    for name,p in named:\n        exponent = 0\n        if transformer:\n            if name.startswith("blocks."):\n                exponent = depth-int(name.split(".")[1])\n            elif name.startswith(("patch_embed.", "pos_embed", "cls_token", "reg_token")):\n                exponent = depth+1\n        lr = SPEC["head_lr"] if id(p) in head else SPEC["lr"] * SPEC["layer_decay"]**exponent\n        decay = 0.0 if p.ndim <= 1 or name in no_decay else SPEC["weight_decay"]\n        if (lr,decay) not in groups:\n            groups[lr,decay] = dict(params=[],lr=lr,weight_decay=decay)\n        groups[lr,decay]["params"].append(p)\n    assert head and sum(len(g["params"]) for g in groups.values()) == len(named)\n    return list(groups.values()), {first_name:first, "head":head_params[0]}\n\n\ndef stage_h_dataset(model, *args, **kwargs):\n    dataset = GalaxyDataset(*args,**kwargs)\n    if SPEC["revision"] is not None:\n        cfg = timm.data.resolve_model_data_config(model)\n        dataset.transform.transforms[-1] = transforms.Normalize(cfg["mean"],cfg["std"])\n        if cfg["interpolation"] == "bilinear":\n            dataset.transform.transforms[0].interpolation = InterpolationMode.BILINEAR\n    return dataset\n\n\ndef stage_h_fit(model, train_batches, val_batches, out, device):\n    groups, probes = stage_h_groups(model)\n    optimizer = torch.optim.AdamW(groups)\n    scaler = torch.amp.GradScaler("cuda",enabled=device.type=="cuda")\n    loss_fn = nn.CrossEntropyLoss(label_smoothing=SPEC["smoothing"],reduction="sum")\n    accumulation = SPEC["effective_batch"] // SPEC["batch"]\n    assert accumulation * SPEC["batch"] == SPEC["effective_batch"]\n    steps = math.ceil(len(train_batches)/accumulation)\n    warmup = SPEC["warmup_epochs"] * steps\n    total = SPEC["epochs"] * steps\n    def schedule(step):\n        if step < warmup:\n            return (step+1)/warmup\n        progress = (step-warmup)/max(1,total-warmup-1)\n        wave = (1+math.cos(math.pi*min(progress,1)))/2\n        return SPEC["cosine_floor"]+(1-SPEC["cosine_floor"])*wave\n    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,schedule)\n    probe_groups = {name:next(group for group in optimizer.param_groups\n                             if any(p is param for p in group["params"])) for name,param in probes.items()}\n    lr_log = {name:{"initial":g["lr"],"peak":g["initial_lr"],\n                    "planned_epoch1_last_step":g["initial_lr"]*schedule(steps-1)}\n              for name,g in probe_groups.items()}\n    print(json.dumps({"epoch":1,"effective_learning_rates":lr_log}),flush=True)\n    best, best_epoch, history = -1.,0,[]\n    gate = None\n    reduced_lr = False\n    for epoch in range(1,SPEC["epochs"]+1):\n        started = time.monotonic()\n        total_loss = torch.zeros((),device=device)\n        model.train()\n        optimizer.zero_grad(set_to_none=True)\n        count = len(train_batches.dataset)\n        for idx, (images,y,_) in enumerate(train_batches):\n            chunk_first = (idx//accumulation)*SPEC["effective_batch"]\n            chunk_size = min(SPEC["effective_batch"],count-chunk_first)\n            y = y.to(device,non_blocking=True)\n            with amp(device):\n                loss = loss_fn(model(image_batch(images,device)),y)\n            scaler.scale(loss/chunk_size).backward()\n            total_loss += loss.detach()\n            if (idx+1) % accumulation == 0 or idx+1 == len(train_batches):\n                scaler.step(optimizer)\n                scaler.update()\n                optimizer.zero_grad(set_to_none=True)\n                scheduler.step()\n        pred,y,_,_ = predict(model,val_batches,device)\n        stat = weighted_macro(y,pred)\n        row = dict(epoch=epoch,train_loss=total_loss.item()/count,seconds=time.monotonic()-started,**stat)\n        if SPEC.get("reduce_backbone_on_spike"):\n            row["backbone_peak_lr"] = SPEC["lr"] * (.5 if reduced_lr else 1)\n            previous = history[-1]["train_loss"] if history else None\n            loss_now = row["train_loss"]\n            if not math.isfinite(loss_now):\n                row["train_loss"] = None\n            spike = not math.isfinite(loss_now) or (\n                previous is not None and loss_now>1.25*previous and loss_now-previous>.25)\n            if spike and not reduced_lr:\n                for idx,group in enumerate(optimizer.param_groups):\n                    if group["initial_lr"] != SPEC["head_lr"]:\n                        scheduler.base_lrs[idx] *= .5\n                        group["initial_lr"] *= .5\n                        group["lr"] *= .5\n                reduced_lr = True\n                row["backbone_lr_adjusted_to"] = SPEC["lr"]*.5\n                print(json.dumps({"epoch":epoch,"reason":"training loss spike",\n                                  "next_backbone_peak_lr":SPEC["lr"]*.5}),flush=True)\n            elif not math.isfinite(loss_now):\n                raise FloatingPointError("Training loss is nonfinite after reducing the backbone learning rate")\n        history.append(row)\n        pd.DataFrame(history).to_csv(out/"history.csv",index=False)\n        print(json.dumps(row),flush=True)\n        if stat["weighted_f1"] > best:\n            best,best_epoch = stat["weighted_f1"],epoch\n            save = out/"best.part"\n            torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},save)\n            save.replace(out/"best.pt")\n        if (SCREEN or SPEC.get("pseudo_fold0_gate")) and FOLD == 0 and epoch == SPEC["gate_epoch"]:\n            gate = dict(epoch=epoch,weighted_f1_identity=row["weighted_f1"],train_loss=row["train_loss"],\n                        best_weighted_f1_identity=best,threshold=SPEC["gate_f1"],\n                        passed=best >= SPEC["gate_f1"])\n            print(json.dumps({"sanity_gate":gate}),flush=True)\n            if not gate["passed"]:\n                break\n        if SPEC["patience"] is not None and epoch-best_epoch >= SPEC["patience"]:\n            break\n    return history,best_epoch,gate\n\n\ndef stage_h_teacher(inputs, sample, out, fit_rows, excluded, root):\n    values = []\n    for slug, expected in TEACHERS.items():\n        file, = (p for p in inputs.rglob("test_dihedral8.npy") if slug in p.parts)\n        assert stage_h_digest(file) == expected["test_sha"]\n        record = json.loads((file.parent/"completed.json").read_text())\n        assert record["fold"] == FOLD and record["plan_sha256"] == PLAN_SHA and record["test"]\n        if expected.get("legacy"):\n            assert record["config"]["backbone"] in ("convnext_tiny","convnext_small")\n        else:\n            assert not record["teachers"] and record["spec"]["exp"] == expected["exp"]\n            assert record["test_sha"] == expected["test_sha"]\n        pd.testing.assert_series_equal(pd.read_csv(file.parent/"test_ids.csv",dtype=str).id,sample.id)\n        p = np.load(file,allow_pickle=False)\n        assert p.shape == (len(sample),len(CLASSES)) and np.isfinite(p).all()\n        assert (p >= 0).all() and np.allclose(p.sum(1),1,atol=1e-5)\n        values.append(p)\n    teacher = np.mean(values,axis=0)\n    if PSEUDO_POLICY == "fallback":\n        picked = select_hard_pseudo(teacher,fit_rows.label.to_numpy(),.90,0,1.5)\n    else:\n        cap = np.nextafter(5250/len(fit_rows),np.inf)\n        picked = select_hard_pseudo(teacher,fit_rows.label.to_numpy(),.099,cap,1.5)\n    pseudo = sample.iloc[picked].assign(label=teacher[picked].argmax(1))\n    images = load_images(root/"test",pseudo.id)\n    keep = np.array([hashlib.blake2b(x,digest_size=16).hexdigest() not in excluded for x in images])\n    pseudo = pseudo.iloc[keep]\n    dump_json(out/"pseudo_counts.json",dict(total=len(pseudo),\n              per_class=np.bincount(pseudo.label,minlength=len(CLASSES)).tolist(),\n              policy=PSEUDO_POLICY,\n              min_confidence=float(teacher[picked[keep]].max(1).min()) if len(pseudo) else None))\n    return pseudo,images[keep]\n\n\ndef run_stage_h():\n    device = torch.device("cuda")\n    assert torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(0)\n    inputs, out = Path("/kaggle/input"), Path("/kaggle/working/cv")/f"fold{FOLD}"\n    out.mkdir(parents=True,exist_ok=True)\n    started = time.monotonic()\n    seed_process(SPEC["seed"])\n    root = find_data_root(inputs)\n    rows = read_metadata(root)\n    pixels, groups = load_training_images(root,rows)\n    plan = pd.read_csv(next(p for p in inputs.rglob("fold_plan.csv") if stage_h_digest(p)==PLAN_SHA))\n    pd.testing.assert_frame_equal(rows.assign(group=groups),plan[["id","label","group"]])\n    assert len(plan) == 4328 and plan.groupby("group").fold.nunique().max()==1\n    fit,held = grouped_split(rows.label.to_numpy(),groups,FOLD)\n    assert np.array_equal(fit,np.flatnonzero(plan.fold.ne(FOLD))) and np.array_equal(held,np.flatnonzero(plan.fold.eq(FOLD)))\n    torch.cuda.reset_peak_memory_stats()\n    model = stage_h_model(inputs).to(device,memory_format=torch.channels_last)\n    val = stage_h_dataset(model,rows.id.iloc[held],SPEC["size"],images=pixels[held],labels=rows.label.iloc[held])\n    val_batches = make_loader(val,SPEC["batch"],device,4,SPEC["seed"])\n    if RESUME:\n        marker, = (p for p in inputs.rglob("completed.json") if RESUME in p.parts)\n        old = json.loads(marker.read_text())\n        assert old["spec"] == SPEC and old["fold"] == FOLD and old["plan_sha256"] == PLAN_SHA\n        assert not old["teachers"] and not TEACHERS and old["screen"]\n        checkpoint = marker.parent/"best.pt"\n        assert stage_h_digest(checkpoint) == old["checkpoint_sha"]\n        shutil.copy2(checkpoint,out/"best.pt")\n        shutil.copy2(marker.parent/"history.csv",out/"history.csv")\n        history = pd.read_csv(out/"history.csv").to_dict("records")\n        previous = json.loads((marker.parent/"summary.json").read_text())\n        assert previous["sanity_gate"]["passed"]\n        best_epoch = previous["best_epoch"]\n        gate = previous["sanity_gate"]\n    else:\n        fit_rows,fit_pixels = rows.iloc[fit],pixels[fit]\n        if TEACHERS:\n            _,sample = read_metadata(root,include_test=True)\n            pseudo,images = stage_h_teacher(inputs,sample,out,fit_rows,set(groups[held]),root)\n            fit_rows = pd.concat([fit_rows,pseudo],ignore_index=True)\n            fit_pixels = np.concatenate([fit_pixels,images])\n            del images\n        train = stage_h_dataset(model,fit_rows.id,SPEC["size"],images=fit_pixels,labels=fit_rows.label,augment=True)\n        batches = make_loader(train,SPEC["batch"],device,4,SPEC["seed"],shuffle=True)\n        retry = False\n        try:\n            history,best_epoch,gate = stage_h_fit(model,batches,val_batches,out,device)\n        except torch.cuda.OutOfMemoryError:\n            if not SPEC.get("checkpoint_on_oom"):\n                raise\n            retry = True\n        if retry:\n            print("CUDA out of memory. Restarting from the pinned weights with gradient checkpointing.",flush=True)\n            del model,batches,val_batches\n            gc.collect()\n            torch.cuda.empty_cache()\n            torch.cuda.reset_peak_memory_stats()\n            seed_process(SPEC["seed"])\n            model = stage_h_model(inputs).to(device,memory_format=torch.channels_last)\n            model.set_grad_checkpointing(True)\n            batches = make_loader(train,SPEC["batch"],device,4,SPEC["seed"],shuffle=True)\n            val_batches = make_loader(val,SPEC["batch"],device,4,SPEC["seed"])\n            history,best_epoch,gate = stage_h_fit(model,batches,val_batches,out,device)\n        del batches,train,fit_pixels\n    model.load_state_dict(torch.load(out/"best.pt",map_location="cpu",weights_only=True))\n    d4,y,ids,identity,rot = predict(model,val_batches,device,DIHEDRAL8,return_identity=True,return_rotate4=True)\n    assert ids==rows.id.iloc[held].tolist() and np.array_equal(y,rows.label.iloc[held])\n    for view,prob in (("identity",identity),("rotate4",rot),("dihedral8",d4)):\n        table = rows.iloc[held].copy().assign(fold=FOLD)\n        table[[f"p{i}" for i in CLASSES]] = prob\n        table.to_csv(out/f"oof_{view}.csv",index=False)\n    summary = dict(best_epoch=best_epoch,epochs_run=len(history),training_seconds=sum(r["seconds"] for r in history),\n                   identity=weighted_macro(y,identity),dihedral8=weighted_macro(y,d4),\n                   sanity_gate=gate,\n                   peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20,\n                   peak_gpu_reserved_mib=torch.cuda.max_memory_reserved()/2**20)\n    if SPEC.get("checkpoint_on_oom"):\n        summary["gradient_checkpointing"] = retry\n    test_sha = None\n    promotion = SPEC.get("fold0_promotion_f1") if FOLD == 0 else None\n    save_test = not SCREEN and (promotion is None or\n                (gate["passed"] and summary["dihedral8"]["weighted_f1"] >= promotion))\n    if save_test:\n        _,sample = read_metadata(root,include_test=True)\n        assert len(sample)==14736\n        test = stage_h_dataset(model,sample.id,SPEC["size"],images=load_images(root/"test",sample.id,threads=12))\n        tta,_,ids,_ = predict(model,make_loader(test,SPEC["batch"],device,4,SPEC["seed"]),device,DIHEDRAL8)\n        assert ids==sample.id.tolist() and np.isfinite(tta).all() and np.allclose(tta.sum(1),1,atol=1e-5)\n        np.save(out/"test_dihedral8.npy",tta)\n        sample[["id"]].to_csv(out/"test_ids.csv",index=False)\n        test_sha = stage_h_digest(out/"test_dihedral8.npy")\n        filename = out/f"submission_{SPEC[\'exp\']}_{\'pseudo\' if TEACHERS else \'cv\'}_f{FOLD}.csv"\n        sample.assign(label=tta.argmax(1)).to_csv(filename,index=False)\n        summary["validation"] = validate_submission(filename,sample,include_label_counts=False)\n    dump_json(out/"summary.json",summary)\n    dump_json(out/"metrics.json",summary)\n    dump_json(out/"completed.json",dict(fold=FOLD,plan_sha256=PLAN_SHA,spec=SPEC,teachers=TEACHERS,\n              screen=SCREEN,test=save_test,test_sha=test_sha,checkpoint_sha=stage_h_digest(out/"best.pt"),\n              pseudo_policy=PSEUDO_POLICY,\n              wall_seconds=time.monotonic()-started))\n    print(json.dumps(summary),flush=True)\n"""Training runtime embedded in the final private Kaggle notebook."""\n\n\ndef investment_train(model, dataset, config, out, attempt, history):\n    device = torch.device("cuda:0")\n    loader = make_loader(dataset,8,device,2,config["seed"],shuffle=True)\n    optimizer = torch.optim.AdamW(stage_h_groups(model)[0])\n    scaler = torch.amp.GradScaler("cuda")\n    criterion = nn.CrossEntropyLoss(label_smoothing=.05,reduction="sum")\n    steps = math.ceil(len(loader)/4)\n    def multiplier(step):\n        if step < steps:\n            return (step+1)/steps\n        progress = min(1,(step-steps)/max(1,21*steps-1))\n        return .05+.95*(1+math.cos(math.pi*progress))/2\n    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer,multiplier)\n    for epoch in range(1,23):\n        start = time.monotonic()\n        model.train()\n        optimizer.zero_grad(set_to_none=True)\n        correct = count = accumulated = skipped_loss = skipped_gradient = 0\n        loss_total = 0.\n        for i,(images,y,_) in enumerate(loader):\n            y = y.to(device,non_blocking=True)\n            with amp(device):\n                logits = model(image_batch(images,device))\n                loss = criterion(logits,y)\n            value = float(loss.detach())\n            if math.isfinite(value):\n                scaler.scale(loss/32).backward()\n                loss_total += value\n                correct += int((logits.detach().argmax(1)==y).sum())\n                count += len(y)\n                accumulated += len(y)\n            else:\n                skipped_loss += 1\n                print(f"Skipped non-finite loss at epoch {epoch}, microbatch {i+1}",flush=True)\n            if (i+1)%4==0 or i+1==len(loader):\n                if accumulated:\n                    scaler.unscale_(optimizer)\n                    if accumulated!=32:\n                        for param in model.parameters():\n                            if param.grad is not None:\n                                param.grad.mul_(32/accumulated)\n                    norm = nn.utils.clip_grad_norm_(model.parameters(),1.0)\n                    if torch.isfinite(norm):\n                        scaler.step(optimizer)\n                    else:\n                        skipped_gradient += 1\n                        print(f"Skipped non-finite gradients at epoch {epoch}, window {i//4+1}",flush=True)\n                    scaler.update()\n                optimizer.zero_grad(set_to_none=True)\n                accumulated = 0\n                schedule.step()\n        loss = loss_total/count if count else None\n        accuracy = correct/count if count else 0.\n        row=dict(attempt=attempt,seed=config["seed"],backbone_lr=config["lr"],epoch=epoch,\n                 train_loss=loss,train_accuracy=accuracy,skipped_loss_steps=skipped_loss,\n                 skipped_gradient_steps=skipped_gradient,seconds=time.monotonic()-start)\n        history.append(row)\n        history_file = out/"history.csv"\n        temp = history_file.with_suffix(".part")\n        pd.DataFrame(history).to_csv(temp,index=False)\n        temp.replace(history_file)\n        print(json.dumps(row),flush=True)\n        if epoch==2 and (accuracy<.5 or loss is None or loss>1.8):\n            return False\n    return True\n\n\ndef investment_worker(seed, mode, spec_file, cache, out):\n    global SPEC\n    assert torch.cuda.device_count()==1\n    if mode=="single":\n        assert torch.cuda.get_device_properties(0).total_memory>=15_000_000_000\n    else:\n        assert "T4" in torch.cuda.get_device_name(0)\n    device = torch.device("cuda:0")\n    base_spec=json.loads(spec_file.read_text())\n    input_root=Path(os.environ.get("AN2DL_INPUT_ROOT","/kaggle/input"))\n    rows=pd.read_csv(cache/"fit_rows.csv",dtype={"id":str})\n    sample=pd.read_csv(cache/"sample.csv",dtype={"id":str})\n    train_pixels=np.load(cache/"fit_pixels.npy",mmap_mode="r",allow_pickle=False)\n    history=[]\n    for attempt in (1,2):\n        SPEC=dict(base_spec,seed=seed+attempt-1,lr=1e-4 if attempt==1 else 5e-5)\n        seed_process(SPEC["seed"])\n        model=stage_h_model(input_root).to(device,memory_format=torch.channels_last)\n        train=stage_h_dataset(model,rows.id,384,images=train_pixels,labels=rows.label,augment=True)\n        passed=investment_train(model,train,SPEC,out,attempt,history)\n        del train\n        if passed:\n            break\n        print(f"Seed {SPEC[\'seed\']} collapse guard stopped attempt {attempt}",flush=True)\n        del model\n        gc.collect()\n        torch.cuda.empty_cache()\n    stats=dict(original_seed=seed,actual_seed=SPEC["seed"],backbone_lr=SPEC["lr"],attempt=attempt,\n               epochs=sum(r["attempt"]==attempt for r in history),collapse=not passed,accepted=False)\n    if not passed:\n        dump_json(out/"metrics.json",stats)\n        return\n    if mode=="fold4":\n        held=pd.read_csv(cache/"held_rows.csv",dtype={"id":str})\n        val=stage_h_dataset(model,held.id,384,images=np.load(cache/"held_pixels.npy",mmap_mode="r"),\n                            labels=held.label)\n        d4,y,ids,_=predict(model,make_loader(val,8,device,2,SPEC["seed"]),device,DIHEDRAL8)\n        assert ids==held.id.tolist() and np.array_equal(y,held.label)\n        stats["fold4_dihedral8_weighted_f1"]=weighted_macro(y,d4)["weighted_f1"]\n        held[[f"p{i}" for i in CLASSES]]=d4\n        held.to_csv(out/"oof_dihedral8.csv",index=False)\n    data=stage_h_dataset(model,sample.id,384,images=np.load(cache/"test_pixels.npy",mmap_mode="r"))\n    test,_,ids,_=predict(model,make_loader(data,8,device,2,SPEC["seed"]),device,DIHEDRAL8)\n    assert ids==sample.id.tolist() and np.isfinite(test).all()\n    assert (test>=0).all() and np.allclose(test.sum(1),1,atol=1e-5)\n    h1=np.load(cache/"H1.npy",allow_pickle=False)\n    agreement=float(np.mean(test.argmax(1)==h1.argmax(1)))\n    stats.update(agreement=agreement,accepted=agreement>=.85,peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20)\n    np.save(out/"test_dihedral8.npy",test)\n    sample[["id"]].to_csv(out/"test_ids.csv",index=False)\n    name="submission_H2_fixed_f4.csv" if mode=="fold4" else f"submission_FULL_s{seed}.csv"\n    sample.assign(label=test.argmax(1)).to_csv(out/name,index=False)\n    stats["validation"]=validate_submission(out/name,sample,include_label_counts=False)\n    dump_json(out/"metrics.json",stats)\n    print(json.dumps(stats),flush=True)\n\nif __name__ == \'__main__\':\n    investment_worker(int(sys.argv[1]),sys.argv[2],*map(Path,sys.argv[3:]))\n'
"""Stage H runtime, appended to the shared competition helpers in Kaggle notebooks."""


def stage_h_digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def stage_h_model(inputs):
    if SPEC["revision"] is None:
        file, = inputs.rglob("convnext_tiny-983f1562.pth")
        root = file.parent
    else:
        file = Path(hf_hub_download(repo_id=f"timm/{SPEC['model']}", filename="model.safetensors",
                                    revision=SPEC["revision"], token=False, cache_dir="/tmp/an2dl-hf"))
    actual_sha = stage_h_digest(file)
    if actual_sha != SPEC["weight_sha"]:
        raise ValueError(f"Unexpected weights SHA-256 for {SPEC['model']}: {actual_sha}")
    print(f"Pretrained {SPEC['model']} {file.name} sha256={actual_sha}",flush=True)
    if SPEC["revision"] is None:
        return make_model(SPEC["model"],True,root,stochastic_depth_prob=SPEC["drop_path"])
    options = {"img_size":SPEC["size"]} if SPEC["model"].startswith(("vit_","eva02_")) else {}
    return timm.create_model(SPEC["model"],pretrained=True,num_classes=len(CLASSES),
                             drop_path_rate=SPEC["drop_path"],
                             pretrained_cfg_overlay={"file":str(file),"custom_load":False},**options)


def stage_h_groups(model):
    named = list(model.named_parameters())
    classifier = model.classifier if SPEC["revision"] is None else model.get_classifier()
    head_params = list(classifier.parameters())
    head = {id(p) for p in head_params}
    no_decay = model.no_weight_decay() if hasattr(model,"no_weight_decay") else set()
    transformer = SPEC["transformer"]
    depth = len(model.blocks) if transformer else 0
    first_name, first = next((name,p) for name,p in named
                            if id(p) not in head and (not transformer or name.startswith("blocks.0.")))
    groups = {}
    for name,p in named:
        exponent = 0
        if transformer:
            if name.startswith("blocks."):
                exponent = depth-int(name.split(".")[1])
            elif name.startswith(("patch_embed.", "pos_embed", "cls_token", "reg_token")):
                exponent = depth+1
        lr = SPEC["head_lr"] if id(p) in head else SPEC["lr"] * SPEC["layer_decay"]**exponent
        decay = 0.0 if p.ndim <= 1 or name in no_decay else SPEC["weight_decay"]
        if (lr,decay) not in groups:
            groups[lr,decay] = dict(params=[],lr=lr,weight_decay=decay)
        groups[lr,decay]["params"].append(p)
    assert head and sum(len(g["params"]) for g in groups.values()) == len(named)
    return list(groups.values()), {first_name:first, "head":head_params[0]}


def stage_h_dataset(model, *args, **kwargs):
    dataset = GalaxyDataset(*args,**kwargs)
    if SPEC["revision"] is not None:
        cfg = timm.data.resolve_model_data_config(model)
        dataset.transform.transforms[-1] = transforms.Normalize(cfg["mean"],cfg["std"])
        if cfg["interpolation"] == "bilinear":
            dataset.transform.transforms[0].interpolation = InterpolationMode.BILINEAR
    return dataset


def stage_h_fit(model, train_batches, val_batches, out, device):
    groups, probes = stage_h_groups(model)
    optimizer = torch.optim.AdamW(groups)
    scaler = torch.amp.GradScaler("cuda",enabled=device.type=="cuda")
    loss_fn = nn.CrossEntropyLoss(label_smoothing=SPEC["smoothing"],reduction="sum")
    accumulation = SPEC["effective_batch"] // SPEC["batch"]
    assert accumulation * SPEC["batch"] == SPEC["effective_batch"]
    steps = math.ceil(len(train_batches)/accumulation)
    warmup = SPEC["warmup_epochs"] * steps
    total = SPEC["epochs"] * steps
    def schedule(step):
        if step < warmup:
            return (step+1)/warmup
        progress = (step-warmup)/max(1,total-warmup-1)
        wave = (1+math.cos(math.pi*min(progress,1)))/2
        return SPEC["cosine_floor"]+(1-SPEC["cosine_floor"])*wave
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,schedule)
    probe_groups = {name:next(group for group in optimizer.param_groups
                             if any(p is param for p in group["params"])) for name,param in probes.items()}
    lr_log = {name:{"initial":g["lr"],"peak":g["initial_lr"],
                    "planned_epoch1_last_step":g["initial_lr"]*schedule(steps-1)}
              for name,g in probe_groups.items()}
    print(json.dumps({"epoch":1,"effective_learning_rates":lr_log}),flush=True)
    best, best_epoch, history = -1.,0,[]
    gate = None
    reduced_lr = False
    for epoch in range(1,SPEC["epochs"]+1):
        started = time.monotonic()
        total_loss = torch.zeros((),device=device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        count = len(train_batches.dataset)
        for idx, (images,y,_) in enumerate(train_batches):
            chunk_first = (idx//accumulation)*SPEC["effective_batch"]
            chunk_size = min(SPEC["effective_batch"],count-chunk_first)
            y = y.to(device,non_blocking=True)
            with amp(device):
                loss = loss_fn(model(image_batch(images,device)),y)
            scaler.scale(loss/chunk_size).backward()
            total_loss += loss.detach()
            if (idx+1) % accumulation == 0 or idx+1 == len(train_batches):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
        pred,y,_,_ = predict(model,val_batches,device)
        stat = weighted_macro(y,pred)
        row = dict(epoch=epoch,train_loss=total_loss.item()/count,seconds=time.monotonic()-started,**stat)
        if SPEC.get("reduce_backbone_on_spike"):
            row["backbone_peak_lr"] = SPEC["lr"] * (.5 if reduced_lr else 1)
            previous = history[-1]["train_loss"] if history else None
            loss_now = row["train_loss"]
            if not math.isfinite(loss_now):
                row["train_loss"] = None
            spike = not math.isfinite(loss_now) or (
                previous is not None and loss_now>1.25*previous and loss_now-previous>.25)
            if spike and not reduced_lr:
                for idx,group in enumerate(optimizer.param_groups):
                    if group["initial_lr"] != SPEC["head_lr"]:
                        scheduler.base_lrs[idx] *= .5
                        group["initial_lr"] *= .5
                        group["lr"] *= .5
                reduced_lr = True
                row["backbone_lr_adjusted_to"] = SPEC["lr"]*.5
                print(json.dumps({"epoch":epoch,"reason":"training loss spike",
                                  "next_backbone_peak_lr":SPEC["lr"]*.5}),flush=True)
            elif not math.isfinite(loss_now):
                raise FloatingPointError("Training loss is nonfinite after reducing the backbone learning rate")
        history.append(row)
        pd.DataFrame(history).to_csv(out/"history.csv",index=False)
        print(json.dumps(row),flush=True)
        if stat["weighted_f1"] > best:
            best,best_epoch = stat["weighted_f1"],epoch
            save = out/"best.part"
            torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},save)
            save.replace(out/"best.pt")
        if (SCREEN or SPEC.get("pseudo_fold0_gate")) and FOLD == 0 and epoch == SPEC["gate_epoch"]:
            gate = dict(epoch=epoch,weighted_f1_identity=row["weighted_f1"],train_loss=row["train_loss"],
                        best_weighted_f1_identity=best,threshold=SPEC["gate_f1"],
                        passed=best >= SPEC["gate_f1"])
            print(json.dumps({"sanity_gate":gate}),flush=True)
            if not gate["passed"]:
                break
        if SPEC["patience"] is not None and epoch-best_epoch >= SPEC["patience"]:
            break
    return history,best_epoch,gate


def stage_h_teacher(inputs, sample, out, fit_rows, excluded, root):
    values = []
    for slug, expected in TEACHERS.items():
        file, = (p for p in inputs.rglob("test_dihedral8.npy") if slug in p.parts)
        assert stage_h_digest(file) == expected["test_sha"]
        record = json.loads((file.parent/"completed.json").read_text())
        assert record["fold"] == FOLD and record["plan_sha256"] == PLAN_SHA and record["test"]
        if expected.get("legacy"):
            assert record["config"]["backbone"] in ("convnext_tiny","convnext_small")
        else:
            assert not record["teachers"] and record["spec"]["exp"] == expected["exp"]
            assert record["test_sha"] == expected["test_sha"]
        pd.testing.assert_series_equal(pd.read_csv(file.parent/"test_ids.csv",dtype=str).id,sample.id)
        p = np.load(file,allow_pickle=False)
        assert p.shape == (len(sample),len(CLASSES)) and np.isfinite(p).all()
        assert (p >= 0).all() and np.allclose(p.sum(1),1,atol=1e-5)
        values.append(p)
    teacher = np.mean(values,axis=0)
    if PSEUDO_POLICY == "fallback":
        picked = select_hard_pseudo(teacher,fit_rows.label.to_numpy(),.90,0,1.5)
    else:
        cap = np.nextafter(5250/len(fit_rows),np.inf)
        picked = select_hard_pseudo(teacher,fit_rows.label.to_numpy(),.099,cap,1.5)
    pseudo = sample.iloc[picked].assign(label=teacher[picked].argmax(1))
    images = load_images(root/"test",pseudo.id)
    keep = np.array([hashlib.blake2b(x,digest_size=16).hexdigest() not in excluded for x in images])
    pseudo = pseudo.iloc[keep]
    dump_json(out/"pseudo_counts.json",dict(total=len(pseudo),
              per_class=np.bincount(pseudo.label,minlength=len(CLASSES)).tolist(),
              policy=PSEUDO_POLICY,
              min_confidence=float(teacher[picked[keep]].max(1).min()) if len(pseudo) else None))
    return pseudo,images[keep]


def run_stage_h():
    device = torch.device("cuda")
    assert torch.cuda.is_available() and "T4" in torch.cuda.get_device_name(0)
    inputs, out = Path("/kaggle/input"), Path("/kaggle/working/cv")/f"fold{FOLD}"
    out.mkdir(parents=True,exist_ok=True)
    started = time.monotonic()
    seed_process(SPEC["seed"])
    root = find_data_root(inputs)
    rows = read_metadata(root)
    pixels, groups = load_training_images(root,rows)
    plan = pd.read_csv(next(p for p in inputs.rglob("fold_plan.csv") if stage_h_digest(p)==PLAN_SHA))
    pd.testing.assert_frame_equal(rows.assign(group=groups),plan[["id","label","group"]])
    assert len(plan) == 4328 and plan.groupby("group").fold.nunique().max()==1
    fit,held = grouped_split(rows.label.to_numpy(),groups,FOLD)
    assert np.array_equal(fit,np.flatnonzero(plan.fold.ne(FOLD))) and np.array_equal(held,np.flatnonzero(plan.fold.eq(FOLD)))
    torch.cuda.reset_peak_memory_stats()
    model = stage_h_model(inputs).to(device,memory_format=torch.channels_last)
    val = stage_h_dataset(model,rows.id.iloc[held],SPEC["size"],images=pixels[held],labels=rows.label.iloc[held])
    val_batches = make_loader(val,SPEC["batch"],device,4,SPEC["seed"])
    if RESUME:
        marker, = (p for p in inputs.rglob("completed.json") if RESUME in p.parts)
        old = json.loads(marker.read_text())
        assert old["spec"] == SPEC and old["fold"] == FOLD and old["plan_sha256"] == PLAN_SHA
        assert not old["teachers"] and not TEACHERS and old["screen"]
        checkpoint = marker.parent/"best.pt"
        assert stage_h_digest(checkpoint) == old["checkpoint_sha"]
        shutil.copy2(checkpoint,out/"best.pt")
        shutil.copy2(marker.parent/"history.csv",out/"history.csv")
        history = pd.read_csv(out/"history.csv").to_dict("records")
        previous = json.loads((marker.parent/"summary.json").read_text())
        assert previous["sanity_gate"]["passed"]
        best_epoch = previous["best_epoch"]
        gate = previous["sanity_gate"]
    else:
        fit_rows,fit_pixels = rows.iloc[fit],pixels[fit]
        if TEACHERS:
            _,sample = read_metadata(root,include_test=True)
            pseudo,images = stage_h_teacher(inputs,sample,out,fit_rows,set(groups[held]),root)
            fit_rows = pd.concat([fit_rows,pseudo],ignore_index=True)
            fit_pixels = np.concatenate([fit_pixels,images])
            del images
        train = stage_h_dataset(model,fit_rows.id,SPEC["size"],images=fit_pixels,labels=fit_rows.label,augment=True)
        batches = make_loader(train,SPEC["batch"],device,4,SPEC["seed"],shuffle=True)
        retry = False
        try:
            history,best_epoch,gate = stage_h_fit(model,batches,val_batches,out,device)
        except torch.cuda.OutOfMemoryError:
            if not SPEC.get("checkpoint_on_oom"):
                raise
            retry = True
        if retry:
            print("CUDA out of memory. Restarting from the pinned weights with gradient checkpointing.",flush=True)
            del model,batches,val_batches
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            seed_process(SPEC["seed"])
            model = stage_h_model(inputs).to(device,memory_format=torch.channels_last)
            model.set_grad_checkpointing(True)
            batches = make_loader(train,SPEC["batch"],device,4,SPEC["seed"],shuffle=True)
            val_batches = make_loader(val,SPEC["batch"],device,4,SPEC["seed"])
            history,best_epoch,gate = stage_h_fit(model,batches,val_batches,out,device)
        del batches,train,fit_pixels
    model.load_state_dict(torch.load(out/"best.pt",map_location="cpu",weights_only=True))
    d4,y,ids,identity,rot = predict(model,val_batches,device,DIHEDRAL8,return_identity=True,return_rotate4=True)
    assert ids==rows.id.iloc[held].tolist() and np.array_equal(y,rows.label.iloc[held])
    for view,prob in (("identity",identity),("rotate4",rot),("dihedral8",d4)):
        table = rows.iloc[held].copy().assign(fold=FOLD)
        table[[f"p{i}" for i in CLASSES]] = prob
        table.to_csv(out/f"oof_{view}.csv",index=False)
    summary = dict(best_epoch=best_epoch,epochs_run=len(history),training_seconds=sum(r["seconds"] for r in history),
                   identity=weighted_macro(y,identity),dihedral8=weighted_macro(y,d4),
                   sanity_gate=gate,
                   peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20,
                   peak_gpu_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    if SPEC.get("checkpoint_on_oom"):
        summary["gradient_checkpointing"] = retry
    test_sha = None
    promotion = SPEC.get("fold0_promotion_f1") if FOLD == 0 else None
    save_test = not SCREEN and (promotion is None or
                (gate["passed"] and summary["dihedral8"]["weighted_f1"] >= promotion))
    if save_test:
        _,sample = read_metadata(root,include_test=True)
        assert len(sample)==14736
        test = stage_h_dataset(model,sample.id,SPEC["size"],images=load_images(root/"test",sample.id,threads=12))
        tta,_,ids,_ = predict(model,make_loader(test,SPEC["batch"],device,4,SPEC["seed"]),device,DIHEDRAL8)
        assert ids==sample.id.tolist() and np.isfinite(tta).all() and np.allclose(tta.sum(1),1,atol=1e-5)
        np.save(out/"test_dihedral8.npy",tta)
        sample[["id"]].to_csv(out/"test_ids.csv",index=False)
        test_sha = stage_h_digest(out/"test_dihedral8.npy")
        filename = out/f"submission_{SPEC['exp']}_{'pseudo' if TEACHERS else 'cv'}_f{FOLD}.csv"
        sample.assign(label=tta.argmax(1)).to_csv(filename,index=False)
        summary["validation"] = validate_submission(filename,sample,include_label_counts=False)
    dump_json(out/"summary.json",summary)
    dump_json(out/"metrics.json",summary)
    dump_json(out/"completed.json",dict(fold=FOLD,plan_sha256=PLAN_SHA,spec=SPEC,teachers=TEACHERS,
              screen=SCREEN,test=save_test,test_sha=test_sha,checkpoint_sha=stage_h_digest(out/"best.pt"),
              pseudo_policy=PSEUDO_POLICY,
              wall_seconds=time.monotonic()-started))
    print(json.dumps(summary),flush=True)

import subprocess
import sys
root_path=Path(os.environ.get("AN2DL_OUTPUT_ROOT","/kaggle/working"))
root_path.mkdir(parents=True,exist_ok=True)
cache=Path("/tmp/an2dl-investment-data")
cache.mkdir(exist_ok=True)
inputs=Path(os.environ.get("AN2DL_INPUT_ROOT","/kaggle/input"))
root=find_data_root(inputs)
rows,sample=read_metadata(root,include_test=True)
assert len(rows)==4328 and len(sample)==14736
if PORTABLE_SHA:
    file,=[p for p in inputs.rglob("investment_teacher_bundle.npz") if stage_h_digest(p)==PORTABLE_SHA]
    with np.load(file,allow_pickle=False) as bundle:
        assert bundle["test_ids"].tolist()==sample.id.tolist()
        h1,h2=bundle["H1"],bundle["H2"]
else:
    values={"H1":[],"H2":[]}
    for slug, expected in TEACHERS.items():
        key=expected["exp"]
        available=[p for p in inputs.rglob("test_dihedral8.npy") if slug in p.parts]
        file,=[p for p in available if stage_h_digest(p)==expected["test_sha"]]
        record=json.loads((file.parent/"completed.json").read_text())
        assert record["plan_sha256"]==PLAN_SHA and record["fold"]==expected["fold"]
        assert record["spec"]["exp"]==key and record["test"] and not record["teachers"]
        pd.testing.assert_series_equal(pd.read_csv(file.parent/"test_ids.csv",dtype=str).id,sample.id)
        values[key].append(np.load(file,allow_pickle=False))
    assert len(values["H1"])==5 and len(values["H2"])==2
    h1,h2=(np.mean(values[k],axis=0) for k in ("H1","H2"))
for values in (h1,h2):
    assert values.shape==(len(sample),len(CLASSES)) and np.isfinite(values).all()
    assert (values>=0).all() and np.allclose(values.sum(1),1,atol=1e-5)
teacher=(h1+h2)*.5
np.save(cache/"H1.npy",h1)
sample.to_csv(cache/"sample.csv",index=False)
train_images,groups=load_training_images(root,rows)
test_images=load_images(root/"test",sample.id,threads=8)
np.save(cache/"test_pixels.npy",test_images)
if MODE!="fold4":
    selected=select_hard_pseudo(teacher,rows.label.to_numpy(),.099,
                               np.nextafter(5250/len(rows),np.inf),1.5)
    assert len(selected)==5250
    hard=teacher[selected].argmax(1)
    cutoff=float(teacher[selected].max(1).min())
    dump_json(root_path/"teacher.json",dict(rows=len(selected),cutoff=cutoff,
              per_class=np.bincount(hard,minlength=len(CLASSES)).tolist(),sources=TEACHERS))
    pseudo=sample.iloc[selected].assign(label=hard)
    fit_rows=pd.concat([rows,pseudo],ignore_index=True)
    fit_pixels=np.concatenate([train_images,test_images[selected]])
    if MODE=="single":
        seeds=(int(os.environ.get("AN2DL_SINGLE_SEED","2627")),)
        assert seeds[0] in (2627,4817)
        assert torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory>=15_000_000_000
    else:
        seeds=(2627,4817)
        assert torch.cuda.device_count()==2 and all("T4" in torch.cuda.get_device_name(i) for i in range(2))
else:
    plan_path=next(p for p in inputs.rglob("fold_plan.csv") if stage_h_digest(p)==PLAN_SHA)
    plan=pd.read_csv(plan_path)
    pd.testing.assert_frame_equal(rows.assign(group=groups),plan[["id","label","group"]])
    fit,held=grouped_split(rows.label.to_numpy(),groups,fold=4)
    assert np.array_equal(held,np.flatnonzero(plan.fold.eq(4)))
    fit_rows,fit_pixels=rows.iloc[fit],train_images[fit]
    rows.iloc[held].assign(fold=4).to_csv(cache/"held_rows.csv",index=False)
    np.save(cache/"held_pixels.npy",train_images[held])
    seeds=(2627,)
fit_rows.to_csv(cache/"fit_rows.csv",index=False)
np.save(cache/"fit_pixels.npy",fit_pixels)
del fit_pixels,train_images,test_images
gc.collect()
worker_file=cache/"worker.py"
worker_file.write_text(WORKER_SOURCE)
spec_file=cache/"spec.json"
dump_json(spec_file,SPEC)
processes=[]
for device,seed in enumerate(seeds):
    out=root_path/f"seed{seed}"
    out.mkdir(exist_ok=True)
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(device),OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    with (out/"run.log").open("w") as log:
        process=subprocess.Popen([sys.executable,"-u",str(worker_file),str(seed),MODE,
                                  str(spec_file),str(cache),str(out)],stdout=log,stderr=subprocess.STDOUT,env=env)
    processes.append((seed,process,out))
    print(f"Seed {seed} assigned to CUDA_VISIBLE_DEVICES={device}",flush=True)
previous={}
while any(p.poll() is None for _,p,_ in processes):
    for seed,process,out in processes:
        table=out/"history.csv"
        lines=table.read_text().splitlines() if table.is_file() else []
        if lines and lines[-1]!=previous.get(seed):
            previous[seed]=lines[-1]
            print(f"Seed {seed}: {lines[-1]}",flush=True)
    time.sleep(25)
job={}
for seed,worker,out in processes:
    code=worker.wait()
    report=out/"metrics.json"
    result=json.loads(report.read_text()) if report.is_file() else {"accepted":False,"collapse":False}
    result["exit_code"]=code
    job[str(seed)]=result
    if code:
        print(f"Seed {seed} failed: "+"\n".join((out/"run.log").read_text().splitlines()[-10:]),flush=True)
dump_json(root_path/"metrics.json",job)
if MODE!="fold4":
    out=root_path/"submissions"
    out.mkdir(exist_ok=True)
    accepted=[np.load(root_path/f"seed{seed}"/"test_dihedral8.npy",allow_pickle=False)
              for seed in seeds if job[str(seed)]["accepted"] and not job[str(seed)]["exit_code"]]
    output={}
    blends={"FINAL_B":[*accepted,h2,h1]}
    if accepted:
        blends["FINAL_A"]=accepted
    for name,members in blends.items():
        values=np.mean(members,axis=0)
        np.save(out/f"{name}_test_dihedral8.npy",values)
        file=out/f"submission_{name}.csv"
        sample.assign(label=values.argmax(1)).to_csv(file,index=False)
        output[name]=validate_submission(file,sample,include_label_counts=False)
    dump_json(out/"validation.json",output)
print(json.dumps(job),flush=True)
shutil.rmtree(cache)
