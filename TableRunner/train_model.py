from pathlib import Path
import random
import cv2
import numpy as np
import onnx
import onnxruntime as ort
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# --- Configuration for TableSegmentationTask ---
TASK_DIR = Path("TableSegmentationTask")
IMAGES_DIR = TASK_DIR / "JPEGImages"
MASKS_DIR = TASK_DIR / "SegmentationClass"
LABELMAP_PATH = TASK_DIR / "labelmap.txt"

IMG_SIZE = 256
BATCH_SIZE = 8
EPOCHS = 25
LR = 1e-3
VAL_SPLIT = 0.2
SEED = 42

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def get_label_rgb(labelmap_path: Path, label_name: str = "SafeArea") -> np.ndarray:
    with open(labelmap_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(":")
            if parts[0].strip() == label_name and len(parts) >= 2:
                r, g, b = (int(v) for v in parts[1].split(",")[:3])
                return np.array([r, g, b], dtype=np.uint8)
    raise ValueError(f"Could not find '{label_name}' in {labelmap_path}")


def find_pairs(images_dir: Path, masks_dir: Path):
    mask_map = {p.stem: p for p in masks_dir.glob("*.png")}
    pairs = []
    for img_path in sorted(images_dir.iterdir()):
        if img_path.is_file() and img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
            if img_path.stem in mask_map:
                pairs.append((img_path, mask_map[img_path.stem]))
    if not pairs:
        raise RuntimeError(
            f"No matching pairs found between {images_dir} and {masks_dir}. "
            "Check that image stems match mask PNG stems."
        )
    return pairs


def mask_to_binary(mask_path: Path, safe_rgb: np.ndarray, size: int) -> np.ndarray:
    bgr = cv2.imread(str(mask_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read mask: {mask_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # 1 = SafeArea, 0 = Danger or background
    binary = np.all(rgb == safe_rgb, axis=-1).astype(np.uint8)
    resized = cv2.resize(binary, (size, size), interpolation=cv2.INTER_NEAREST)
    return resized.astype(np.float32)


class TabletopDataset(Dataset):
    def __init__(self, pairs, safe_rgb: np.ndarray, size: int, augment: bool = False):
        self.pairs = pairs
        self.safe_rgb = safe_rgb
        self.size = size
        self.augment = augment

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]

        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.size, self.size), interpolation=cv2.INTER_AREA)
        mask = mask_to_binary(mask_path, self.safe_rgb, self.size)

        if self.augment:
            if random.random() < 0.5:
                alpha = random.uniform(0.8, 1.2)
                beta = random.uniform(-18, 18)
                rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

            if random.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])
                mask = np.ascontiguousarray(mask[:, ::-1])

        img_norm = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
        img_chw = np.transpose(img_norm, (2, 0, 1))

        return (
            torch.from_numpy(img_chw).float(),
            torch.from_numpy(mask).unsqueeze(0).float(),
        )


def compute_iou(logits: torch.Tensor, targets: torch.Tensor, thresh: float = 0.5) -> float:
    probs = torch.sigmoid(logits)
    preds = (probs > thresh).float()
    targets = (targets > 0.5).float()
    inter = (preds * targets).sum(dim=(1, 2, 3))
    union = ((preds + targets) > 0).float().sum(dim=(1, 2, 3))
    valid = union > 0
    if not valid.any():
        return 1.0
    return float((inter[valid] / union[valid]).mean().item())


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    safe_rgb = get_label_rgb(LABELMAP_PATH, "SafeArea")
    print(f"Loaded SafeArea RGB from labelmap.txt: {tuple(int(x) for x in safe_rgb)}")

    pairs = find_pairs(IMAGES_DIR, MASKS_DIR)
    random.shuffle(pairs)
    val_count = max(1, int(len(pairs) * VAL_SPLIT))
    val_pairs = pairs[:val_count]
    train_pairs = pairs[val_count:]
    print(f"Matched {len(pairs)} pairs | Train: {len(train_pairs)} | Val: {len(val_pairs)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader = DataLoader(
        TabletopDataset(train_pairs, safe_rgb, IMG_SIZE, augment=True),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        TabletopDataset(val_pairs, safe_rgb, IMG_SIZE, augment=False),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = smp.Unet(
        encoder_name="mobilenet_v2",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
    ).to(device)

    bce = nn.BCEWithLogitsLoss()
    dice = smp.losses.DiceLoss(mode="binary", from_logits=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    best_val_iou = -1.0
    best_weights = Path("best_tabletop_model.pt")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = 0.5 * bce(logits, masks) + 0.5 * dice(logits, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
        train_loss /= len(train_pairs)

        model.eval()
        val_loss = 0.0
        val_iou = 0.0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                logits = model(imgs)
                loss = 0.5 * bce(logits, masks) + 0.5 * dice(logits, masks)
                val_loss += loss.item() * imgs.size(0)
                val_iou += compute_iou(logits, masks) * imgs.size(0)
        val_loss /= len(val_pairs)
        val_iou /= len(val_pairs)

        print(
            f"Epoch {epoch:02d}/{EPOCHS:02d} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val IoU: {val_iou:.4f}"
        )

        if val_iou > best_val_iou:
            best_val_iou = val_iou
            torch.save(model.state_dict(), best_weights)

    model.load_state_dict(torch.load(best_weights, map_location="cpu"))
    model.cpu().eval()

    onnx_path = Path("tabletop_binary.onnx")
    dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
    )

    onnx.checker.check_model(onnx.load(str(onnx_path)))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"input": np.zeros((1, 3, IMG_SIZE, IMG_SIZE), dtype=np.float32)})[0]
    print(f"Saved {onnx_path} | Best Val IoU: {best_val_iou:.4f} | ONNX output shape: {out.shape}")


if __name__ == "__main__":
    main()