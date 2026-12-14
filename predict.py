import argparse
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

import config
from common.discoloration import discoloration
from common.gradcam import gradcam
from common.masks import leaf_mask
from common.models import load_checkpoint


def _predict_one(model, classes, img_path: Path, out_path: Path, device: torch.device):
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")
    rgb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (config.IMG_SIZE, config.IMG_SIZE))
    mask, _ = leaf_mask(rgb)
    disc_mask, disc_frac = discoloration(rgb, mask)

    t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    t = TF.normalize(t, config.IMAGENET_MEAN, config.IMAGENET_STD).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = F.softmax(model(t), dim=1)[0]
        pred_idx = int(probs.argmax().item())
        conf = float(probs[pred_idx].item())

    cam = gradcam(model, t, pred_idx)
    pred_cls = classes[pred_idx]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5))
    axes[0].imshow(rgb)
    axes[0].set_title(f"{pred_cls} ({conf*100:.1f}%)")
    axes[1].imshow(rgb)
    axes[1].imshow(cam, cmap="jet", alpha=0.45)
    axes[1].set_title("Grad-CAM")
    disc_vis = rgb.copy()
    disc_vis[disc_mask > 0] = (0.35 * disc_vis[disc_mask > 0] + 0.65 * np.array([255, 40, 40])).astype(np.uint8)
    axes[2].imshow(disc_vis)
    axes[2].set_title(f"Discolored: {disc_frac*100:.1f}%")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"{img_path.name}: class={pred_cls} conf={conf:.4f} discolored={disc_frac*100:.2f}% -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image", default=None)
    ap.add_argument("--folder", default=None)
    ap.add_argument("--out", default=str(config.RESULTS_DIR / "predict_out.png"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_checkpoint(args.ckpt)
    model = model.to(device)
    classes = ck["classes"]

    if args.image:
        _predict_one(model, classes, Path(args.image), Path(args.out), device)
    elif args.folder:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        for p in sorted(Path(args.folder).glob("*")):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                _predict_one(model, classes, p, out_dir / f"{p.stem}_pred.png", device)
    else:
        raise ValueError("Provide --image or --folder")


if __name__ == "__main__":
    main()
