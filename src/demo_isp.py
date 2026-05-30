# -*- coding: utf-8 -*-
"""
demo_isp.py
===========
ISP Pipeline Demo：生成各步驟對比圖，適合 GitHub README 和面試展示。

執行方式：
    python src/demo_isp.py --image samples/test.jpg
    python src/demo_isp.py --generate_synthetic  # 生成合成 RAW 測試
"""

import os
import sys
import argparse
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.dirname(__file__))
from isp_pipeline import (
    rgb_to_bayer_rggb, black_level_correction, demosaic_bilinear,
    white_balance_gray_world, apply_ccm, tone_mapping_reinhard,
    gamma_correction, denoise_bilateral, denoise_nlm,
    sharpen_unsharp_mask, apply_clahe, ISPPipeline
)


def load_or_generate_image(args):
    if args.generate_synthetic or args.image is None:
        print("[INFO] 生成合成測試影像...")
        h, w = 480, 640
        img = np.zeros((h, w, 3), dtype=np.uint8)
        # 漸層背景
        for i in range(h):
            img[i, :, 0] = int(255 * i / h)
            img[i, :, 2] = int(255 * (1 - i / h))
        img[:, :, 1] = 128
        # 加入幾何圖形
        cv2.circle(img, (w//4, h//2), 80, (255, 200, 50), -1)
        cv2.rectangle(img, (w//2, h//4), (3*w//4, 3*h//4), (50, 150, 255), -1)
        cv2.putText(img, "ISP Test", (w//4, h-40), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 3)
        return img
    else:
        img = cv2.imread(args.image)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {args.image}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img


def demo_full_pipeline(img_rgb, save_dir="outputs"):
    """RAW Bayer → 完整 ISP 管線，每步驟存圖並生成對比圖。"""
    os.makedirs(save_dir, exist_ok=True)
    h, w = img_rgb.shape[:2]

    steps = {}
    steps["00_original"] = img_rgb.copy()

    # Step 1: 模擬 RAW
    bayer = rgb_to_bayer_rggb(img_rgb)
    bayer_vis = (bayer / 4.0).clip(0, 255).astype(np.uint8)
    bayer_rgb = cv2.cvtColor(bayer_vis, cv2.COLOR_GRAY2RGB)
    steps["01_bayer_raw"] = bayer_rgb

    # Step 2: Black Level Correction
    blc = black_level_correction(bayer)
    blc_vis = (blc * 255).astype(np.uint8)
    steps["02_black_level"] = cv2.cvtColor(blc_vis, cv2.COLOR_GRAY2RGB)

    # Step 3: Demosaicing
    rgb_demosaic = demosaic_bilinear(blc)
    steps["03_demosaic"] = (rgb_demosaic * 255).astype(np.uint8)

    # Step 4: White Balance
    rgb_wb = white_balance_gray_world(rgb_demosaic)
    steps["04_white_balance"] = (rgb_wb * 255).astype(np.uint8)

    # Step 5: CCM
    rgb_ccm = apply_ccm(rgb_wb)
    steps["05_ccm"] = (rgb_ccm * 255).astype(np.uint8)

    # Step 6: Tone Mapping
    rgb_tone = tone_mapping_reinhard(rgb_ccm, exposure=1.2)
    steps["06_tone_mapping"] = (rgb_tone * 255).astype(np.uint8)

    # Step 7: Denoise
    rgb_uint8 = (rgb_tone * 255).astype(np.uint8)
    rgb_denoised = denoise_bilateral(rgb_uint8)
    steps["07_denoise"] = rgb_denoised

    # Step 8: Sharpen
    rgb_sharp = sharpen_unsharp_mask(rgb_denoised, strength=1.2)
    steps["08_sharpen"] = rgb_sharp

    # Step 9: CLAHE（工業低光源示範）
    rgb_clahe = apply_clahe(
        cv2.cvtColor(rgb_sharp, cv2.COLOR_RGB2BGR),
        clip_limit=3.0
    )
    rgb_clahe = cv2.cvtColor(rgb_clahe, cv2.COLOR_BGR2RGB)
    steps["09_clahe"] = rgb_clahe

    # ── 生成對比圖 ──────────────────────────────────────────────
    step_labels = {
        "00_original":   "Original\n(Ground Truth)",
        "01_bayer_raw":  "1. RAW Bayer\n(RGGB Pattern)",
        "02_black_level":"2. Black Level\nCorrection",
        "03_demosaic":   "3. Demosaicing\n(Bilinear Interp.)",
        "04_white_balance":"4. White Balance\n(Gray World)",
        "05_ccm":        "5. Color Correction\nMatrix (CCM)",
        "06_tone_mapping":"6. Tone Mapping\n(Reinhard)",
        "07_denoise":    "7. Noise Reduction\n(Bilateral Filter)",
        "08_sharpen":    "8. Sharpening\n(Unsharp Mask)",
        "09_clahe":      "9. CLAHE\n(Industrial Low-Light)",
    }

    n = len(steps)
    cols = 5
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3.5))
    axes = axes.flatten()

    for i, (key, img) in enumerate(steps.items()):
        ax = axes[i]
        ax.imshow(img)
        ax.set_title(step_labels[key], fontsize=10, fontweight='bold', pad=5)
        ax.axis('off')

    for i in range(n, len(axes)):
        axes[i].axis('off')

    plt.suptitle("Camera ISP Pipeline — Step-by-Step Visualization",
                 fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()
    path = os.path.join(save_dir, "isp_pipeline_steps.png")
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {path}")

    # ── Before / After 對比圖 ────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(steps["01_bayer_raw"])
    axes[0].set_title("RAW Input\n(Bayer + Noise)", fontsize=12, fontweight='bold')
    axes[0].axis('off')

    axes[1].imshow(steps["08_sharpen"])
    axes[1].set_title("ISP Output\n(Full Pipeline)", fontsize=12, fontweight='bold')
    axes[1].axis('off')

    axes[2].imshow(steps["09_clahe"])
    axes[2].set_title("ISP + CLAHE\n(Industrial Enhancement)", fontsize=12, fontweight='bold')
    axes[2].axis('off')

    plt.suptitle("ISP Pipeline: Before vs After", fontsize=14, fontweight='bold')
    plt.tight_layout()
    path2 = os.path.join(save_dir, "isp_before_after.png")
    plt.savefig(path2, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {path2}")

    return steps


def demo_clahe_effect_on_dark_image(save_dir="outputs"):
    """
    CLAHE 對低光源工業場景的影響（模擬監控攝影機強背光情況）。
    連結論文：說明 ISP 前處理對 MediaPipe 骨架偵測的影響。
    """
    os.makedirs(save_dir, exist_ok=True)

    # 合成低光源影像
    h, w = 480, 640
    dark = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            val = int(80 * np.exp(-((x - w//2)**2 + (y - h//2)**2) / (2 * 150**2)))
            dark[y, x] = [val, val, val]

    # 模擬人物輪廓
    cv2.ellipse(dark, (w//2, h//2), (80, 160), 0, 0, 360, (60, 50, 50), -1)
    cv2.circle(dark, (w//2, h//2 - 140), 50, (55, 45, 45), -1)

    clahe_out = apply_clahe(dark, clip_limit=3.0)
    hist_eq = cv2.equalizeHist(cv2.cvtColor(dark, cv2.COLOR_BGR2GRAY))
    hist_eq_rgb = cv2.cvtColor(hist_eq, cv2.COLOR_GRAY2BGR)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(cv2.cvtColor(dark, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original Dark Image\n(Industrial Low-Light)", fontsize=11, fontweight='bold')
    axes[0].axis('off')

    axes[1].imshow(cv2.cvtColor(hist_eq_rgb, cv2.COLOR_BGR2RGB))
    axes[1].set_title("Global Histogram Equalization\n(Over-enhancement)", fontsize=11, fontweight='bold')
    axes[1].axis('off')

    axes[2].imshow(cv2.cvtColor(clahe_out, cv2.COLOR_BGR2RGB))
    axes[2].set_title("CLAHE\n(Contrast Limited, Detail Preserved)", fontsize=11, fontweight='bold')
    axes[2].axis('off')

    plt.suptitle("CLAHE vs Global Equalization for Industrial Low-Light Enhancement",
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(save_dir, "clahe_industrial_demo.png")
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {path}")


def main():
    parser = argparse.ArgumentParser(description="ISP Pipeline Demo")
    parser.add_argument("--image", type=str, default=None,
                        help="Input image path (JPG/PNG)")
    parser.add_argument("--generate_synthetic", action="store_true",
                        help="Generate synthetic test image")
    parser.add_argument("--out_dir", type=str, default="outputs",
                        help="Output directory for demo images")
    args = parser.parse_args()

    print("=" * 55)
    print("  Camera ISP Pipeline Demo")
    print("=" * 55)

    img = load_or_generate_image(args)
    print(f"[INFO] Image shape: {img.shape}")

    print("\n[1/2] Running full ISP pipeline...")
    demo_full_pipeline(img, save_dir=args.out_dir)

    print("\n[2/2] Running CLAHE industrial demo...")
    demo_clahe_effect_on_dark_image(save_dir=args.out_dir)

    print(f"\n[DONE] All outputs saved to: {args.out_dir}/")
    print("   isp_pipeline_steps.png  - full pipeline steps")
    print("   isp_before_after.png    - before/after comparison")
    print("   clahe_industrial_demo.png - industrial low-light demo")


if __name__ == "__main__":
    main()
