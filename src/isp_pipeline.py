# -*- coding: utf-8 -*-
"""
isp_pipeline.py
===============
從零實作的相機 ISP（Image Signal Processing）管線。
不依賴任何 ISP 函式庫，僅使用 NumPy / OpenCV。

管線順序：
  RAW (Bayer RGGB) → Demosaic → Black Level → White Balance
                   → Color Correction Matrix → Gamma / Tone Mapping
                   → Noise Reduction → Sharpening → Output

作者示範：此管線用於理解從感光元件 RAW 資料到最終影像的每個步驟。
"""

import numpy as np
import cv2


# ─────────────────────────────────────────────────────────────────
# 1. Synthetic RAW Generator（用於測試）
# ─────────────────────────────────────────────────────────────────

def rgb_to_bayer_rggb(rgb: np.ndarray) -> np.ndarray:
    """
    將 RGB 影像轉為模擬的 Bayer RGGB 格式（單通道，每像素只有一個色彩）。

    RGGB 排列（2×2 block）：
      R  G
      G  B

    Args:
        rgb: (H, W, 3) uint8 RGB 影像
    Returns:
        bayer: (H, W) uint16 模擬 Bayer 影像
    """
    h, w = rgb.shape[:2]
    bayer = np.zeros((h, w), dtype=np.uint16)

    # R channel → 偶數行偶數列
    bayer[0::2, 0::2] = rgb[0::2, 0::2, 0].astype(np.uint16)
    # G channel → 偶數行奇數列 + 奇數行偶數列
    bayer[0::2, 1::2] = rgb[0::2, 1::2, 1].astype(np.uint16)
    bayer[1::2, 0::2] = rgb[1::2, 0::2, 1].astype(np.uint16)
    # B channel → 奇數行奇數列
    bayer[1::2, 1::2] = rgb[1::2, 1::2, 2].astype(np.uint16)

    # 加入合理的感測器噪聲（Shot noise + Read noise）
    shot_noise = np.random.poisson(bayer.astype(np.float32) * 0.02).astype(np.uint16)
    read_noise = np.random.normal(0, 3, bayer.shape).astype(np.int32)
    bayer_noisy = np.clip(bayer.astype(np.int32) + shot_noise + read_noise, 0, 1023).astype(np.uint16)
    return bayer_noisy


# ─────────────────────────────────────────────────────────────────
# 2. Black Level Correction
# ─────────────────────────────────────────────────────────────────

def black_level_correction(bayer: np.ndarray,
                            black_level: int = 64,
                            white_level: int = 1023) -> np.ndarray:
    """
    去除感測器的暗電流偏移（Dark Current Offset）。

    公式：pixel_out = (pixel_in - black_level) / (white_level - black_level)

    Args:
        bayer: (H, W) Bayer 影像（10-bit：0-1023）
        black_level: 感測器最小可測亮度（暗電流）
        white_level: 感測器飽和亮度
    Returns:
        (H, W) float32 [0, 1]
    """
    corrected = (bayer.astype(np.float32) - black_level) / (white_level - black_level)
    return np.clip(corrected, 0.0, 1.0)


# ─────────────────────────────────────────────────────────────────
# 3. Demosaicing（Bilinear）
# ─────────────────────────────────────────────────────────────────

def demosaic_bilinear(bayer_norm: np.ndarray) -> np.ndarray:
    """
    雙線性內插 Demosaicing：從 Bayer 排列重建全解析度 RGB。

    原理：對每個色彩通道，用周邊已知像素做雙線性內插填補缺失像素。

    Args:
        bayer_norm: (H, W) float32 [0,1] RGGB Bayer 影像
    Returns:
        rgb: (H, W, 3) float32 [0,1]
    """
    h, w = bayer_norm.shape
    r = np.zeros((h, w), dtype=np.float32)
    g = np.zeros((h, w), dtype=np.float32)
    b = np.zeros((h, w), dtype=np.float32)

    # 直接填入已知像素
    r[0::2, 0::2] = bayer_norm[0::2, 0::2]
    g[0::2, 1::2] = bayer_norm[0::2, 1::2]
    g[1::2, 0::2] = bayer_norm[1::2, 0::2]
    b[1::2, 1::2] = bayer_norm[1::2, 1::2]

    # 雙線性內插核
    kernel_avg = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]], dtype=np.float32) / 4.0
    kernel_x = np.array([[1, 0, 1]], dtype=np.float32) / 2.0
    kernel_cross = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.float32) / 4.0

    r_out = cv2.filter2D(r, -1, kernel_avg)
    g_out = cv2.filter2D(g, -1, kernel_avg)
    b_out = cv2.filter2D(b, -1, kernel_avg)

    # 還原已知像素（避免被平均覆蓋）
    r_mask = np.zeros((h, w), dtype=np.float32)
    r_mask[0::2, 0::2] = 1.0
    r_out = r_out * (1 - r_mask) + r * r_mask

    g_mask = np.zeros((h, w), dtype=np.float32)
    g_mask[0::2, 1::2] = 1.0
    g_mask[1::2, 0::2] = 1.0
    g_out = g_out * (1 - g_mask) + g * g_mask

    b_mask = np.zeros((h, w), dtype=np.float32)
    b_mask[1::2, 1::2] = 1.0
    b_out = b_out * (1 - b_mask) + b * b_mask

    return np.stack([r_out, g_out, b_out], axis=-1).clip(0, 1)


# ─────────────────────────────────────────────────────────────────
# 4. White Balance（Gray World 算法）
# ─────────────────────────────────────────────────────────────────

def white_balance_gray_world(rgb: np.ndarray) -> np.ndarray:
    """
    Gray World 白平衡假設：場景中所有色彩的平均值應趨近於中性灰。

    調整方式：計算各通道平均值，縮放使三通道平均值相等（等於整體平均）。

    Args:
        rgb: (H, W, 3) float32 [0,1]
    Returns:
        (H, W, 3) float32 [0,1]
    """
    mean_r = rgb[:, :, 0].mean()
    mean_g = rgb[:, :, 1].mean()
    mean_b = rgb[:, :, 2].mean()
    mean_all = (mean_r + mean_g + mean_b) / 3.0

    gains = np.array([mean_all / (mean_r + 1e-6),
                      mean_all / (mean_g + 1e-6),
                      mean_all / (mean_b + 1e-6)], dtype=np.float32)

    out = rgb * gains[np.newaxis, np.newaxis, :]
    return out.clip(0, 1)


def white_balance_manual(rgb: np.ndarray,
                          r_gain: float = 1.8,
                          g_gain: float = 1.0,
                          b_gain: float = 1.6) -> np.ndarray:
    """
    手動設定 R/G/B 增益的白平衡（模擬相機 AWB 設定）。

    常見色溫對應增益：
      日光（5500K）: R=1.7, G=1.0, B=1.5
      鎢絲燈（3200K）: R=2.2, G=1.0, B=1.0
    """
    gains = np.array([r_gain, g_gain, b_gain], dtype=np.float32)
    return (rgb * gains).clip(0, 1)


# ─────────────────────────────────────────────────────────────────
# 5. Color Correction Matrix（CCM）
# ─────────────────────────────────────────────────────────────────

def apply_ccm(rgb: np.ndarray, ccm: np.ndarray = None) -> np.ndarray:
    """
    色彩校正矩陣（Color Correction Matrix）：修正感測器色域偏移。

    感測器的光譜響應曲線不等同於人眼（或 sRGB 標準），
    CCM 是一個 3×3 矩陣，將感測器 RGB 轉換為標準色域 RGB。

    Args:
        rgb: (H, W, 3) float32 [0,1]
        ccm: (3, 3) 色彩校正矩陣，若為 None 使用近似 sRGB 矩陣
    Returns:
        (H, W, 3) float32 [0,1]
    """
    if ccm is None:
        # 模擬一個輕微的感測器色偏校正矩陣
        ccm = np.array([
            [ 1.10, -0.05,  0.00],
            [-0.05,  1.08, -0.03],
            [ 0.00, -0.03,  1.10],
        ], dtype=np.float32)

    h, w = rgb.shape[:2]
    flat = rgb.reshape(-1, 3)          # (N, 3)
    corrected = flat @ ccm.T           # (N, 3)
    return corrected.reshape(h, w, 3).clip(0, 1)


# ─────────────────────────────────────────────────────────────────
# 6. Tone Mapping & Gamma Correction
# ─────────────────────────────────────────────────────────────────

def gamma_correction(rgb: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    """
    Gamma 校正：補償顯示器的非線性響應（sRGB 標準 gamma ≈ 2.2）。

    感測器輸出為線性光（linear light），顯示器呈現為 gamma 編碼。
    gamma 編碼公式：out = in^(1/gamma)

    Args:
        rgb: (H, W, 3) float32 [0,1] 線性光
        gamma: 顯示器 gamma 值（sRGB ≈ 2.2）
    Returns:
        (H, W, 3) float32 [0,1] gamma 編碼影像
    """
    return np.power(np.clip(rgb, 0, 1), 1.0 / gamma)


def tone_mapping_reinhard(rgb: np.ndarray, exposure: float = 1.0) -> np.ndarray:
    """
    Reinhard Tone Mapping：將 HDR 線性光映射到顯示器可呈現的範圍。

    公式：out = (in * exposure) / (1 + in * exposure)

    優點：自動防止飽和（軟截斷），保留高光細節。

    Args:
        rgb: (H, W, 3) float32 linear HDR
        exposure: 曝光調整（>1 提亮，<1 壓暗）
    Returns:
        (H, W, 3) float32 [0,1]
    """
    x = rgb * exposure
    return x / (1.0 + x)


# ─────────────────────────────────────────────────────────────────
# 7. Noise Reduction
# ─────────────────────────────────────────────────────────────────

def denoise_bilateral(rgb_uint8: np.ndarray,
                       d: int = 9,
                       sigma_color: float = 75,
                       sigma_space: float = 75) -> np.ndarray:
    """
    雙邊濾波降噪（Bilateral Filter）：保留邊緣的同時平滑噪聲區域。

    原理：不同於高斯濾波只考慮空間距離，雙邊濾波同時考慮像素值差異，
    使邊緣（色彩差異大）不被平滑，而平坦區域（色彩差異小）被去噪。

    Args:
        rgb_uint8: (H, W, 3) uint8
        d: 濾波鄰域直徑
        sigma_color: 色彩空間標準差（越大 = 邊緣越模糊）
        sigma_space: 空間域標準差（越大 = 影響範圍越大）
    Returns:
        (H, W, 3) uint8
    """
    return cv2.bilateralFilter(rgb_uint8, d, sigma_color, sigma_space)


def denoise_nlm(rgb_uint8: np.ndarray,
                h: float = 10,
                template_window: int = 7,
                search_window: int = 21) -> np.ndarray:
    """
    非局部均值降噪（Non-Local Means, NLM）：尋找全圖相似區塊進行加權平均。

    原理：對每個像素，在整張影像中找尋外觀相似的區塊，
    越相似的區塊貢獻越大的權重，形成加權平均。
    效果比雙邊濾波好，但計算量更高。

    Args:
        rgb_uint8: (H, W, 3) uint8
        h: 濾波強度（越大去噪越強但越模糊）
    Returns:
        (H, W, 3) uint8
    """
    return cv2.fastNlMeansDenoisingColored(rgb_uint8, None, h, h,
                                            template_window, search_window)


# ─────────────────────────────────────────────────────────────────
# 8. Sharpening（Unsharp Masking）
# ─────────────────────────────────────────────────────────────────

def sharpen_unsharp_mask(rgb_uint8: np.ndarray,
                          sigma: float = 1.0,
                          strength: float = 1.5) -> np.ndarray:
    """
    Unsharp Masking 銳化：強調影像的高頻細節。

    公式：sharp = original + strength * (original - blurred)

    Args:
        rgb_uint8: (H, W, 3) uint8
        sigma: 高斯模糊的標準差（控制銳化的空間範圍）
        strength: 銳化強度
    Returns:
        (H, W, 3) uint8
    """
    blurred = cv2.GaussianBlur(rgb_uint8, (0, 0), sigma)
    sharp = cv2.addWeighted(rgb_uint8, 1 + strength, blurred, -strength, 0)
    return np.clip(sharp, 0, 255).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────
# 9. CLAHE（工業場景低光源增強）
# ─────────────────────────────────────────────────────────────────

def apply_clahe(rgb_uint8: np.ndarray,
                clip_limit: float = 2.0,
                tile_size: tuple = (8, 8)) -> np.ndarray:
    """
    CLAHE（Contrast Limited Adaptive Histogram Equalization）。

    應用場景：工業現場常見強背光、陰影等對比不均問題。
    CLAHE 在局部區域做直方圖均衡，同時限制對比度放大倍數以避免過度增強。

    用途連結論文：
    本系統評估了 CLAHE 前處理對工業現場 MediaPipe 骨架偵測率的影響，
    在低照度條件下 CLAHE 可提升關節可見度，改善 valid_ratio。

    Args:
        rgb_uint8: (H, W, 3) uint8 BGR/RGB
        clip_limit: 對比度限制閾值（建議 2.0-4.0）
        tile_size: 局部區塊大小
    Returns:
        (H, W, 3) uint8
    """
    lab = cv2.cvtColor(rgb_uint8, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    l_eq = clahe.apply(l)
    lab_eq = cv2.merge([l_eq, a, b])
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)


# ─────────────────────────────────────────────────────────────────
# 10. 完整 ISP 管線
# ─────────────────────────────────────────────────────────────────

class ISPPipeline:
    """
    完整的相機 ISP 管線。

    使用方式：
        isp = ISPPipeline(config)
        rgb_out = isp.process_raw(bayer_raw)
        rgb_out = isp.process_rgb(rgb_in)  # 直接從 RGB 處理（測試用）
    """

    def __init__(self, config: dict = None):
        default_config = {
            "black_level": 64,
            "white_level": 1023,
            "wb_mode": "gray_world",    # "gray_world" | "manual"
            "wb_r_gain": 1.8,
            "wb_b_gain": 1.6,
            "use_ccm": True,
            "tone_mapping": "reinhard", # "reinhard" | "gamma"
            "gamma": 2.2,
            "exposure": 1.0,
            "denoise_mode": "bilateral",# "bilateral" | "nlm" | "none"
            "denoise_h": 10,
            "sharpen": True,
            "sharpen_strength": 1.2,
            "clahe": False,
            "clahe_clip": 2.0,
        }
        self.cfg = {**default_config, **(config or {})}

    def process_raw(self, bayer: np.ndarray) -> np.ndarray:
        """RAW Bayer → 輸出 RGB (uint8)"""
        blc = black_level_correction(bayer, self.cfg["black_level"], self.cfg["white_level"])
        rgb = demosaic_bilinear(blc)
        return self._process_linear_rgb(rgb)

    def process_rgb(self, rgb_uint8: np.ndarray) -> np.ndarray:
        """
        從 RGB uint8 輸入進行後半段 ISP 處理（White Balance → Denoise → Sharpen）。
        適合用於現有相機已輸出 JPEG 的情況（如工業攝影機 RTSP 串流）。
        """
        rgb = rgb_uint8.astype(np.float32) / 255.0
        out = self._process_linear_rgb(rgb)
        return out

    def _process_linear_rgb(self, rgb: np.ndarray) -> np.ndarray:
        """線性 RGB [0,1] → 輸出 uint8"""
        # White Balance
        if self.cfg["wb_mode"] == "gray_world":
            rgb = white_balance_gray_world(rgb)
        elif self.cfg["wb_mode"] == "manual":
            rgb = white_balance_manual(rgb, self.cfg["wb_r_gain"], 1.0, self.cfg["wb_b_gain"])

        # Color Correction
        if self.cfg["use_ccm"]:
            rgb = apply_ccm(rgb)

        # Tone Mapping
        if self.cfg["tone_mapping"] == "reinhard":
            rgb = tone_mapping_reinhard(rgb, self.cfg["exposure"])
        else:
            rgb = gamma_correction(rgb, self.cfg["gamma"])

        # → uint8
        rgb_u8 = (rgb * 255).clip(0, 255).astype(np.uint8)

        # Denoise
        if self.cfg["denoise_mode"] == "bilateral":
            rgb_u8 = denoise_bilateral(rgb_u8)
        elif self.cfg["denoise_mode"] == "nlm":
            rgb_u8 = denoise_nlm(rgb_u8, self.cfg["denoise_h"])

        # Sharpening
        if self.cfg["sharpen"]:
            rgb_u8 = sharpen_unsharp_mask(rgb_u8, strength=self.cfg["sharpen_strength"])

        # CLAHE（選用，工業低光源場景）
        if self.cfg["clahe"]:
            rgb_u8 = apply_clahe(rgb_u8, self.cfg["clahe_clip"])

        return rgb_u8
