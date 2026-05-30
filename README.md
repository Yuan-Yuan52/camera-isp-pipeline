# 相機 ISP 影像處理管線

從零實作的相機影像信號處理（ISP）管線，僅使用 NumPy 與 OpenCV，不依賴任何 ISP 函式庫。

完整示範從感光元件 RAW 資料到最終顯示影像的每一個處理步驟。

---

## 管線流程

```
RAW Bayer（RGGB）
    │
    ├─ 1. 黑電平校正（Black Level Correction）   去除感測器暗電流偏移
    ├─ 2. Demosaicing（雙線性內插）              從 CFA 重建全解析度 RGB
    ├─ 3. 白平衡（White Balance）               Gray World 自動白平衡 / 手動增益
    ├─ 4. 色彩校正矩陣（CCM）                   修正感測器色域偏移至 sRGB
    ├─ 5. 色調映射（Tone Mapping / Gamma）       Reinhard 或 Gamma 壓縮
    ├─ 6. 降噪（Noise Reduction）               雙邊濾波 / 非局部均值（NLM）
    ├─ 7. 銳化（Sharpening）                    Unsharp Masking
    └─ 8. CLAHE（選用）                         工業現場低光源自適應對比增強
```

---

## 執行結果

### 完整管線步驟視覺化
![管線步驟](outputs/isp_pipeline_steps.png)

### 工業低光源場景 CLAHE 增強效果
![CLAHE 示範](outputs/clahe_industrial_demo.png)

| 全域直方圖均衡 | CLAHE |
|:---:|:---:|
| 均勻區域過度增強、失真明顯 | 對比受限、細節保留完整 |

---

## 核心演算法說明

| 模組 | 演算法 | 關鍵概念 |
|:-----|:-------|:---------|
| Demosaicing | 雙線性內插 | 從 Bayer CFA 對缺失的 R/G/B 像素做雙線性填補 |
| 白平衡 | Gray World | 場景所有色彩的平均值應趨近中性灰 |
| 色調映射 | Reinhard | `out = x / (1 + x)`，軟截斷防止高光飽和 |
| 降噪 | 雙邊濾波 | 同時考慮空間距離與色彩差異，保留邊緣 |
| 降噪 | 非局部均值（NLM）| 全圖尋找相似區塊進行加權平均，效果優於雙邊濾波 |
| 銳化 | Unsharp Masking | `sharp = orig + α × (orig - blurred)` |
| CLAHE | 自適應直方圖均衡 | 限制對比度放大上限，避免噪聲過度放大 |

---

## 與論文研究的連結

本 ISP 管線作為碩士論文研究的延伸實作。

在主系統中，MediaPipe Pose 處理 RTSP 攝影機串流以提取 3D 骨架關鍵點，用於即時搬運姿態辨識。骨架偵測品質高度依賴影像品質——在工業現場常見的強背光、低照度環境下，CLAHE 前處理可提升 MediaPipe 的關鍵點可見度（valid_ratio），降低骨架偵測失敗率。

主系統專案：[skeleton-action-recognition](https://github.com/Yuan-Yuan52/skeleton-action-recognition)

---

## 使用方式

```bash
# 安裝依賴
pip install numpy opencv-python matplotlib

# 用合成影像示範
python src/demo_isp.py --generate_synthetic

# 用自己的照片示範
python src/demo_isp.py --image 你的照片.jpg

# 在程式碼中使用
from src.isp_pipeline import ISPPipeline

isp = ISPPipeline(config={
    "wb_mode": "gray_world",       # 自動白平衡
    "tone_mapping": "reinhard",    # Reinhard 色調映射
    "denoise_mode": "bilateral",   # 雙邊濾波降噪
    "clahe": True,                 # 開啟 CLAHE（低光源場景）
    "clahe_clip": 2.0,
})

output = isp.process_rgb(your_rgb_image)   # 輸入 uint8，輸出 uint8
```

---

## 依賴套件

```
numpy
opencv-python
matplotlib
```

---

## 作者

**顏慶源（Ching-Yuan Yen）**  
國立臺灣大學 光電工程學研究所，2026
