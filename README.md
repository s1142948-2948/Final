# 智慧文件掃描系統

影像處理課程期末專題。從手機照片出發，依序完成紙張邊緣偵測、透視校正、去除手指、歪斜校正、光照補償和黑白化，輸出乾淨的掃描檔。

## 安裝

```bash
pip install -r requirements.txt
```

需要 Python 3.8 以上。請安裝 `opencv-python`，不要裝 `opencv-python-headless`（headless 版沒有視窗功能，角點 GUI 無法使用）。

## 檔案結構

| 檔案 | 內容 |
|---|---|
| `scanner.py` | 核心影像處理：①～⑨ 主流程、去除手指、歪斜校正（不含視窗） |
| `gui.py` | 手動調整角點的視窗介面 |
| `main.py` | 命令列主程式：單張或批次處理、輸出 PDF |
| `experiments.py` | 報告用實驗：自動產生比較圖與數據表 |

## 使用方式

```bash
# 自動處理；偵測不到紙張時會自動開啟角點調整視窗
python main.py 照片.jpg

# 每張都先確認、微調角點，處理完顯示結果（Demo 推薦）
python main.py 照片.jpg --manual --show

# 整個資料夾批次處理，合併成一個 PDF
python main.py 照片資料夾 -o output --pdf 全部.pdf

# 輸出每一步的中間影像、總覽圖與 info.json（寫報告用）
python main.py 照片.jpg --save-steps

# 灰階 / 彩色模式
python main.py 照片.jpg --mode gray
python main.py 照片.jpg --mode color
```

### 角點調整視窗操作

| 操作 | 功能 |
|---|---|
| 滑鼠左鍵拖曳 | 移動角點（拖曳時左上或右上會出現放大鏡） |
| Enter 或空白鍵 | 確認 |
| `r` | 重設為自動偵測的位置 |
| `p` | 預覽校正結果 |
| Esc | 取消（改用自動結果，沒有自動結果時用整張圖） |

框線變紅表示四個點不是凸四邊形，這時無法確認。

### 全部參數

| 參數 | 說明 | 預設 |
|---|---|---|
| `-o` | 輸出資料夾 | `output` |
| `--mode` | `bw` 黑白 / `gray` 灰階 / `color` 彩色 | `bw` |
| `--threshold` | 二值化方法：`adaptive` / `otsu` / `global` | `adaptive` |
| `--interp` | 透視校正內插法：`nearest` / `linear` / `cubic` | `cubic` |
| `--manual` | 每張都開角點視窗 | 關 |
| `--no-gui` | 完全不開視窗 | 關 |
| `--no-finger` | 關閉去除手指 | 開 |
| `--no-deskew` | 關閉歪斜校正 | 開 |
| `--no-shadow` | 關閉光照補償 | 開 |
| `--save-steps` | 輸出中間步驟 | 關 |
| `--pdf 檔名` | 合併輸出 PDF（需要 Pillow） | — |
| `--show` | 處理完顯示結果 | 關 |

## 報告用實驗

```bash
python experiments.py                       # 全部使用合成資料（有標準答案，可以量化）
python experiments.py --image 你的照片.jpg   # 實驗 2、5、6 改用你的照片
```

結果輸出到 `results/`：

| 檔案 | 內容 | 章節 |
|---|---|---|
| `demo_overview.jpg` | 完整流程 8 格總覽圖 | — |
| `exp1_corners.csv` | 30 張合成照片的角點偵測成功率，以及次像素精修前後的誤差 | CH09、CH13 |
| `exp2_threshold.jpg` | global / Otsu / adaptive × 有無光照補償，共 6 種組合 | CH03、CH09 |
| `exp3_deskew.csv` | 霍夫法和投影法的角度誤差與耗時 | CH09、CH04 |
| `exp4_finger.jpg/.csv` | 去除手指：TELEA / NS / 本專題作法的 PSNR | CH07 |
| `exp5_interp.jpg/.csv` | 最近鄰 / 雙線性 / 雙立方內插的畫質與耗時 | CH04 |
| `exp6_compression.csv` | BMP / PNG / JPEG 檔案大小 | CH01、CH12 |

合成資料的參考結果（OpenCV 4.10；不同版本的 inpaint 實作略有差異，數字會稍有不同）：
- 角點偵測：30/30 成功；平均誤差 4.35 px → 次像素精修後 0.38 px
- 歪斜校正：霍夫法平均誤差 0.04°，投影法約 0°
- 去除手指 PSNR：有手指 27.4 dB → TELEA 31.1 dB、NS 30.1 dB、本專題作法 31.7 dB
  （看 `exp4_finger.jpg` 更明顯：直接 inpaint 會把旁邊的字拖成黑色條紋）
- 黑白結果：BMP 2037 KB、PNG 81 KB、JPEG(q90) 435 KB

`samples/sample_photo.jpg` 是一張合成的測試照片（有透視、陰影、手指），可以直接試跑：
`python main.py samples/sample_photo.jpg --manual --show`

## 處理流程與課程章節對應

| 步驟 | 函式 | 技術 | 章節 |
|---|---|---|---|
| ① 縮圖 | `resize_for_detection` | 下取樣、`INTER_AREA` | CH03、CH04 |
| ② 前處理 | `preprocess` | 灰階、閉合去文字、高斯濾波 | CH08、CH10、CH05 |
| ③ 邊緣 | `detect_edges` | Canny、膨脹 | CH09、CH10 |
| ④ 角點 | `find_document_corners`、`refine_corners` | 輪廓、凸包、多邊形近似、Otsu 備援、`cornerSubPix` | CH13、CH09 |
| (A) 手動調整 | `gui.CornerEditor` | 滑鼠回呼、繪圖、ROI 放大鏡 | CH02 |
| ⑤ 透視校正 | `warp_perspective` | 透視轉換、反向映射、內插 | CH04 |
| (C) 去除手指 | `detect_finger_mask`、`remove_fingers` | YCrCb 膚色、連通元、閉合 + inpaint 填色 | CH08、CH13、CH07 |
| (B) 歪斜校正 | `deskew` | 形態學連字成行、霍夫直線、投影輪廓、旋轉 | CH10、CH09、CH04 |
| ⑥ 光照補償 | `remove_shadow` | f = i·r，膨脹 + 中值濾波估計背景 | CH03、CH10、CH05 |
| ⑥ 增強 | `gamma_correct`、`unsharp_mask` | 伽瑪矯正、非銳化遮罩 | CH05 |
| ⑦ 二值化 | `binarize` | 全域 / Otsu / 適應性閥值 | CH09 |
| ⑧ 後處理 | `postprocess` | 中值濾波、連通元去雜點與邊框 | CH05、CH13 |
| ⑨ 輸出 | `save_result`、`save_pdf` | PNG / JPEG / PDF | CH01、CH12 |

## 調整參數的建議

- **找不到紙張**：深色桌面配白紙效果最好。白紙放在白桌上幾乎一定會失敗，這時用 `--manual`。
- **黑白結果太細或斷字**：調小 `ScanOptions.adaptive_C`（預設 10）；有雜點時調大。
- **手指誤判**（例如紙上有膚色的照片碰到邊緣）：加上 `--no-finger`。膚色範圍在 `detect_finger_mask` 中。
- **歪斜校正轉錯**：只處理 ±15° 以內。90° 或 180° 的轉向需要辨識文字方向，不在本專題範圍內。

## 已知限制

- 手指蓋住的文字不存在於照片中，只能補成白紙，無法還原。
- 紙張彎曲（例如書本中縫）無法用單一透視轉換拉平。
- 紙張和背景顏色接近時，自動偵測會失敗，需要手動調整角點。

## 網頁版（GitHub Pages）

`index.html` 用 Pyodide 在瀏覽器裡直接執行 `scanner.py`，照片不會上傳到伺服器。
第一次開啟需下載 Python 與 OpenCV，請稍候。`experiments.py` 只能在電腦上執行。

本機測試：`python -m http.server`，再開 http://localhost:8000
