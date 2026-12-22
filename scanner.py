"""
scanner.py — 智慧文件掃描系統：核心影像處理模組（不含視窗介面）

處理流程與課程章節對應：
  ① 讀檔與縮圖 ............ CH02 imread、CH03 取樣、CH04 影像縮放
  ② 前處理 ................ CH08 灰階轉換、CH10 閉合、CH05 高斯濾波
  ③ 邊緣偵測 .............. CH09 Canny、CH10 膨脹
  ④ 找出四個角點 .......... CH13 輪廓搜尋 / 多邊形近似 / 凸包 / 角點精修、CH09 Otsu
  (A) 手動調整角點 ......... 見 gui.py（CH02 滑鼠事件與繪圖）
  ⑤ 透視校正 .............. CH04 透視轉換、反向映射、內插法
  (C) 去除手指 ............ CH08 YCrCb 膚色、CH13 連通元標記、CH07 影像補繪
  (B) 自動校正歪斜 ......... CH09 霍夫直線、CH10 形態學、CH04 影像旋轉
  ⑥ 光照補償與增強 ........ CH03 影像形成模型 f = i·r、CH05 伽瑪矯正 / 非銳化遮罩
  ⑦ 二值化 ................ CH09 全域閥值 / Otsu / 適應性閥值
  ⑧ 後處理 ................ CH05 中值濾波、CH13 連通元標記
  ⑨ 輸出 .................. CH01 影像檔案格式、CH12 影像壓縮

需求：Python 3.8+、opencv-python 4.x、numpy；輸出 PDF 需要 Pillow
"""
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass

import cv2
import numpy as np


# =============================================================================
# 共用工具
# =============================================================================
def imread(path, flags=cv2.IMREAD_COLOR):
    """可讀取中文路徑的 imread（Windows 上 cv2.imread 不支援非 ASCII 路徑）。"""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, flags)
    if img is None:
        raise FileNotFoundError(f"無法讀取影像：{path}")
    return img


def imwrite(path, img, params=None):
    """可寫入中文路徑的 imwrite，依副檔名決定格式（CH01 1-4）。"""
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img, params or [])
    if not ok:
        raise IOError(f"無法寫入影像：{path}")
    buf.tofile(path)


def odd(n):
    """濾波器 / 結構元素大小須為奇數。"""
    n = max(1, int(round(n)))
    return n if n % 2 else n + 1


def to_bgr(img):
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


def order_points(pts):
    """
    把 4 個點排成 左上、右上、右下、左下（順時針）。
    作法：以重心為原點依角度排序，再把 x+y 最小的點（左上）轉到第一個。
    比「x+y / y−x」法穩定，紙張旋轉接近 45° 時也不會排錯。
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)


@contextmanager
def _timed(store, name):
    t0 = time.perf_counter()
    yield
    store[name] = round((time.perf_counter() - t0) * 1000, 1)   # 毫秒


# =============================================================================
# ① 縮圖（CH03 下取樣、CH04 影像縮放）
# =============================================================================
def resize_for_detection(img, height=500):
    """角點偵測在小圖上做（快、且紙上細節不會干擾），回傳 (小圖, 縮放比例)。"""
    ratio = height / img.shape[0]
    if ratio >= 1:
        return img.copy(), 1.0
    small = cv2.resize(img, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    return small, ratio


# =============================================================================
# ② 前處理
# =============================================================================
def preprocess(small, close_k=9, close_iter=2, blur_k=5):
    """
    灰階（CH08 8-3-1）→ 閉合把紙上的文字抹掉（CH10 10-3-2）→ 高斯濾波去雜訊（CH05 5-4-3）。
    閉合 = 先膨脹再侵蝕：亮背景上「比結構元素小的暗東西」（文字）會被填平，
    只剩下白紙與背景的大範圍邊界。
    """
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8),
                              iterations=close_iter)
    blur = cv2.GaussianBlur(closed, (blur_k, blur_k), 0)
    return gray, closed, blur


# =============================================================================
# ③ 邊緣偵測
# =============================================================================
def detect_edges(blur, low=50, high=150):
    """Canny（CH09 9-2-2）後膨脹（CH10 10-3-1），把斷開的紙張邊緣接起來。"""
    edges = cv2.Canny(blur, low, high)
    return cv2.dilate(edges, np.ones((3, 3), np.uint8))


# =============================================================================
# ④ 找出四個角點
# =============================================================================
def _quad_from_contour(contour, min_area, max_area):
    """
    凸包（CH13 13-5-3）→ 多邊形近似（CH13 13-5-1）。
    先取凸包：手指壓在紙邊造成的凹陷會被「撐平」，邊緣斷開時也能圍成封閉區域。
    approxPolyDP 的容許誤差從 2% 周長開始，逐步放寬直到剛好得到 4 個點。
    """
    hull = cv2.convexHull(contour)
    area = cv2.contourArea(hull)
    if area < min_area or area > max_area:
        return None
    peri = cv2.arcLength(hull, True)
    for eps in (0.02, 0.03, 0.04, 0.05, 0.06, 0.08):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            if cv2.isContourConvex(approx) and cv2.contourArea(approx) >= min_area:
                return approx.reshape(4, 2).astype(np.float32)
            return None
        if len(approx) < 4:
            return None
    return None


def find_document_corners(edges, blur, min_area_ratio=0.2, max_area_ratio=0.98):
    """
    方法 1：Canny 邊緣圖找輪廓（CH13 13-3），依凸包面積由大到小嘗試前 5 個。
    方法 2：Otsu 閥值化（CH09 9-5）分出「比背景亮的紙」，取最大輪廓。
    回傳 (角點 or None, 使用的方法)。
    """
    h, w = edges.shape[:2]
    min_area, max_area = min_area_ratio * h * w, max_area_ratio * h * w

    cnts = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2]   # 相容 OpenCV 3/4
    cnts = sorted(cnts, key=lambda c: cv2.contourArea(cv2.convexHull(c)), reverse=True)[:5]
    for c in cnts:
        q = _quad_from_contour(c, min_area, max_area)
        if q is not None:
            return order_points(q), "canny"

    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    if cnts:
        q = _quad_from_contour(max(cnts, key=cv2.contourArea), min_area, max_area)
        if q is not None and _paper_contrast_ok(blur, q):
            return order_points(q), "otsu"
    return None, "failed"


def _paper_contrast_ok(gray, quad, min_diff=30, min_outside=0.05):
    """
    檢查 Otsu 找到的四邊形是不是真的「亮紙放在暗背景上」：
    內部平均亮度要比外部高 min_diff 以上，且外部至少占畫面 5%。
    整張照片都是紙（沒有背景）時，Otsu 只會切出雜訊，這裡會把它擋下來。
    """
    m = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(m, [np.int32(np.round(quad))], 255)
    outside = m == 0
    if outside.mean() < min_outside:
        return False
    return float(gray[m > 0].mean()) - float(gray[outside].mean()) >= min_diff


def refine_corners(img, pts, win=None):
    """
    次像素角點精修（CH13 13-6 角點偵測）：在「原圖」上用 cornerSubPix 把角點吸附到真正的紙角。
    原因：角點是在縮圖、而且是膨脹後的邊緣上找的，會往外偏 1～2 個縮圖像素，
    放大回原圖就偏了好幾個像素，透視校正後邊緣會多出一條桌面。
    合成照片實測：平均角點誤差 4.33 px → 0.38 px。
    精修後移動太多（例如紙角被手指擋住）就保留原本的點。
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if win is None:
        win = max(5, int(11 * max(gray.shape) / 2000))
    p = np.float32(pts).reshape(-1, 1, 2).copy()
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.01)
    cv2.cornerSubPix(gray, p, (win, win), (-1, -1), crit)
    p = p.reshape(4, 2)
    moved = np.linalg.norm(p - np.float32(pts).reshape(4, 2), axis=1)
    return np.where((moved < 2 * win)[:, None], p, np.float32(pts).reshape(4, 2))


def draw_corners(img, pts, color=(0, 255, 0)):
    """把偵測到的四邊形畫出來（CH02 2-5 繪圖），報告用。"""
    vis = to_bgr(img).copy()
    p = order_points(pts).astype(np.int32)
    t = max(2, img.shape[0] // 250)
    cv2.polylines(vis, [p], True, color, t, cv2.LINE_AA)
    for (x, y), name in zip(p, ["TL", "TR", "BR", "BL"]):
        cv2.circle(vis, (int(x), int(y)), t * 4, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(vis, name, (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5 * t / 2, (0, 0, 255), max(1, t // 2), cv2.LINE_AA)
    return vis


# =============================================================================
# ⑤ 透視校正（CH04 4-5）
# =============================================================================
INTERP = {"nearest": cv2.INTER_NEAREST, "linear": cv2.INTER_LINEAR, "cubic": cv2.INTER_CUBIC}


def warp_perspective(img, pts, interp="cubic"):
    """
    四對控制點 → 3×3 透視轉換矩陣 → warpPerspective。
    OpenCV 內部採用反向映射（CH04 4-2），輸出影像不會有破洞；
    內插法可選最近鄰 / 雙線性 / 雙立方（CH04 4-3）。
    輸出寬 = 上下兩邊較長者，高 = 左右兩邊較長者。
    """
    tl, tr, br, bl = order_points(pts)
    W = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    H = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    W, H = max(W, 10), max(H, 10)
    dst = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    M = cv2.getPerspectiveTransform(np.float32([tl, tr, br, bl]), dst)
    out = cv2.warpPerspective(img, M, (W, H), flags=INTERP[interp], borderMode=cv2.BORDER_REPLICATE)
    return out, M


# =============================================================================
# (C) 去除手指
# =============================================================================
def detect_finger_mask(page, min_area_ratio=0.002, max_area_ratio=0.3):
    """
    1. 膚色偵測（CH08 8-2-5 YCrCb、CH13 13-8）：Cr∈[133,173]、Cb∈[77,127]
    2. 同時要求 HSV 飽和度 ≥ 40，避免暖色燈光下的白紙被誤判
    3. 斷開去雜點、閉合補洞（CH10）
    4. 連通元標記（CH13 13-2）：手指一定從紙張外伸進來 → 只保留碰到影像邊界的區塊
    5. 膨脹（CH10），連同手指邊緣與陰影一起蓋掉
    回傳 (遮罩, 是否可信)。膚色面積超過頁面 30% 時判定為誤判（例如整張紙偏黃），不處理。
    """
    h, w = page.shape[:2]
    s = max(h, w) / 1000.0                              # 依解析度調整核大小
    ycrcb = cv2.cvtColor(page, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(page, cv2.COLOR_BGR2HSV)
    skin = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
    skin = cv2.bitwise_and(skin, cv2.inRange(hsv[:, :, 1], 40, 255))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((odd(5 * s),) * 2, np.uint8))
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((odd(15 * s),) * 2, np.uint8))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(skin, connectivity=8)
    keep = np.zeros(n, bool)
    m = 2
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        touches = x <= m or y <= m or x + bw >= w - m or y + bh >= h - m
        keep[i] = touches and area >= min_area_ratio * h * w
    mask = np.where(keep[labels], 255, 0).astype(np.uint8)

    if np.count_nonzero(mask) > max_area_ratio * h * w:
        return np.zeros_like(mask), False
    if mask.any():
        k = odd(15 * s)
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return mask, True


def paper_fill(page, mask, work=400):
    """
    估計「被手指擋住的那塊紙」原本的顏色與光照：
      1. 縮小到最長邊 400 px（CH04），文字變得很細
      2. 閉合（CH10）把文字抹掉，只剩紙張顏色與光照
      3. 在縮圖上 inpaint（CH07 7-8）補遮罩區域，得到平滑延續的紙張亮度
      4. 高斯模糊後放大回原尺寸
    手指剛好在亮暗交界時，填補色也會跟著漸變，不會出現一塊突兀的色塊。
    """
    h, w = page.shape[:2]
    f = min(1.0, work / max(h, w))
    sp = cv2.resize(page, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    sm = cv2.resize(mask, (sp.shape[1], sp.shape[0]), interpolation=cv2.INTER_NEAREST)
    k = np.ones((5, 5), np.uint8)
    paper = cv2.morphologyEx(sp, cv2.MORPH_CLOSE, k)
    paper = cv2.inpaint(paper, cv2.dilate(sm, k, iterations=2), 7, cv2.INPAINT_TELEA)
    paper = cv2.GaussianBlur(paper, (0, 0), 2)
    return cv2.resize(paper, (w, h), interpolation=cv2.INTER_LINEAR)


def remove_fingers(page, mask):
    """
    依區域大小選擇修補方式：
      小區域 → cv2.inpaint（TELEA，CH07 7-8）從周圍擴散補起來
      大區域 → 直接 inpaint 大洞會把附近的字拖成一片灰色污痕，
               改用 paper_fill() 估計出的紙張顏色填滿，再只對邊界一圈做 inpaint，讓接縫自然
    注意：手指蓋住的文字不在照片裡，任何方法都無法還原，只能補成白紙。
    """
    h, w = page.shape[:2]
    s = max(h, w) / 1000.0
    small_area = 1500 * s * s
    seam_k = np.ones((odd(9 * s),) * 2, np.uint8)

    out = page.copy()
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    fix = np.zeros_like(mask)
    big = np.zeros_like(mask)
    for i in range(1, n):
        comp = np.where(labels == i, 255, 0).astype(np.uint8)
        if stats[i, cv2.CC_STAT_AREA] < small_area:
            fix |= comp
        else:
            big |= comp
            fix |= cv2.dilate(comp, seam_k) & ~cv2.erode(comp, seam_k)   # 邊界帶
    if big.any():
        fill = paper_fill(page, big)
        out[big > 0] = fill[big > 0]
    if fix.any():
        out = cv2.inpaint(out, fix, max(3, int(5 * s)), cv2.INPAINT_TELEA)
    return out


# =============================================================================
# (B) 自動校正歪斜
# =============================================================================
def _text_mask(gray):
    """文字 = 白、背景 = 黑（適應性閥值 CH09 9-6，不怕陰影）。"""
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 25, 15)


def _work_gray(img, width=1000):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if gray.shape[1] > width:
        f = width / gray.shape[1]
        gray = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return gray


def estimate_skew_hough(gray, max_angle=15.0, min_lines=5):
    """
    方法 A：水平長條結構元素做閉合（CH10），讓同一行的字黏成一條粗線，
    再以 Canny + HoughLinesP（CH09 9-3）量文字行角度。
    只取 ±max_angle 內的線（排除表格直線），以線段長度加權中位數為結果。
    回傳讓文字變水平所需的旋轉角度（度，逆時針為正）；找不到回傳 None。
    """
    h, w = gray.shape
    bw = _text_mask(gray)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 40), 3))
    lines_img = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k)
    edges = cv2.Canny(lines_img, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 1800, threshold=80,
                            minLineLength=w // 5, maxLineGap=20)
    if lines is None:
        return None
    angles, weights = [], []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):          # 相容不同 OpenCV 版本的輸出形狀
        a = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(a) <= max_angle:
            angles.append(a)
            weights.append(np.hypot(x2 - x1, y2 - y1))
    if len(angles) < min_lines:
        return None
    order = np.argsort(angles)
    a, wts = np.array(angles)[order], np.array(weights)[order]
    return float(a[np.searchsorted(np.cumsum(wts), wts.sum() / 2)])


def estimate_skew_projection(gray, max_angle=15.0, min_gain=1.02):
    """
    方法 B：投影輪廓法。旋轉不同角度後計算每列黑點數（水平投影），
    文字行越水平，投影越尖銳；以相鄰列差值平方和當分數。先 1° 粗搜、再 0.1° 細搜。
    分數比不轉時高不到 2% → 判定為沒有明顯文字行，回傳 None（避免把空白頁亂轉）。
    """
    bw = _text_mask(gray)
    if np.count_nonzero(bw) < 0.005 * bw.size:
        return None
    h, w = bw.shape
    c = (w / 2, h / 2)

    def score(a):
        M = cv2.getRotationMatrix2D(c, a, 1.0)
        rot = cv2.warpAffine(bw, M, (w, h), flags=cv2.INTER_NEAREST)
        proj = rot.sum(axis=1, dtype=np.float64)
        return np.sum(np.diff(proj) ** 2)

    coarse = np.arange(-max_angle, max_angle + 0.01, 1.0)
    best = coarse[int(np.argmax([score(a) for a in coarse]))]
    fine = np.arange(best - 1, best + 1.001, 0.1)
    scores = [score(a) for a in fine]
    best = float(fine[int(np.argmax(scores))])
    if max(scores) < min_gain * score(0.0):
        return None
    return best


def rotate_keep_all(img, angle, border=None):
    """以中心旋轉（CH04 4-4-2），放大畫布避免四角被裁掉，以紙張背景色補邊。"""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    if border is None:
        ch = img.shape[2] if img.ndim == 3 else 1
        edge = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]).reshape(-1, ch)
        border = tuple(int(v) for v in np.median(edge, axis=0))
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def deskew(img, max_angle=15.0, min_correction=0.2, method="auto"):
    """
    method = "hough" / "projection" / "auto"（先霍夫，失敗再用投影）。
    角度估計在寬 1000 px 的縮圖上做，旋轉在原圖上做。
    小於 min_correction 度就不轉，避免無謂的內插模糊。回傳 (影像, 角度)。
    """
    gray = _work_gray(img)
    angle = None
    if method in ("hough", "auto"):
        angle = estimate_skew_hough(gray, max_angle)
    if angle is None and method in ("projection", "auto"):
        angle = estimate_skew_projection(gray, max_angle)
    if angle is None or abs(angle) < min_correction:
        return img.copy(), 0.0
    return rotate_keep_all(img, angle), angle


# =============================================================================
# ⑥ 光照補償與增強
# =============================================================================
def estimate_background(channel, work_width=800, dilate_k=7, median_k=21):
    """
    估計打光函數 i(x, y)（CH03 3-4）：
    膨脹（CH10）把暗的文字抹掉 → 大核中值濾波（CH05 5-4-7）平滑 → 得到只有光照的背景。
    在縮圖上計算再放大回原尺寸：速度快，而且核大小不受照片解析度影響。
    """
    h, w = channel.shape
    f = min(1.0, work_width / w)
    small = cv2.resize(channel, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else channel
    bg = cv2.dilate(small, np.ones((dilate_k, dilate_k), np.uint8))
    bg = cv2.medianBlur(bg, median_k)
    return cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)


def remove_shadow(img):
    """
    影像形成模型 f = i · r（CH03 3-4）→ 反射係數 r = f / i。
    除以背景亮度後，陰影與光照不均被消除，紙張變成均勻的白色。
    灰階與彩色皆可（彩色時三通道分別處理，CH08 8-4-3 的作法）。
    """
    if img.ndim == 2:
        bg = estimate_background(img)
        return cv2.divide(img, bg, scale=255), bg
    chans, bgs = [], []
    for c in cv2.split(img):
        bg = estimate_background(c)
        chans.append(cv2.divide(c, bg, scale=255))
        bgs.append(bg)
    return cv2.merge(chans), cv2.merge(bgs)


def remove_shadow_color(img):
    """
    彩色版光照補償：只用白紙（低飽和度、不太暗）的像素估計光照，
    三個通道乘上同一個增益，大面積色塊（國旗、印章、照片）不會褪色。
    """
    h, w = img.shape[:2]
    f = min(1.0, 500 / max(h, w))
    small = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    v = cv2.dilate(hsv[:, :, 2], np.ones((7, 7), np.uint8)).astype(np.float32)   # 蓋掉細字
    paper = ((hsv[:, :, 1] < 70) & (v > 80)).astype(np.float32)
    num = cv2.GaussianBlur(v * paper, (0, 0), 25)
    den = cv2.GaussianBlur(paper, (0, 0), 25)
    fallback = float(np.percentile(v, 90))
    light = np.where(den > 0.05, num / np.maximum(den, 1e-6), fallback).astype(np.float32)
    light = cv2.resize(light, (w, h), interpolation=cv2.INTER_LINEAR)
    gain = np.clip(245.0 / np.maximum(light, 1), 1.0, 2.0)
    out = cv2.multiply(img.astype(np.float32), cv2.merge([gain] * 3))
    bg = np.clip(light, 0, 255).astype(np.uint8)
    return np.clip(out, 0, 255).astype(np.uint8), bg


def gamma_correct(img, gamma):
    """伽瑪矯正（CH05 5-2-2）：γ > 1 變暗。光照補償後紙張 = 255 不受影響，只會讓字更黑。"""
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).clip(0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def unsharp_mask(img, k=0.8, sigma=None):
    """非銳化遮罩（CH05 5-4-6）：g = f + k·(f − 模糊(f))。"""
    if sigma is None:
        sigma = max(1.0, max(img.shape[:2]) / 1500)
    blur = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1 + k, blur, -k, 0)


def apply_clahe(gray, clip=2.0, tiles=8):
    """局部直方圖等化（CH05 5-3-2 的延伸）。"""
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(gray)


# =============================================================================
# ⑦ 二值化（CH09）
# =============================================================================
def binarize(gray, method="adaptive", block=None, C=15, global_t=127):
    """
    global   ：固定閥值（CH09 9-5）
    otsu     ：Otsu 自動閥值（CH09 9-5）
    adaptive ：適應性閥值（CH09 9-6），依局部區域的高斯加權平均決定閥值
    區塊大小預設約為頁寬的 1/50（須為奇數）。
    """
    if method == "global":
        return cv2.threshold(gray, global_t, 255, cv2.THRESH_BINARY)[1]
    if method == "otsu":
        return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    if block is None:
        block = odd(max(11, gray.shape[1] // 50))
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block, C)


# =============================================================================
# ⑧ 後處理
# =============================================================================
def postprocess(bw, median=True, min_area=None, border=0.005):
    """
    中值濾波（CH05 5-4-7）去除椒鹽雜點；
    連通元標記（CH13 13-2）刪除：
      1. 面積過小的黑點（比形態學精準，不會吃掉標點符號）
      2. 貼著影像邊界、又細又長的黑線（紙張邊緣或桌面殘留，歪斜校正後可能是斜的）
    最後把最外圍 0.5% 設為白色。
    """
    out = cv2.medianBlur(bw, 3) if median else bw.copy()
    h, w = out.shape[:2]
    d = min(h, w)
    if min_area is None:
        min_area = max(3, int((w / 1000.0) ** 2 * 6))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(255 - out, connectivity=8)
    x, y, bw_, bh_, area = (stats[:, i] for i in range(5))
    near = int(0.02 * d)
    touches = (x <= near) | (y <= near) | (x + bw_ >= w - near) | (y + bh_ >= h - near)
    length = np.maximum(bw_, bh_)
    thin_line = touches & (length > 0.15 * d) & (area / np.maximum(length, 1) < 0.01 * d + 2)
    remove = (area < min_area) | thin_line
    remove[0] = False                                       # 0 號是白色背景
    out[remove[labels]] = 255
    m = int(round(border * d))
    if m > 0:
        out[:m, :] = 255
        out[-m:, :] = 255
        out[:, :m] = 255
        out[:, -m:] = 255
    return out


# =============================================================================
# ⑨ 輸出
# =============================================================================
def save_result(path, img, jpeg_quality=90):
    """PNG 為無損壓縮，黑白文件壓縮率很高；彩色照片建議 JPEG（CH12）。"""
    ext = os.path.splitext(path)[1].lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality] if ext in (".jpg", ".jpeg") else []
    imwrite(path, img, params)


def save_pdf(images, path, page_width_inch=8.27):
    """多張結果合併成一個 PDF，頁寬設為 A4（8.27 吋）。需要 Pillow。"""
    from PIL import Image
    pages = []
    for img in images:
        pil = Image.fromarray(img) if img.ndim == 2 else Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        pages.append(pil.convert("L") if img.ndim == 2 else pil.convert("RGB"))
    dpi = max(72, pages[0].width / page_width_inch)
    pages[0].save(path, "PDF", resolution=dpi, save_all=True, append_images=pages[1:])


def make_overview(items, cols=4, cell=(300, 400), label_h=30):
    """把 (標題, 影像) 排成一張總覽圖，報告與簡報用。標題請用英文（putText 不支援中文）。"""
    cw, ch = cell
    cells = []
    for label, img in items:
        img = to_bgr(img)
        f = min(cw / img.shape[1], ch / img.shape[0])
        r = cv2.resize(img, (max(1, int(img.shape[1] * f)), max(1, int(img.shape[0] * f))),
                       interpolation=cv2.INTER_AREA)
        tile = np.full((ch + label_h, cw, 3), 235, np.uint8)
        y0, x0 = label_h + (ch - r.shape[0]) // 2, (cw - r.shape[1]) // 2
        tile[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
        tile[:label_h] = (60, 60, 60)
        cv2.putText(tile, label, (8, label_h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(tile, (0, 0), (cw - 1, ch + label_h - 1), (180, 180, 180), 1)
        cells.append(tile)
    while len(cells) % cols:
        cells.append(np.full_like(cells[0], 255))
    rows = [np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)]
    return np.vstack(rows)


# =============================================================================
# 完整流程
# =============================================================================
@dataclass
class ScanOptions:
    mode: str = "bw"               # bw 黑白 / gray 灰階 / color 彩色
    threshold: str = "adaptive"    # adaptive / otsu / global
    interp: str = "cubic"          # nearest / linear / cubic
    detect_height: int = 500       # 角點偵測用的縮圖高度
    canny_low: int = 50
    canny_high: int = 150
    manual: str = "auto"           # auto：偵測失敗才開 GUI；always：每張都開；never：不開
    refine: bool = True            # 次像素角點精修
    remove_finger: bool = True
    deskew: bool = True
    max_skew: float = 15.0
    shadow: bool = True            # 光照補償
    gamma: float = 1.5             # 灰階模式：讓字更黑
    sharpen: float = 0.8           # 灰階 / 彩色模式：非銳化遮罩強度
    denoise: bool = True           # 黑白模式：後處理去雜點
    adaptive_C: int = 10           # 適應性閥值的 C：越小筆畫越粗、越完整，但雜點也越多
    block: int = 0                 # 適應性閥值的區塊大小（奇數），0 = 自動（約頁寬 1/50）
    upscale: float = 1.0           # 二值化前先放大的倍數（雙立方內插），2 可讓字的邊緣更平滑
    rotate: int = 0                # 最後再順時針旋轉 0 / 90 / 180 / 270 度（照片拍成橫的時候用）


def scan(img, opts=None, corner_editor=None):
    """
    執行完整掃描流程。
      img           : BGR 照片
      opts          : ScanOptions
      corner_editor : 函式 f(照片, 初始角點 or None) -> 角點 or None，通常傳入 gui.edit_corners
    回傳 (結果影像, 各步驟影像 dict, 資訊 dict)
    """
    opts = opts or ScanOptions()
    steps, info = {}, {"time_ms": {}}
    T = info["time_ms"]
    steps["01_input"] = img

    with _timed(T, "1_resize"):
        small, ratio = resize_for_detection(img, opts.detect_height)
    with _timed(T, "2_preprocess"):
        _, _, blur = preprocess(small)
    steps["02_preprocess"] = blur
    with _timed(T, "3_edges"):
        edges = detect_edges(blur, opts.canny_low, opts.canny_high)
    steps["03_edges"] = edges
    with _timed(T, "4_corners"):
        corners, method = find_document_corners(edges, blur)
    info["corner_method"] = method

    # (A) 手動調整角點
    need_gui = opts.manual == "always" or (opts.manual == "auto" and corners is None)
    if corner_editor is not None and need_gui:
        edited = corner_editor(img, None if corners is None else corners / ratio)
        if edited is not None:
            corners = np.float32(edited) * ratio
            info["corner_method"] = "manual"
    if corners is None:                                     # 仍然沒有角點：整張圖當作文件
        h, w = small.shape[:2]
        corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        info["corner_method"] = "full-image"
    steps["04_corners"] = draw_corners(small, corners)
    corners_full = order_points(corners / ratio)
    if info["corner_method"] in ("canny", "otsu") and opts.refine:
        with _timed(T, "4_refine"):
            corners_full = order_points(refine_corners(img, corners_full))
    info["corners"] = corners_full.round(1).tolist()

    # ⑤ 透視校正（在原圖上做，保留解析度）
    with _timed(T, "5_warp"):
        page, _ = warp_perspective(img, corners_full, opts.interp)
    steps["05_warped"] = page

    # (C) 去除手指
    if opts.remove_finger:
        with _timed(T, "C_finger"):
            mask, reliable = detect_finger_mask(page)
            if mask.any():
                page = remove_fingers(page, mask)
        info["finger_ratio"] = round(float(np.count_nonzero(mask)) / mask.size, 4)
        info["finger_reliable"] = reliable
        steps["06_finger_mask"] = mask
        steps["07_finger_removed"] = page

    # (B) 歪斜校正
    if opts.deskew:
        with _timed(T, "B_deskew"):
            page, angle = deskew(page, opts.max_skew)
        info["skew_angle"] = round(angle, 2)
        steps["08_deskewed"] = page

    # 90° 倍數的旋轉（CH04 4-4-2）：歪斜校正只處理 ±15°，拍成橫的要另外轉
    rot = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    if opts.rotate % 360 in rot:
        page = cv2.rotate(page, rot[opts.rotate % 360])

    # 放大（CH04 雙立方內插）：照片解析度不高時，先放大再二值化，字的邊緣會比較平滑
    if opts.upscale and opts.upscale != 1.0:
        page = cv2.resize(page, None, fx=opts.upscale, fy=opts.upscale, interpolation=cv2.INTER_CUBIC)

    # ⑥ 光照補償 / ⑦ 二值化 / ⑧ 後處理
    with _timed(T, "6_7_8_enhance"):
        if opts.mode == "color":
            out = page
            if opts.shadow:
                out, bg = remove_shadow_color(page)
                steps["09_background"] = bg
                steps["10_shadow_removed"] = out
            result = unsharp_mask(out, min(opts.sharpen, 0.4)) if opts.sharpen > 0 else out
        else:
            gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
            norm = gray
            if opts.shadow:
                norm, bg = remove_shadow(gray)
                steps["09_background"] = bg
                steps["10_shadow_removed"] = norm
            if opts.mode == "gray":
                result = gamma_correct(norm, opts.gamma) if opts.gamma != 1 else norm
                if opts.sharpen > 0:
                    result = unsharp_mask(result, opts.sharpen)
            else:
                bw = binarize(norm, opts.threshold, block=(odd(opts.block) if opts.block else None),
                              C=opts.adaptive_C)
                steps["11_binary"] = bw
                result = postprocess(bw) if opts.denoise else bw
    steps["12_result"] = result
    info["output_size"] = [int(result.shape[1]), int(result.shape[0])]
    info["total_ms"] = round(sum(T.values()), 1)
    return result, steps, info


OVERVIEW_KEYS = [("01_input", "1 Input"), ("03_edges", "2 Canny edges"),
                 ("04_corners", "3 Corners"), ("05_warped", "4 Perspective"),
                 ("06_finger_mask", "5 Finger mask"), ("07_finger_removed", "6 Finger removed"),
                 ("10_shadow_removed", "7 Shadow removed"), ("12_result", "8 Result")]


def steps_overview(steps):
    items = [(label, steps[k]) for k, label in OVERVIEW_KEYS if k in steps]
    return make_overview(items, cols=4)
