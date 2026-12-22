"""
experiments.py — 報告用實驗：自動產生比較圖與數據表

  python experiments.py                         # 全部使用合成資料
  python experiments.py --image 你的照片.jpg     # 二值化 / 內插 / 壓縮實驗改用你的照片

輸出到 results/：
  exp1_corners.csv          角點偵測：成功率與平均誤差（合成照片，有標準答案）
  exp2_threshold.jpg        二值化：global / otsu / adaptive × 有無光照補償
  exp3_deskew.csv           歪斜校正：霍夫法 vs 投影法的角度誤差與耗時
  exp4_finger.jpg / .csv    去除手指：TELEA / NS / 本專題作法 的 PSNR（CH07 7-4-1）
  exp5_interp.jpg / .csv    透視校正內插法：最近鄰 / 雙線性 / 雙立方
  exp6_compression.csv      檔案格式：BMP / PNG / JPEG 檔案大小（CH01、CH12）
  demo_overview.jpg         完整流程總覽圖
"""
import argparse
import csv
import os
import time

import cv2
import numpy as np

import scanner as S

WORDS = ("image processing perspective transform canny edge hough line otsu threshold adaptive "
         "histogram gaussian filter morphology contour corner document scanner shadow finger "
         "inpainting interpolation bilinear bicubic sampling quantization").split()


# =============================================================================
# 合成資料（有標準答案，方便量化評估）
# =============================================================================
def synthetic_page(w=1240, h=1754, seed=0):
    """A4（150 dpi）合成文件：標題、段落、一個表格。"""
    rng = np.random.default_rng(seed)
    page = np.full((h, w, 3), 250, np.uint8)
    cv2.putText(page, "IMAGE PROCESSING FINAL PROJECT", (90, 150), cv2.FONT_HERSHEY_DUPLEX, 1.5,
                (20, 20, 20), 3, cv2.LINE_AA)
    y = 240
    while y < h - 120:
        if 900 < y < 1150:                                   # 表格
            x0, x1 = 90, w - 90
            for r in range(5):
                cv2.line(page, (x0, y + r * 50), (x1, y + r * 50), (40, 40, 40), 2)
            for c in np.linspace(x0, x1, 4).astype(int):
                cv2.line(page, (c, y), (c, y + 200), (40, 40, 40), 2)
            y += 260
            continue
        n = rng.integers(5, 9)
        line = " ".join(rng.choice(WORDS, n))
        cv2.putText(page, line, (90, y), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (30, 30, 30), 2, cv2.LINE_AA)
        y += 46 if rng.random() > 0.15 else 80
    return page


def add_finger(img, base, inward, length=230, width=95):
    """在 base 點畫一隻從外往內（inward 方向）伸入的手指（膚色、有明暗）。"""
    d = np.float32(inward) / np.linalg.norm(inward)
    center = np.float32(base) + d * length * 0.25
    ang = np.degrees(np.arctan2(d[1], d[0]))
    skin = np.zeros(img.shape[:2], np.uint8)
    cv2.ellipse(skin, (int(center[0]), int(center[1])), (length // 2, width // 2), ang, 0, 360, 255, -1)
    shade = cv2.GaussianBlur(skin, (0, 0), width / 6).astype(np.float32) / 255
    color = np.float32([115, 150, 205])                       # BGR 膚色
    out = img.astype(np.float32)
    a = skin > 0
    # 先畫手指的影子（往右下偏移、模糊），再畫手指本身
    sh = cv2.GaussianBlur(np.roll(skin, (12, 12), (0, 1)), (0, 0), 12).astype(np.float32) / 255
    out *= (1 - 0.35 * sh)[..., None]
    finger = color * (0.75 + 0.25 * shade[..., None])
    out[a] = finger[a]
    return out.clip(0, 255).astype(np.uint8), skin


def synthetic_photo(page, seed=0, size=(1500, 2000), finger=True):
    """
    把文件「拍」成手機照片：隨機透視角度、深色桌面、
    高斯點光源造成的光照不均（CH03 3-4 打光函數）、手指、輕微模糊與雜訊。
    回傳 (照片, 真實角點)。
    """
    rng = np.random.default_rng(seed)
    W, H = size
    bg = np.full((H, W, 3), (70, 62, 55), np.uint8).astype(np.float32)
    bg += cv2.GaussianBlur(rng.normal(0, 25, (H, W)).astype(np.float32), (0, 0), 3)[..., None]
    base = np.float32([[0.12, 0.10], [0.88, 0.10], [0.88, 0.90], [0.12, 0.90]]) * np.float32([W, H])
    true = (base + rng.uniform(-0.07, 0.07, (4, 2)) * (W, H)).astype(np.float32)
    ph, pw = page.shape[:2]
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]]), true)
    warped = cv2.warpPerspective(page, M, (W, H), flags=cv2.INTER_LINEAR)
    m = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), M, (W, H))
    photo = np.where(m[..., None] > 0, warped.astype(np.float32), bg)
    # 打光函數 i(x,y)：高斯點光源（CH03）+ 環境光
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    x0, y0 = rng.uniform(0.1, 0.9) * W, rng.uniform(0.0, 0.4) * H
    sigma = 0.6 * max(W, H)
    light = 0.55 + 0.45 * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma ** 2))
    # 投影陰影（例如拍照時手機或手臂擋到光線）：柔邊多邊形，亮度降到約 45%
    shadow = np.zeros((H, W), np.float32)
    cx = rng.uniform(0.55, 0.85) * W
    poly = np.int32([[cx, 0], [W, 0], [W, H * rng.uniform(0.5, 0.8)], [cx - 0.25 * W, H * 0.55]])
    cv2.fillPoly(shadow, [poly], 1.0)
    shadow = cv2.GaussianBlur(shadow, (0, 0), 25)
    light *= 1 - 0.55 * shadow
    photo = (photo * light[..., None]).clip(0, 255).astype(np.uint8)
    if finger:
        side = int(rng.integers(0, 4))
        a, b = true[side], true[(side + 1) % 4]
        t = rng.uniform(0.3, 0.7)
        p = a + (b - a) * t
        inward = true.mean(axis=0) - p
        photo, _ = add_finger(photo, p - inward / np.linalg.norm(inward) * 60, inward)
    photo = cv2.GaussianBlur(photo, (3, 3), 0)
    noise = rng.normal(0, 3, photo.shape).astype(np.float32)
    photo = (photo.astype(np.float32) + noise).clip(0, 255).astype(np.uint8)
    return photo, S.order_points(true)


def label(img, text):
    img = S.to_bgr(img).copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), (50, 50, 50), -1)
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:      # utf-8-sig：Excel 開啟不亂碼
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def detect_only(photo, refine=True):
    small, ratio = S.resize_for_detection(photo, 500)
    _, _, blur = S.preprocess(small)
    edges = S.detect_edges(blur)
    c, method = S.find_document_corners(edges, blur)
    if c is None:
        return None, method
    c = S.order_points(c / ratio)
    return (S.order_points(S.refine_corners(photo, c)) if refine else c), method


# =============================================================================
# 實驗
# =============================================================================
def exp1_corners(out, n=30):
    rows, raw_errs, errs, ok = [], [], [], 0
    for seed in range(n):
        page = synthetic_page(seed=seed)
        photo, true = synthetic_photo(page, seed=seed, finger=seed % 2 == 0)
        raw, method = detect_only(photo, refine=False)
        if raw is None:
            rows.append([seed, seed % 2 == 0, method, "", "", "fail"])
            continue
        ref = S.order_points(S.refine_corners(photo, raw))
        e_raw = float(np.linalg.norm(raw - true, axis=1).mean())
        e_ref = float(np.linalg.norm(ref - true, axis=1).mean())
        success = e_ref < 0.01 * float(np.hypot(*photo.shape[:2]))     # 誤差 < 對角線 1% 視為成功
        ok += success
        raw_errs.append(e_raw)
        errs.append(e_ref)
        rows.append([seed, seed % 2 == 0, method, round(e_raw, 2), round(e_ref, 2),
                     "ok" if success else "inaccurate"])
    write_csv(os.path.join(out, "exp1_corners.csv"),
              ["seed", "has_finger", "method", "error_px_before_refine", "error_px_after_refine", "result"], rows)
    print(f"[實驗1 角點偵測] 成功率 {ok}/{n}；平均角點誤差 精修前 {np.mean(raw_errs):.2f} px → "
          f"精修後 {np.mean(errs):.2f} px（照片 1500×2000）")


def exp2_threshold(out, photo):
    _, steps, _ = S.scan(photo, S.ScanOptions(manual="never"))
    page = steps.get("08_deskewed", steps["05_warped"])          # 已去手指、已校正歪斜
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    norm, _ = S.remove_shadow(gray)
    tiles = []
    for use_shadow, src in ((False, gray), (True, norm)):
        for m in ("global", "otsu", "adaptive"):
            bw = S.binarize(src, m)
            tiles.append((f"{m} | shadow removal {'ON' if use_shadow else 'OFF'}", bw))
    fig = S.make_overview([("gray input", gray)] + tiles[:3] + [("shadow removed", norm)] + tiles[3:],
                          cols=4, cell=(360, 500))
    S.imwrite(os.path.join(out, "exp2_threshold.jpg"), fig)
    print("[實驗2 二值化比較] exp2_threshold.jpg")


def exp3_deskew(out, page):
    angles = [-12, -8, -5, -3, -1.5, -0.5, 0.5, 1.5, 3, 5, 8, 12]
    rows, summary = [], {}
    for method in ("hough", "projection"):
        errs, times = [], []
        for a in angles:
            sk = S.rotate_keep_all(page, a, (250, 250, 250))
            g = S._work_gray(sk)
            t0 = time.perf_counter()
            est = S.estimate_skew_hough(g) if method == "hough" else S.estimate_skew_projection(g)
            dt = (time.perf_counter() - t0) * 1000
            err = abs(est + a) if est is not None else float("nan")
            errs.append(err)
            times.append(dt)
            rows.append([method, a, "" if est is None else round(-est, 2), round(err, 3), round(dt, 1)])
        summary[method] = (np.nanmean(errs), np.nanmax(errs), np.mean(times))
    write_csv(os.path.join(out, "exp3_deskew.csv"),
              ["method", "true_angle", "estimated_angle", "abs_error_deg", "time_ms"], rows)
    for k, (me, mx, t) in summary.items():
        print(f"[實驗3 歪斜校正] {k:10s} 平均誤差 {me:.3f}°  最大誤差 {mx:.3f}°  平均耗時 {t:.0f} ms")


def exp4_finger(out, page):
    dirty, m1 = add_finger(page, (page.shape[1] + 20, 700), (-1, 0.15))
    dirty, m2 = add_finger(dirty, (-20, 1350), (1, -0.2), length=200, width=85)
    true_mask = m1 | m2
    mask, _ = S.detect_finger_mask(dirty)
    inter = np.count_nonzero((mask > 0) & (true_mask > 0))
    recall = inter / max(1, np.count_nonzero(true_mask))
    methods = {
        "TELEA only": lambda: cv2.inpaint(dirty, mask, 5, cv2.INPAINT_TELEA),
        "NS only": lambda: cv2.inpaint(dirty, mask, 5, cv2.INPAINT_NS),
        "fill + seam (ours)": lambda: S.remove_fingers(dirty, mask),
    }
    rows, tiles = [], [("clean original", page), (f"with fingers PSNR {cv2.PSNR(dirty, page):.2f}", dirty),
                       (f"detected mask (recall {recall:.0%})", mask)]
    rows.append(["with fingers", round(cv2.PSNR(dirty, page), 2), ""])
    for name, fn in methods.items():
        t0 = time.perf_counter()
        res = fn()
        dt = (time.perf_counter() - t0) * 1000
        p = cv2.PSNR(res, page)
        rows.append([name, round(p, 2), round(dt, 1)])
        tiles.append((f"{name} PSNR {p:.2f}", res))
    write_csv(os.path.join(out, "exp4_finger.csv"), ["method", "PSNR_dB", "time_ms"], rows)
    # 放大右側手指區域方便比較
    crops = [(t, im[450:950, 850:1240]) for t, im in tiles]
    S.imwrite(os.path.join(out, "exp4_finger.jpg"), S.make_overview(crops, cols=3, cell=(390, 500)))
    print(f"[實驗4 去除手指] 遮罩召回率 {recall:.1%}；" +
          "；".join(f"{r[0]} {r[1]} dB" for r in rows))


def exp5_interp(out, photo):
    c, _ = detect_only(photo)
    if c is None:
        print("[實驗5] 角點偵測失敗，略過")
        return
    rows, tiles = [], []
    for name in ("nearest", "linear", "cubic"):
        t0 = time.perf_counter()
        res, _ = S.warp_perspective(photo, c, name)
        dt = (time.perf_counter() - t0) * 1000
        h, w = res.shape[:2]
        crop = res[h // 6:h // 6 + 120, w // 10:w // 10 + 240]
        crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        tiles.append((f"{name} ({dt:.0f} ms)", crop))
        rows.append([name, round(dt, 1)])
    write_csv(os.path.join(out, "exp5_interp.csv"), ["interpolation", "time_ms"], rows)
    S.imwrite(os.path.join(out, "exp5_interp.jpg"), S.make_overview(tiles, cols=3, cell=(720, 360)))
    print("[實驗5 內插法] exp5_interp.jpg（局部放大 3 倍）")


def exp6_compression(out, photo):
    result, _, _ = S.scan(photo, S.ScanOptions(manual="never"))
    color, _, _ = S.scan(photo, S.ScanOptions(mode="color", manual="never"))
    rows = []
    for tag, img in (("bw", result), ("color", color)):
        for ext, params in ((".bmp", []), (".png", []), (".jpg", [cv2.IMWRITE_JPEG_QUALITY, 90]),
                            (".jpg", [cv2.IMWRITE_JPEG_QUALITY, 50])):
            ok, buf = cv2.imencode(ext, img, params)
            q = f" q={params[1]}" if params else ""
            rows.append([tag, ext + q, round(len(buf) / 1024, 1)])
    write_csv(os.path.join(out, "exp6_compression.csv"), ["mode", "format", "size_KB"], rows)
    print("[實驗6 壓縮] " + "；".join(f"{r[0]} {r[1]} {r[2]} KB" for r in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="用你自己的照片做實驗 2、5、6")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n", type=int, default=30, help="實驗 1 的合成照片數量")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    page = synthetic_page(seed=1)
    photo = S.imread(args.image) if args.image else synthetic_photo(page, seed=3)[0]
    if not args.image:
        S.imwrite(os.path.join(args.out, "sample_photo.jpg"), photo)

    _, steps, info = S.scan(photo, S.ScanOptions(manual="never"))
    S.imwrite(os.path.join(args.out, "demo_overview.jpg"), S.steps_overview(steps))
    print(f"[示範] 角點 {info['corner_method']}，歪斜 {info.get('skew_angle')}°，"
          f"手指 {info.get('finger_ratio', 0) * 100:.2f}%，耗時 {info['total_ms']:.0f} ms")

    exp1_corners(args.out, args.n)
    exp2_threshold(args.out, photo)
    exp3_deskew(args.out, page)
    exp4_finger(args.out, page)
    exp5_interp(args.out, photo)
    exp6_compression(args.out, photo)
    print(f"完成，結果在 {args.out}/")


if __name__ == "__main__":
    main()
