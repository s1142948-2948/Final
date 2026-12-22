"""
main.py — 智慧文件掃描系統 命令列主程式

範例：
  python main.py photo.jpg                     # 自動處理，偵測失敗才開角點視窗
  python main.py photo.jpg --manual --show     # 每張都先確認角點，處理完顯示結果
  python main.py photos/ -o output --pdf all.pdf   # 整個資料夾批次處理並合併 PDF
  python main.py photo.jpg --save-steps        # 輸出每一步的中間結果與總覽圖（報告用）
  python main.py photo.jpg --mode gray         # 灰階模式（gray）；彩色模式用 --mode color
"""
import argparse
import json
import os
import sys

from scanner import ScanOptions, imread, save_pdf, save_result, scan, steps_overview, imwrite
import gui
from gui import edit_corners, show_image

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def collect_inputs(inputs):
    files = []
    for p in inputs:
        if os.path.isdir(p):
            files += sorted(os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(EXTS))
        elif os.path.isfile(p):
            files.append(p)
        else:
            print(f"[略過] 找不到：{p}")
    return files


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="智慧文件掃描系統")
    ap.add_argument("inputs", nargs="+", help="照片檔或資料夾")
    ap.add_argument("-o", "--out", default="output", help="輸出資料夾（預設 output）")
    ap.add_argument("--mode", choices=["bw", "gray", "color"], default="bw", help="輸出模式：黑白 / 灰階 / 彩色")
    ap.add_argument("--threshold", choices=["adaptive", "otsu", "global"], default="adaptive",
                    help="黑白模式的二值化方法")
    ap.add_argument("--interp", choices=["nearest", "linear", "cubic"], default="cubic",
                    help="透視校正的內插法")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--manual", action="store_true", help="每張都開啟角點調整視窗")
    g.add_argument("--no-gui", action="store_true", help="不開任何視窗（偵測失敗就用整張圖）")
    ap.add_argument("--no-finger", action="store_true", help="關閉去除手指")
    ap.add_argument("--no-deskew", action="store_true", help="關閉歪斜校正")
    ap.add_argument("--no-shadow", action="store_true", help="關閉光照補償")
    ap.add_argument("--C", type=int, default=10,
                    help="黑白模式：適應性閥值的 C，越小筆畫越完整（手寫字建議 5～10）")
    ap.add_argument("--block", type=int, default=0, help="黑白模式：適應性閥值區塊大小，0 = 自動")
    ap.add_argument("--upscale", type=float, default=1.0, help="二值化前先放大的倍數，例如 2")
    ap.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0,
                    help="結果再順時針旋轉幾度（照片拍成橫的時候用）")
    ap.add_argument("--no-denoise", action="store_true", help="黑白模式：關閉去雜點（避免刪掉細筆畫）")
    ap.add_argument("--save-steps", action="store_true", help="輸出每一步的中間影像與總覽圖")
    ap.add_argument("--pdf", help="把所有結果合併成這個 PDF 檔")
    ap.add_argument("--show", action="store_true", help="每張處理完顯示結果")
    ap.add_argument("--gui-height", type=int, default=0, help="視窗高度（像素），0 = 依螢幕大小自動決定")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    gui.GUI_HEIGHT = args.gui_height
    files = collect_inputs(args.inputs)
    if not files:
        sys.exit("沒有可處理的影像。")
    os.makedirs(args.out, exist_ok=True)

    opts = ScanOptions(
        mode=args.mode, threshold=args.threshold, interp=args.interp,
        manual="never" if args.no_gui else ("always" if args.manual else "auto"),
        remove_finger=not args.no_finger, deskew=not args.no_deskew, shadow=not args.no_shadow,
        adaptive_C=args.C, block=args.block, upscale=args.upscale, denoise=not args.no_denoise,
        rotate=args.rotate,
    )
    editor = None if args.no_gui else edit_corners
    results = []

    for i, path in enumerate(files, 1):
        name = os.path.splitext(os.path.basename(path))[0]
        print(f"[{i}/{len(files)}] {path}")
        try:
            img = imread(path)
        except FileNotFoundError as e:
            print("   ", e)
            continue

        result, steps, info = scan(img, opts, editor)
        ext = ".jpg" if args.mode == "color" else ".png"
        out_path = os.path.join(args.out, f"{name}_scan{ext}")
        save_result(out_path, result)
        results.append(result)

        msg = f"    角點：{info['corner_method']}"
        if "skew_angle" in info:
            msg += f"｜歪斜校正：{info['skew_angle']:+.2f}°"
        if "finger_ratio" in info:
            msg += f"｜手指面積：{info['finger_ratio'] * 100:.2f}%"
        msg += f"｜耗時：{info['total_ms']:.0f} ms → {out_path}"
        print(msg)

        if args.save_steps:
            step_dir = os.path.join(args.out, f"{name}_steps")
            os.makedirs(step_dir, exist_ok=True)
            for key, im in steps.items():
                imwrite(os.path.join(step_dir, f"{key}.png"), im)
            imwrite(os.path.join(args.out, f"{name}_overview.jpg"), steps_overview(steps))
            with open(os.path.join(step_dir, "info.json"), "w", encoding="utf-8") as f:
                json.dump(info, f, ensure_ascii=False, indent=2)

        if args.show and not args.no_gui:
            show_image(result)

    if args.pdf and results:
        pdf_path = args.pdf if os.path.dirname(args.pdf) else os.path.join(args.out, args.pdf)
        try:
            save_pdf(results, pdf_path)
            print(f"PDF：{pdf_path}（{len(results)} 頁）")
        except ImportError:
            print("[警告] 輸出 PDF 需要 Pillow：pip install pillow")


if __name__ == "__main__":
    main()
