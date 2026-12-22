"""
gui.py — (A) 手動調整角點 GUI（CH02 2-4-3 滑鼠回呼、2-5 OpenCV 繪圖、CH04 透視轉換）

操作：
  滑鼠左鍵拖曳角點      Enter / 空白鍵 確認      r 重設
  p 預覽校正結果         Esc 取消（改用自動結果或整張圖）
視窗太大或太小：直接用滑鼠拖拉視窗邊框，或執行 main.py 時加上 --gui-height 600
視窗文字使用英文，因為 cv2.putText 不支援中文字型。
"""
import os
import sys

import cv2
import numpy as np

from scanner import order_points, warp_perspective


GUI_HEIGHT = 0      # 角點視窗高度（像素）；0 = 依螢幕大小自動決定，main.py 的 --gui-height 會設定它


def default_gui_height():
    """
    取螢幕高度的 75%。Windows 有「顯示縮放」（例如 150%）時，
    GetSystemMetrics 回傳的是縮放後的高度，視窗放大後剛好仍放得進螢幕。
    """
    if GUI_HEIGHT > 0:
        return GUI_HEIGHT
    try:
        if sys.platform.startswith("win"):
            import ctypes
            h = ctypes.windll.user32.GetSystemMetrics(1)     # SM_CYSCREEN
            if h > 0:
                return max(400, int(h * 0.75))
    except Exception:
        pass
    return 650


def gui_available():
    """Linux 沒有圖形環境（例如遠端伺服器）時，OpenCV 開視窗會讓整個程式中止，所以先檢查。"""
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


class CornerEditor:
    PICK_RADIUS = 20      # 點擊多近才算抓到角點（顯示座標，像素）
    MAG_HALF = 30         # 放大鏡取樣半徑
    MAG_ZOOM = 4          # 放大鏡倍率

    def __init__(self, image, init_pts=None, max_h=None, win="Adjust corners"):
        if max_h is None:
            max_h = default_gui_height()
        self.orig = image
        self.win = win
        h = image.shape[0]
        # 顯示用縮圖（CH04 影像縮放）；確認後座標要除以 ratio 換回原圖
        self.ratio = min(1.0, max_h / h)
        self.disp = (cv2.resize(image, None, fx=self.ratio, fy=self.ratio, interpolation=cv2.INTER_AREA)
                     if self.ratio < 1 else image.copy())
        if self.disp.ndim == 2:
            self.disp = cv2.cvtColor(self.disp, cv2.COLOR_GRAY2BGR)
        dh, dw = self.disp.shape[:2]
        if init_pts is None:          # 自動偵測失敗：預設內縮 10% 的矩形
            m = 0.1
            init = np.float32([[dw * m, dh * m], [dw * (1 - m), dh * m],
                               [dw * (1 - m), dh * (1 - m)], [dw * m, dh * (1 - m)]])
        else:
            init = order_points(init_pts) * self.ratio
        self.init_pts = init.copy()
        self.pts = init.copy()
        self.drag = -1
        r = self.MAG_HALF             # 放大鏡用：先補邊，角點靠近邊界時才取得到 ROI
        self.padded = cv2.copyMakeBorder(self.disp, r, r, r, r, cv2.BORDER_CONSTANT, value=(40, 40, 40))

    # ---- 滑鼠回呼函式（CH02 2-4-3）----
    def on_mouse(self, event, x, y, flags=None, param=None):
        dh, dw = self.disp.shape[:2]
        x, y = int(np.clip(x, 0, dw - 1)), int(np.clip(y, 0, dh - 1))
        if event == cv2.EVENT_LBUTTONDOWN:
            d = np.linalg.norm(self.pts - (x, y), axis=1)
            i = int(np.argmin(d))
            if d[i] < self.PICK_RADIUS:
                self.drag = i
        elif event == cv2.EVENT_MOUSEMOVE and self.drag >= 0:
            self.pts[self.drag] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drag >= 0:
            self.drag = -1
            self.pts = order_points(self.pts)      # 放開後重新排序，角點被拖過頭也不會交叉

    def is_valid(self):
        """必須是凸四邊形，否則透視轉換會把影像翻折。"""
        return bool(cv2.isContourConvex(np.round(self.pts).astype(np.int32)))

    def render(self):
        canvas = self.disp.copy()
        ok = self.is_valid()
        color = (0, 200, 0) if ok else (0, 0, 255)
        poly = np.round(self.pts).astype(np.int32)
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [poly], color)
        canvas = cv2.addWeighted(overlay, 0.15, canvas, 0.85, 0)          # 半透明填色
        cv2.polylines(canvas, [poly], True, color, 2, cv2.LINE_AA)
        for i, (p, name) in enumerate(zip(poly, ["TL", "TR", "BR", "BL"])):
            p = (int(p[0]), int(p[1]))
            cv2.circle(canvas, p, 9, (0, 165, 255) if i == self.drag else color, -1, cv2.LINE_AA)
            cv2.circle(canvas, p, 9, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, name, (p[0] + 12, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 2, cv2.LINE_AA)
        if self.drag >= 0:                                                  # 放大鏡
            r, z = self.MAG_HALF, self.MAG_ZOOM
            x, y = (int(v) for v in self.pts[self.drag])
            roi = self.padded[y:y + 2 * r, x:x + 2 * r]                     # 補邊後座標剛好位移 r
            mag = cv2.resize(roi, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
            c = r * z
            cv2.line(mag, (c, 0), (c, 2 * c), (0, 0, 255), 1)
            cv2.line(mag, (0, c), (2 * c, c), (0, 0, 255), 1)
            mh, mw = mag.shape[:2]
            ch, cw = canvas.shape[:2]
            ox = 10 if x > cw / 2 else cw - mw - 10                         # 放在角點的另一側
            if mh + 10 <= ch and mw + 20 <= cw:
                canvas[10:10 + mh, ox:ox + mw] = mag
                cv2.rectangle(canvas, (ox, 10), (ox + mw, 10 + mh), (255, 255, 255), 1)
        msg = ("Drag corners | Enter: OK  r: reset  p: preview  Esc: cancel" if ok
               else "Invalid: corners must form a convex quadrilateral")
        y = canvas.shape[0] - 12
        cv2.putText(canvas, msg, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, msg, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return canvas

    def corners_in_original(self):
        return order_points(self.pts / self.ratio)

    def run(self):
        # WINDOW_NORMAL：可以用滑鼠拖拉視窗邊框縮放，滑鼠座標 OpenCV 會自動換算
        cv2.namedWindow(self.win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(self.win, self.disp.shape[1], self.disp.shape[0])
        cv2.setMouseCallback(self.win, self.on_mouse)
        result = None
        while True:
            cv2.imshow(self.win, self.render())
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 10, 32) and self.is_valid():
                result = self.corners_in_original()
                break
            if key == ord("r"):
                self.pts = self.init_pts.copy()
            if key == ord("p") and self.is_valid():
                preview, _ = warp_perspective(self.disp, self.pts, "linear")
                cv2.imshow("Preview", preview)
            if key == 27:
                break
            if cv2.getWindowProperty(self.win, cv2.WND_PROP_VISIBLE) < 1:   # 視窗被按 X 關掉
                break
        cv2.destroyAllWindows()
        return result


def edit_corners(image, init_pts=None):
    """給 scanner.scan() 使用的角點編輯函式；沒有視窗環境（headless）時回傳 None。"""
    if not gui_available():
        print("[警告] 沒有圖形顯示環境，略過手動調整角點。")
        return None
    try:
        return CornerEditor(image, init_pts).run()
    except cv2.error as e:
        print(f"[警告] 無法開啟視窗（{e.err if hasattr(e, 'err') else e}），略過手動調整。")
        return None


def show_image(img, title="Result", max_h=None):
    """縮放後顯示結果，按任意鍵關閉。"""
    if not gui_available():
        return
    if max_h is None:
        max_h = default_gui_height()
    try:
        f = min(1.0, max_h / img.shape[0])
        cv2.imshow(title, cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except cv2.error:
        pass
