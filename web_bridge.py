"""網頁版橋接：把瀏覽器的像素交給 scanner.py（演算法不另外改寫）。"""
import cv2
import numpy as np
import scanner as S

img = None
last = None
pages = []


def detect(rgba, w, h):
    global img
    a = np.frombuffer(rgba, np.uint8).reshape(h, w, 4)
    img = cv2.cvtColor(a, cv2.COLOR_RGBA2BGR)
    small, ratio = S.resize_for_detection(img, 500)
    _, _, blur = S.preprocess(small)
    c, _ = S.find_document_corners(S.detect_edges(blur), blur)
    if c is None:
        return None
    return S.order_points(S.refine_corners(img, c / ratio)).tolist()


def _png(im):
    return cv2.imencode(".png", im)[1].tobytes()


def scan(opts, corners=None):
    """corners 只在使用者拖曳過角點時傳入。"""
    global last
    o = S.ScanOptions(manual="always" if corners else "never", **opts)
    editor = (lambda *_: np.float32(corners)) if corners else None
    last, steps, info = S.scan(img, o, editor)
    return _png(last), _png(S.steps_overview(steps)), info


def add_page():
    pages.append(last)
    return len(pages)


def pdf():
    S.save_pdf(pages, "/tmp/scan.pdf")
    with open("/tmp/scan.pdf", "rb") as f:
        return f.read()
