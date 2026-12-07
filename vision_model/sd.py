# step·ditch 폴리곤 후처리·그리기(torch 없이). postprocess.yaml SD_POLYGON이 있을 때만 쓰인다.
"""12-02 robot3 tools/sd_polygon.py와 같은 규칙:
확률(3,240,240) → 후처리 해상도로 bilinear 확대 → max(step,ditch) ≥ thresh 픽셀을 더 큰 쪽 클래스로 → 클래스별 min_area(원본 px) 미만 덩어리 제거.
ema(선택): 연속 프레임 확률을 ema×현재 + (1−ema)×이전으로 평균(런타임 Backend가 상태를 가짐).
SD_POLYGON이 있으면 화면·결과에서 디텍터 step·ditch 박스를 빼고 폴리곤을 쓴다(박스 기반 후처리 단계는 박스가 있는 채로 끝난 뒤 뺌 — robot3 video.sh와 같음).
그림: 채우지 않고 테두리 6px, 1500px(원본) 이상 덩어리에 'Pred step 0.xx'(덩어리 최대 확률)."""
import math
import cv2
import numpy as np

COLORS = {1: (255, 0, 255), 2: (255, 0, 0)}  # BOX_COLORS step·ditch (BGR)
NAMES = {1: 'step', 2: 'ditch_hole'}
MIN_TAG = 1500


def validate_sd(c):
    ok = isinstance(c, dict) and set(c) - {'ema'} == {'thresh', 'min_area'} \
        and type(c['thresh']) in (int, float) and 0 < c['thresh'] <= 1 \
        and isinstance(c['min_area'], dict) and set(c['min_area']) <= {1, 2} \
        and all(type(v) is int and v >= 0 for v in c['min_area'].values()) \
        and ('ema' not in c or (type(c['ema']) in (int, float) and math.isfinite(c['ema']) and 0 < c['ema'] <= 1))
    if not ok:
        raise ValueError('Invalid SD_POLYGON')


def sd_mask(probs, w, h, config, area_scale=1.0):
    """probs (3,h0,w0) float → (마스크 uint8 h×w, 표시 [(클래스, 점수, x, y)] (후처리 해상도 좌표))."""
    p = np.stack([cv2.resize(np.ascontiguousarray(probs[c], dtype=np.float32), (w, h), interpolation=cv2.INTER_LINEAR) for c in range(3)])
    fg = np.maximum(p[1], p[2])
    mask = np.where(fg >= config['thresh'], np.where(p[1] >= p[2], 1, 2), 0).astype(np.uint8)
    for c, a in config['min_area'].items():
        n, lab, st, _ = cv2.connectedComponentsWithStats((mask == c).astype(np.uint8))
        small = np.where(st[:, 4] < a * area_scale)[0]
        small = small[small > 0]
        if len(small):
            mask[np.isin(lab, small)] = 0
    labels = []
    for v in (1, 2):
        cs, _ = cv2.findContours((mask == v).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cc in cs:
            if cv2.contourArea(cc) < MIN_TAG * area_scale:
                continue
            x, y, _, _ = cv2.boundingRect(cc)
            r = np.zeros(mask.shape, np.uint8); cv2.drawContours(r, [cc], -1, 1, -1)
            labels.append((v, float(p[v][r > 0].max()), int(x), int(y)))
    return mask, labels


def draw_sd(panel, mask, labels):
    """예측 패널(원본 크기)에 폴리곤 테두리 6px와 점수 표시(제자리)."""
    for v, c in COLORS.items():
        cs, _ = cv2.findContours((mask == v).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(panel, cs, -1, c, 6)
    for v, score, x, y in labels:
        c = COLORS[v]; text = f'Pred {NAMES[v]} {score:.2f}'
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        ly1 = max(0, y - th - base - 8); ly2 = ly1 + th + base + 8
        cv2.rectangle(panel, (x, ly1), (min(panel.shape[1] - 1, x + tw + 10), ly2), c, -1)
        cv2.putText(panel, text, (x + 5, ly2 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return panel
