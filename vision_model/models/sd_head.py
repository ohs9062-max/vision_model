# step·ditch 폴리곤(마스크) 헤드: 디텍터 백본 stage0·넥 특징 + 고정 세그 특징 위의 가벼운 분할 헤드.
"""12-02 robot3 sdmask(experiments/sdpoly_20261119/detmask.py DetMask)의 추론부만 옮김.
입력 = 디텍터 입력(1,3,960,960 RGB/255)과 배포 디텍터의 stage0(s0)·넥(p3,p4,p5) 출력 — 디텍터를 한 번만 돌리고 특징을 나눠 쓴다.
세그 특징(segf)은 헤드 학습 때 쓴 고정 세그(sd.pt 안 seg 가중치)로 따로 계산한다(배포 세그와 다를 수 있음).
출력 = (1,3,240,240) 로짓(bg/step/ditch_hole)."""
import torch
from torch import nn
from torch.nn import functional as F
from .rtmdet_official import ConvBNAct
from .cspnext_seg import build_cspnext_seg


class SdHead(nn.Module):
    def __init__(self, ch=128, c2=True, segf=True, coord=False, seg_class_weights=None, size=960):
        super().__init__()
        self.c2, self.segf, self.coord, self.size = c2, segf, coord, size
        self.lat = nn.ModuleList(ConvBNAct(256, ch, 1) for _ in range(3))
        self.fuse = nn.Sequential(ConvBNAct(ch, ch, 3), ConvBNAct(ch, ch, 3))
        self.up = nn.Sequential(ConvBNAct(ch, ch // 2, 3))
        self.cls = nn.Conv2d(ch // 2, 3, 1)
        if c2:
            self.lat_c2 = ConvBNAct(128, ch, 1)
        if coord:
            self.lat_coord = ConvBNAct(1, ch, 1)
        if segf:
            self.seg = build_cspnext_seg(3, class_weights=seg_class_weights)
            self.lat_seg = ConvBNAct(131, ch, 1)

    def seg_feats(self, x):
        xs = F.interpolate(x, size=(576, 1024), mode='bilinear', align_corners=False); sg = self.seg
        c = sg._features(xs); p2, p3, p4, p5 = (l(f) for l, f in zip(sg.lateral, c))
        p4 = sg.smooth[2](p4 + F.interpolate(p5, size=p4.shape[-2:], mode='nearest'))
        p3 = sg.smooth[1](p3 + F.interpolate(p4, size=p3.shape[-2:], mode='nearest'))
        p2 = sg.smooth[0](p2 + F.interpolate(p3, size=p2.shape[-2:], mode='nearest')); lg = sg.classifier(p2).softmax(1)
        return F.interpolate(torch.cat([p2, lg], 1), size=(self.size // 4, self.size // 4), mode='bilinear', align_corners=False)

    def forward(self, x, s0, p3, p4, p5):
        l4 = self.lat[1](p4)
        f = self.lat[0](p3) + F.interpolate(l4, size=p3.shape[-2:], mode='bilinear', align_corners=False) \
            + F.interpolate(self.lat[2](p5), size=p3.shape[-2:], mode='bilinear', align_corners=False)
        if self.coord:
            yg = torch.linspace(-1, 1, f.shape[-2], device=f.device, dtype=f.dtype).view(1, 1, -1, 1).expand(f.shape[0], 1, f.shape[-2], f.shape[-1])
            f = f + self.lat_coord(yg)
        f = F.interpolate(self.fuse(f), scale_factor=2, mode='bilinear', align_corners=False)
        if self.c2:
            f = f + self.lat_c2(s0)
        if self.segf:
            f = f + self.lat_seg(self.seg_feats(x))
        return self.cls(self.up(f))


def det_features(det, x):
    """RTMDet 백본·넥을 한 번 돌려 (s0, (p3,p4,p5))와 헤드 원출력을 함께 낸다(export용)."""
    bb = det.backbone; h = bb.stem(x); feats = []
    for i, stage in enumerate(bb.stages):
        h = stage(h)
        if i == 0:
            s0 = h
        else:
            feats.append(h)
    p = det.neck(tuple(feats))
    return s0, p


def load_sd(path, device='cpu'):
    c = torch.load(path, map_location='cpu', weights_only=False)
    m = SdHead(**c['config']); m.load_state_dict(c['state'], strict=True)
    return m.to(device).eval(), c
