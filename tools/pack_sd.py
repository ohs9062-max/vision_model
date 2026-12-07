#!/usr/bin/env python3
# robot3 폴리곤 헤드 체크포인트(head.pt)를 버전 폴더용 sd.pt로 묶는다.
"""12-02: sd.pt = {config, state(헤드 + 고정 세그 'seg.*'), det_md5(헤드가 학습된 디텍터), 출처}.
헤드는 학습 때 쓴 디텍터 특징 위에서만 맞으므로, 버전의 det.pt md5가 det_md5와 같아야 특징 공유가 성립한다(update에서 검사).
사용: pack_sd.py head.pt 출력/sd.pt"""
import hashlib, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vision_model.models.sd_head import SdHead


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def pack(head, out):
    c = torch.load(head, map_location='cpu', weights_only=False); a = c.get('args', {})
    if a.get('segsd') or a.get('s2') or a.get('tile') or a.get('tune_neck'):
        raise ValueError('지원하지 않는 헤드 구성(segsd·s2·tile·tune_neck)')
    state = dict(c['head_state'])
    cfg = dict(ch=c.get('ch', 128), c2=bool(a.get('c2', False)), segf=bool(a.get('segf', False)), coord=bool(a.get('coord', False)), seg_class_weights=None)
    if cfg['segf']:
        z = torch.load(c['seg_ckpt'], map_location='cpu', weights_only=False)['model_state']
        cw = z.get('class_weights'); cfg['seg_class_weights'] = None if cw is None else cw.tolist()
        state.update({'seg.' + k: v for k, v in z.items()})
    state = {k: v for k, v in state.items() if not k.startswith(('det.', 'aux_cls.'))}
    m = SdHead(**cfg); m.load_state_dict(state, strict=True)
    torch.save(dict(config=cfg, state=m.state_dict(), det_md5=md5(c['det']), det_source=c['det'], seg_source=c.get('seg_ckpt'), head_source=str(Path(head).resolve()), head_md5=md5(head)), out)
    return out


if __name__ == '__main__':
    print(pack(sys.argv[1], sys.argv[2]))
