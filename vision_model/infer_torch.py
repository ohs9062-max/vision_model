# 버전별 가중치와 후처리를 불러와 PyTorch AMP 추론을 수행한다.
from pathlib import Path
import numpy as np
import torch
from .versioning import load_version
from .postprocess import Postprocessor
from .models import build_cspnext_seg, RTMDet
from .preprocess import preprocess, finish, cli


# 선택 버전의 PyTorch 모델 추론을 제공한다.
class TorchPredictor:
    # TorchPredictor의 구성 요소와 설정을 초기화한다.
    def __init__(self, package=None, device="cuda", version=None):
        self.package = Path(package or Path(__file__).resolve().parents[1])
        self.device = torch.device(device)
        self.version_dir, _, post_config = load_version(self.package, version)
        self.postprocessor = Postprocessor(post_config)
        # 1) 버전별 모델 구성과 가중치 불러오기
        self.models = {}
        self.config = {}
        for kind in ("seg", "det"):
            c = torch.load(
                self.version_dir / f"{kind}.pt", map_location="cpu", weights_only=False
            )
            self.config[kind] = c["config"]
            model = (
                build_cspnext_seg(
                    3, class_weights=c["model_state"].get("class_weights")
                )
                if kind == "seg"
                else RTMDet(
                    num_classes=4, conf_thresh=c["config"].get("eval_threshold", 0.001)
                )
            )
            model.load_state_dict(c["model_state"], strict=True)
            self.models[kind] = model.to(self.device).eval()
        # 12-02 SD_POLYGON: 폴리곤 헤드(sd.pt)가 배포 디텍터의 stage0·넥 특징을 그대로 받아 쓴다(디텍터 1회).
        self.sd = None
        # 버전 폴더가 아닌 임시 패키지(robot3 스크립트가 seg·det·postprocess만 복사)에 sd.pt가 없으면 경고 후 폴리곤 없이(박스 그대로) 동작.
        # 정식 버전은 rollback(활성화)이 sd.pt 해시를 검사하므로 빠질 수 없다.
        if "SD_POLYGON" in post_config and not (self.version_dir / "sd.pt").exists():
            import warnings

            warnings.warn("SD_POLYGON configured but sd.pt missing: polygon head off, step/ditch boxes kept")
        elif "SD_POLYGON" in post_config:
            from .models.sd_head import load_sd
            import hashlib

            self.sd, meta = load_sd(self.version_dir / "sd.pt", self.device)
            if hashlib.md5((self.version_dir / "det.pt").read_bytes()).hexdigest() != meta["det_md5"]:
                raise ValueError("sd.pt was trained on a different detector (det_md5 mismatch)")
            self._feat = {}
            det = self.models["det"]
            det.backbone.stages[0].register_forward_hook(lambda m, a, o: self._feat.__setitem__("s0", o))
            det.neck.register_forward_hook(lambda m, a, o: self._feat.__setitem__("p", o))

    # 원본과 같은 연산 순서로 PyTorch 입력 텐서를 만든다.
    def tensor(self, image, kind):
        # Match original torch float().div(255), including operation order.
        import cv2

        h, w = self.config[kind]["input_size"]
        a = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (w, h))
        return (
            torch.from_numpy(a.transpose(2, 0, 1))
            .float()
            .div(255)
            .unsqueeze(0)
            .to(self.device)
        )

  
    def gpu_tensors(self, image):
        import torch.nn.functional as F

        g = torch.from_numpy(np.ascontiguousarray(image)).to(self.device)
        g = g.flip(-1).permute(2, 0, 1).unsqueeze(0).float()
        out = {}
        for kind in ("seg", "det"):
            h, w = self.config[kind]["input_size"]
            r = g if tuple(g.shape[-2:]) == (h, w) else F.interpolate(g, size=(h, w), mode="bilinear", align_corners=False)
            out[kind] = r.round().clamp(0, 255).div(255)
        return out

    def inputs(self, image):
        import os

        if self.device.type == "cuda" and os.environ.get("VISION_GPU_PREPROCESS", "1") != "0":
            return self.gpu_tensors(image)
        return {kind: self.tensor(image, kind) for kind in ("seg", "det")}

    # 모델 원출력을 공통 후처리에 전달할 확률과 검출 기록으로 바꾼다.
    @torch.inference_mode()
    def raw(self, image):
        xs = self.inputs(image)
        x = xs["seg"]
        with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            logits = self.models["seg"](x)
        if not torch.isfinite(logits).all():
            with torch.autocast(self.device.type, enabled=False):
                logits = self.models["seg"](x.float())
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Nonfinite FP32 evaluation logits")
        # 2) 세그 확률과 검출 기록 만들기
        probs = logits.float().softmax(1)[0].cpu().numpy()
        with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            record = self.models["det"](xs["det"])[0]
        rec = {k: v.cpu().numpy() for k, v in record.items()}
        if self.sd is not None:
            with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
                sd = self.sd(xs["det"], self._feat.pop("s0"), *self._feat.pop("p"))
            rec["sd"] = sd.float().softmax(1)[0].cpu().numpy()
        return probs, rec

    # 추론 출력에 버전별 후처리를 적용해 박스와 마스크를 반환한다.
    def __call__(self, image):
        probs, record = self.raw(image)
        return finish(
            probs,
            record,
            image.shape,
            self.config["det"]["input_size"],
            self.postprocessor,
        )


if __name__ == "__main__":
    cli(TorchPredictor)
