"""Second-stage head check at alert time (zero-shot CLIP on the head crop of the worker).
Only runs when the violation logic is about to raise a no_helmet alert (a few times per hour), so its cost is negligible.
Calibrated on head crops from the public *validation* split (deploy/calib_verifier.py); never on the footage it is tested on."""
import numpy as np, cv2, torch, open_clip
from PIL import Image
PROMPTS_HAT = ["a photo of a worker wearing a hard hat", "a photo of a person wearing a safety helmet",
               "a photo of a construction worker in a black hard hat", "a photo of a construction worker in a white hard hat"]
PROMPTS_NO = ["a photo of a person with a bare head", "a photo of a worker wearing a beanie", "a photo of a man wearing a turban",
              "a photo of a worker wearing a hood", "a photo of a person with short hair and no hat"]

def head_crop(img, box, top=0.32):
    x1, y1, x2, y2 = [float(v) for v in box]; w, h = x2 - x1, y2 - y1; H, W = img.shape[:2]
    cx = (x1 + x2) / 2; s = max(w * 0.9, h * top)
    a, b = int(max(0, cx - s / 2)), int(min(W, cx + s / 2)); c, d = int(max(0, y1 - 0.08 * h)), int(min(H, y1 - 0.08 * h + s))
    return img[c:d, a:b]

class HeadVerifier:
    def __init__(self, thr=0.5, arch=None, pretrained=None):
        import os; arch = arch or os.environ.get("PPE_CLIP", "ViT-L-14"); pretrained = pretrained or os.environ.get("PPE_CLIP_W", "laion2b_s32b_b82k")
        self.m, _, self.pre = open_clip.create_model_and_transforms(arch, pretrained=pretrained); self.m.eval()
        tok = open_clip.get_tokenizer(arch)
        with torch.no_grad():
            t = self.m.encode_text(tok(PROMPTS_HAT + PROMPTS_NO)); self.t = t / t.norm(dim=-1, keepdim=True)
        self.nh = len(PROMPTS_HAT); self.thr = thr
    @torch.no_grad()
    def p_no_helmet(self, crop_bgr):
        if crop_bgr is None or crop_bgr.size == 0: return 1.0
        x = self.pre(Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))).unsqueeze(0)
        f = self.m.encode_image(x); f = f / f.norm(dim=-1, keepdim=True)
        p = (100 * f @ self.t.T).softmax(-1)[0].numpy()
        return float(p[self.nh:].sum())
    def confirm(self, img, box):
        """True = keep the no_helmet alert, False = suppress (head looks like it wears a hard hat)."""
        return self.p_no_helmet(head_crop(img, box)) >= self.thr
