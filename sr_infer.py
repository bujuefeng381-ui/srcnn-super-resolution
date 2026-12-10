import argparse
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import model
import utils


def super_resolve_image(net, img_path, scale, device, out_path):
    rgb = utils.load_rgb(img_path)
    h, w = rgb.shape[:2]
    lr_rgb = np.asarray(
        Image.fromarray(np.uint8(rgb)).resize((w // scale, h // scale), resample=Image.BICUBIC),
        dtype=np.float64,
    )
    y_lr, cb, cr = utils.rgb_to_ycbcr(lr_rgb)
    H, W = (h // scale) * scale, (w // scale) * scale

    t = torch.from_numpy(y_lr).float()[None, None]
    y_up = F.interpolate(t, size=(H, W), mode="bicubic", align_corners=False)
    cb_up = F.interpolate(torch.from_numpy(cb)[None, None].float(), size=(H, W), mode="bicubic",
                          align_corners=False).squeeze().numpy()
    cr_up = F.interpolate(torch.from_numpy(cr)[None, None].float(), size=(H, W), mode="bicubic",
                          align_corners=False).squeeze().numpy()

    def _forward():
        with torch.no_grad():
            return net.forward_padded(utils.norm_y(y_up).to(device)).squeeze().cpu().numpy()

    _forward()
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    y_sr = _forward()
    if device == "cuda":
        torch.cuda.synchronize()
    ms = (time.time() - t0) * 1000

    y_sr = utils.denorm_y(y_sr)
    out = np.clip(utils.ycbcr_to_rgb(y_sr, cb_up, cr_up), 0, 255)
    utils.save_rgb(out_path, out)
    print(f"input : {img_path}  ({lr_rgb.shape[1]}x{lr_rgb.shape[0]})")
    print(f"scale : x{scale}  ->  {W}x{H}")
    print(f"output: {out_path}")
    print(f"time  : {ms:.1f} ms ({device.upper()})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--scale", type=int, default=None)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device)
    f1, f2, f3 = (int(x) for x in ckpt.get("arch", "9-5-5").split("-"))
    scale = args.scale or ckpt["scale"]
    net = model.SRCNN(64, 32, f1, f2, f3).to(device)
    net.load_state_dict(ckpt["model"])
    net.eval()
    super_resolve_image(net, args.input, scale, device, args.output)


if __name__ == "__main__":
    main()
