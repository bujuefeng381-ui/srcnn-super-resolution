import argparse
import csv
import os

import numpy as np
import torch
import torch.nn.functional as F

import data
import model
import utils


def super_resolve_color(net, hr_path, lr_path, scale, device):
    hr_rgb = utils.load_rgb(hr_path)
    lr_rgb = utils.load_rgb(lr_path)
    y_hr, cb, cr = utils.rgb_to_ycbcr(hr_rgb)
    y_lr, _, _ = utils.rgb_to_ycbcr(lr_rgb)
    h, w = y_hr.shape

    t = torch.from_numpy(y_lr).float()[None, None]
    y_up = F.interpolate(t, size=(h, w), mode="bicubic", align_corners=False)

    cb_up = F.interpolate(torch.from_numpy(cb)[None, None].float(), size=(h, w),
                          mode="bicubic", align_corners=False).squeeze().numpy()
    cr_up = F.interpolate(torch.from_numpy(cr)[None, None].float(), size=(h, w),
                          mode="bicubic", align_corners=False).squeeze().numpy()

    with torch.no_grad():
        y_sr = net.forward_padded(utils.norm_y(y_up).to(device)).squeeze().cpu().numpy()
    y_sr = utils.denorm_y(y_sr)
    y_up = y_up.squeeze().numpy()

    img_sr = np.clip(utils.ycbcr_to_rgb(y_sr, cb_up, cr_up), 0, 255)
    img_bicubic = np.clip(utils.ycbcr_to_rgb(y_up, cb_up, cr_up), 0, 255)
    return img_sr, img_bicubic, y_hr, y_up, y_sr


def evaluate(net, bench_dir, scale, device, save_dir=None):
    suffix = f"_x{scale}_HR.png"
    files = sorted(f for f in os.listdir(bench_dir) if f.endswith(suffix))
    rows = []
    for f in files:
        hr_path = os.path.join(bench_dir, f)
        lr_path = os.path.join(bench_dir, f.replace("_HR.png", "_LR.png"))
        y_hr, y_up = data.load_bench_pair(hr_path, lr_path, scale)
        with torch.no_grad():
            t = torch.from_numpy(utils.norm_y(y_up)).float()[None, None].to(device)
            y_sr = utils.denorm_y(net.forward_padded(t).squeeze().cpu().numpy())
        rows.append({
            "image": f.replace("_HR.png", ""),
            "bicubic_psnr": utils.calc_psnr(y_hr, y_up),
            "bicubic_ssim": utils.calc_ssim(y_hr, y_up),
            "srcnn_psnr": utils.calc_psnr(y_hr, y_sr),
            "srcnn_ssim": utils.calc_ssim(y_hr, y_sr),
        })
        if save_dir:
            img_sr, img_bicubic, _, _, _ = super_resolve_color(net, hr_path, lr_path, scale, device)
            utils.save_rgb(os.path.join(save_dir, "srcnn", f.replace("_HR.png", "_SR.png")), img_sr)
            utils.save_rgb(os.path.join(save_dir, "bicubic", f.replace("_HR.png", "_BI.png")), img_bicubic)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--scale", type=int, default=None)
    p.add_argument("--bench-root", default="data/bench")
    p.add_argument("--sets", default="Set5,Set14")
    p.add_argument("--out", default=None)
    p.add_argument("--save-images", action="store_true")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location=device)
    f1, f2, f3 = (int(x) for x in ckpt.get("arch", "9-5-5").split("-"))
    scale = args.scale or ckpt["scale"]
    net = model.SRCNN(64, 32, f1, f2, f3).to(device)
    net.load_state_dict(ckpt["model"])
    net.eval()
    print(f"checkpoint: {args.checkpoint} | arch {f1}-{f2}-{f3} | x{scale} | "
          f"epoch {ckpt.get('epoch')} | val PSNR {ckpt.get('psnr', float('nan')):.4f}")

    all_rows = []
    for name in args.sets.split(","):
        bench = os.path.join(args.bench_root, name)
        save_dir = f"results/images/{name}_x{scale}" if args.save_images else None
        rows = evaluate(net, bench, scale, device, save_dir)
        avg = {k: float(np.mean([r[k] for r in rows])) for k in ("bicubic_psnr", "bicubic_ssim", "srcnn_psnr", "srcnn_ssim")}
        print(f"\n== {name} x{scale} ==")
        print(f"{'image':<12}{'Bicubic PSNR':>14}{'Bicubic SSIM':>14}{'SRCNN PSNR':>12}{'SRCNN SSIM':>12}")
        for r in rows:
            print(f"{r['image']:<12}{r['bicubic_psnr']:>14.4f}{r['bicubic_ssim']:>14.4f}"
                  f"{r['srcnn_psnr']:>12.4f}{r['srcnn_ssim']:>12.4f}")
        print(f"{'Average':<12}{avg['bicubic_psnr']:>14.4f}{avg['bicubic_ssim']:>14.4f}"
              f"{avg['srcnn_psnr']:>12.4f}{avg['srcnn_ssim']:>12.4f}")
        for r in rows:
            r["set"] = name
            all_rows.append(r)

    out = args.out or f"results/metrics_set_x{scale}.csv"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=["set", "image", "bicubic_psnr", "bicubic_ssim", "srcnn_psnr", "srcnn_ssim"])
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
