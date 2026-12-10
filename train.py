import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import data
import model
import utils


def evaluate_bench(net, bench_dir, scale, device):
    suffix = f"_x{scale}_HR.png"
    files = sorted(f for f in os.listdir(bench_dir) if f.endswith(suffix))
    psnrs, ssims = [], []
    net.eval()
    with torch.no_grad():
        for f in files:
            lr = f.replace("_HR.png", "_LR.png")
            y_hr, y_up = data.load_bench_pair(os.path.join(bench_dir, f), os.path.join(bench_dir, lr), scale)
            t = torch.from_numpy(utils.norm_y(y_up)).float()[None, None].to(device)
            y_sr = utils.denorm_y(net.forward_padded(t).squeeze().cpu().numpy())
            psnrs.append(utils.calc_psnr(y_hr, y_sr))
            ssims.append(utils.calc_ssim(y_hr, y_sr))
    net.train()
    return float(np.mean(psnrs)), float(np.mean(ssims))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scale", type=int, default=3, choices=[2, 3, 4])
    p.add_argument("--arch", default="9-5-5")
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--train-dir", default="data/T91")
    p.add_argument("--bench-dir", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--cache", default=None)
    p.add_argument("--val-every", type=int, default=20)
    p.add_argument("--patience", type=int, default=0, help="stop after N validations without improvement (0 = off)")
    p.add_argument("--lr1", type=float, default=1e-4, help="lr for conv1/conv2")
    p.add_argument("--lr3", type=float, default=1e-5, help="lr for conv3")
    p.add_argument("--optim", default="sgd", choices=["sgd", "adam"])
    p.add_argument("--init", default="gauss", choices=["gauss", "kaiming"])
    p.add_argument("--bias3", type=float, default=0.0, help="initial bias of the last layer")
    p.add_argument("--lr-decay", default=None, help="comma separated epochs to multiply lr by 0.1")
    p.add_argument("--resume", default=None)
    args = p.parse_args()

    f1, f2, f3 = (int(x) for x in args.arch.split("-"))
    scale = args.scale
    bench = args.bench_dir or "data/bench/Set5"
    out = args.out or f"checkpoints/srcnn_{args.arch}_x{scale}.pth"
    cache = args.cache or f"data/t91_patches_x{scale}_{args.arch}.npz"
    os.makedirs(os.path.dirname(out), exist_ok=True)

    torch.manual_seed(1234)
    np.random.seed(1234)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'})")
    net = model.SRCNN(64, 32, f1, f2, f3).to(device)
    if args.init == "kaiming":
        for m in net.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)
    if args.bias3:
        with torch.no_grad():
            net.features[4].bias.fill_(args.bias3)
    n_weights = sum(q.numel() for q in net.parameters() if q.dim() > 1)
    print(f"SRCNN {args.arch} | scale x{scale} | weights {n_weights} | epochs {args.epochs}")
    print(f"optimizer: {args.optim} lr1={args.lr1} lr3={args.lr3} | init {args.init} | bias3 init {args.bias3}")

    if args.resume:
        net.load_state_dict(torch.load(args.resume, map_location=device)["model"])
        print(f"resumed from {args.resume}")

    param_groups = [
        {"params": [net.features[0].weight, net.features[0].bias,
                    net.features[2].weight, net.features[2].bias], "lr": args.lr1},
        {"params": [net.features[4].weight, net.features[4].bias], "lr": args.lr3},
    ]
    if args.optim == "adam":
        optimizer = torch.optim.Adam(param_groups, betas=(0.9, 0.999))
    else:
        optimizer = torch.optim.SGD(param_groups, momentum=0.9)
    milestones = [int(x) for x in args.lr_decay.split(",")] if args.lr_decay else []
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.1) if milestones else None
    criterion = nn.MSELoss()

    t0 = time.time()
    inputs, labels = data.build_train_patches(args.train_dir, scale, cache=cache)
    print(f"train patches: {len(inputs)} (33x33, stride 14, from 91 images) | prep {time.time()-t0:.1f}s")

    loader = DataLoader(data.TrainDataset(inputs, labels), batch_size=args.batch_size,
                        shuffle=True, num_workers=0, pin_memory=(device == "cuda"), drop_last=True)
    out_size = 33 - (f1 - 1) - (f2 - 1) - (f3 - 1)
    s = (33 - out_size) // 2
    print(f"network output per 33x33 input: {out_size}x{out_size} (MSE on central pixels)")

    log_path = os.path.splitext(out)[0] + "_trainlog.csv"
    with open(log_path, "w", newline="") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow(["epoch", "loss", "val_psnr", "val_ssim", "seconds"])
        best = -1.0
        stale = 0
        for epoch in range(1, args.epochs + 1):
            net.train()
            total, count = 0.0, 0
            te = time.time()
            for x, y in loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                x, y = data.augment_batch(x, y)
                target = y[:, :, s:s + out_size, s:s + out_size]
                pred = net(x)
                loss = criterion(pred, target)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total += loss.item() * x.size(0)
                count += x.size(0)
            loss_avg = total / count
            dt = time.time() - te

            psnr = ssim = ""
            if epoch % args.val_every == 0 or epoch == args.epochs:
                pv, sv = evaluate_bench(net, bench, scale, device)
                psnr, ssim = f"{pv:.4f}", f"{sv:.4f}"
                if pv > best:
                    best = pv
                    stale = 0
                    torch.save({"model": net.state_dict(), "arch": args.arch, "scale": scale,
                                "epoch": epoch, "psnr": pv}, out)
                else:
                    stale += 1
                print(f"epoch {epoch:5d}/{args.epochs} | loss {loss_avg:.6f} | "
                      f"Set5 PSNR {pv:.4f} dB | SSIM {sv:.4f} | {dt:.1f}s", flush=True)
                if args.patience and stale >= args.patience:
                    writer.writerow([epoch, f"{loss_avg:.8f}", psnr, ssim, f"{dt:.2f}"])
                    print(f"early stop: no improvement for {stale} validations")
                    break
            else:
                print(f"epoch {epoch:5d}/{args.epochs} | loss {loss_avg:.6f} | {dt:.1f}s", flush=True)
            writer.writerow([epoch, f"{loss_avg:.8f}", psnr, ssim, f"{dt:.2f}"])
            if scheduler:
                scheduler.step()

    torch.save({"model": net.state_dict(), "arch": args.arch, "scale": scale,
                "epoch": args.epochs}, os.path.splitext(out)[0] + "_last.pth")
    print(f"done. best Set5 PSNR {best:.4f} dB -> {out}")


if __name__ == "__main__":
    main()
