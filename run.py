import argparse
import json
import platform
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from network import Network, gradient_check

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--data-home", default=str(ROOT / "data"))
    p.add_argument("--torch-device", choices=["auto","cpu","cuda"], default="auto")
    args = p.parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.torch_device=="auto" else args.torch_device
    if device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    d = fetch_california_housing(data_home=args.data_home)
    xtr, xte, ytr, yte = train_test_split(d.data, d.target[:, None], test_size=.2, random_state=42)
    sx, sy = StandardScaler(), StandardScaler()
    xtr, xte = sx.fit_transform(xtr), sx.transform(xte)
    ytr, yte = sy.fit_transform(ytr), sy.transform(yte)
    net = Network()
    check = gradient_check(net, xtr[:4], ytr[:4])
    model = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1)).double()
    with torch.no_grad():
        for layer, w, b in zip([m for m in model if isinstance(m, nn.Linear)], net.weights, net.biases):
            layer.weight.copy_(torch.from_numpy(w.T.copy()))
            layer.bias.copy_(torch.from_numpy(b.ravel()))
    model = model.to(device)
    xt, yt = torch.from_numpy(xte).to(device), torch.from_numpy(yte).to(device)
    with torch.no_grad():
        diff = float(np.max(np.abs(net.forward(xte)[0] - model(xt).cpu().numpy())))
    rng = np.random.default_rng(42)
    losses = []
    start = time.perf_counter()
    for epoch in range(args.epochs):
        order = rng.permutation(len(xtr))
        for idx in np.array_split(order, int(np.ceil(len(order) / 256))):
            _, dw, db = net.loss_grad(xtr[idx], ytr[idx])
            net.step(dw, db, .025)
        losses.append(float(np.mean((net.forward(xtr)[0] - ytr) ** 2)))
    elapsed = time.perf_counter() - start
    pred = sy.inverse_transform(net.forward(xte)[0])
    actual = sy.inverse_transform(yte)
    np.savez_compressed(ROOT/"demo_model.npz", x_mean=sx.mean_, x_scale=sx.scale_,
                        y_mean=sy.mean_, y_scale=sy.scale_,
                        **{f"w{i}":w for i,w in enumerate(net.weights)},
                        **{f"b{i}":b for i,b in enumerate(net.biases)})
    def bench(fn):
        for _ in range(5):
            fn()
        if device=="cuda": torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(300):
            fn()
        if device=="cuda": torch.cuda.synchronize()
        return (time.perf_counter() - t) * 1000 / 300
    def torch_forward():
        with torch.no_grad():
            model(xt[:256])
    timing = {"numpy_ms": bench(lambda: net.forward(xte[:256])), "torch_ms": bench(torch_forward)}
    report = {"gradient_check": check, "initial_forward_max_difference": diff,
              "tolerance": 1e-10, "epochs": args.epochs, "train_rows": len(xtr),
              "test_rows": len(xte), "test_rmse": float(np.sqrt(np.mean((pred-actual)**2))),
              "training_seconds": elapsed, "forward_batch_256": timing,
              "device": platform.platform(), "torch_device":device, "cuda_available": torch.cuda.is_available(),
              "torch_version": torch.__version__, "numpy_version": np.__version__}
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    plt.plot(range(1, len(losses)+1), losses)
    plt.xlabel("Epoch"); plt.ylabel("Standardized training MSE"); plt.tight_layout()
    plt.savefig(out / "learning_curve.png"); plt.close()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
