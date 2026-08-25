import argparse
import time

import torch

from dtcwt.torch import Transform1d, Transform2d, Transform3d


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dimension", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--channels", type=int, default=3)
    parser.add_argument("--size", type=int)
    parser.add_argument("--levels", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()

    device = torch.device(args.device)
    default_sizes = {1: 65536, 2: 512, 3: 64}
    size = args.size or default_sizes[args.dimension]
    shape = (args.batch, args.channels) + (size,) * args.dimension
    x = torch.randn(*shape, device=device)
    transform_class = {1: Transform1d, 2: Transform2d, 3: Transform3d}[args.dimension]
    transform = transform_class().to(device=device, dtype=x.dtype).eval()
    with torch.inference_mode():
        for _ in range(3):
            reconstructed = transform.inverse(transform(x, nlevels=args.levels))
        synchronize(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        for _ in range(args.iterations):
            reconstructed = transform.inverse(transform(x, nlevels=args.levels))
        synchronize(device)
    elapsed = (time.perf_counter() - start) / args.iterations
    result = {
        "device": str(device),
        "dimension": args.dimension,
        "shape": list(x.shape),
        "levels": args.levels,
        "milliseconds": elapsed * 1000,
        "images_per_second": args.batch / elapsed,
        "max_reconstruction_error": (reconstructed - x).abs().max().item(),
    }
    if device.type == "cuda":
        result["peak_memory_mb"] = torch.cuda.max_memory_allocated(device) / 2**20
        result["gpu"] = torch.cuda.get_device_name(device)
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
