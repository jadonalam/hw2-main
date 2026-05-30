import time
import torch
import numpy as np

from basics.vit import ViT


def measure_forward_time(
    patch_size,
    img_size=224,
    batch_size=16,
    d_model=384,
    num_heads=6,
    num_blocks=6,
    dropout=0.1,
    warmup_steps=5,
    timed_steps=20,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = ViT(
        img_size=img_size,
        patch_size=patch_size,
        d_model=d_model,
        num_heads=num_heads,
        num_blocks=num_blocks,
        dropout=dropout,
    ).to(device)

    model.eval()

    x = torch.randn(batch_size, 3, img_size, img_size, device=device)

    # Warmup steps
    with torch.no_grad():
        for _ in range(warmup_steps):
            _ = model(x)

    if device == "cuda":
        torch.cuda.synchronize()

    times = []

    # Timed steps
    with torch.no_grad():
        for _ in range(timed_steps):
            if device == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()

            _ = model(x)

            if device == "cuda":
                torch.cuda.synchronize()

            end = time.perf_counter()

            times.append(end - start)

    mean_time = np.mean(times)
    std_time = np.std(times)

    return mean_time, std_time


patch_sizes = [8, 16, 32]

for P in patch_sizes:
    mean_time, std_time = measure_forward_time(P)
    num_patches = (224 // P) ** 2

    print(
        f"P={P}, "
        f"N={num_patches}, "
        f"mean={mean_time:.6f}s, "
        f"std={std_time:.6f}s"
    )