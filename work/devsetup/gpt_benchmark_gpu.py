import torch
import time

size = 8192
iterations = 20

print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA: {torch.version.cuda}")

torch.backends.cuda.matmul.allow_tf32 = False

for dtype in (torch.float32, torch.float16):
    a = torch.randn(size, size, device="cuda", dtype=dtype)
    b = torch.randn(size, size, device="cuda", dtype=dtype)

    # Warm up the GPU
    for _ in range(5):
        c = a @ b

    torch.cuda.synchronize()
    start = time.perf_counter()

    for _ in range(iterations):
        c = a @ b

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    tflops = (2 * size**3 * iterations) / elapsed / 1e12

    print(f"\nPrecision: {dtype}")
    print(f"Average time: {elapsed / iterations * 1000:.2f} ms")
    print(f"Performance: {tflops:.2f} TFLOPS")

    del a, b, c
    torch.cuda.empty_cache()
