import torch

print("ROCm/HIP:", torch.version.hip, "| Available:", torch.cuda.is_available())
props = torch.cuda.get_device_properties(0)
print(f"GPU: {props.name} | Arch: {props.gcnArchName} | VRAM: {props.total_memory / 1024**3:.1f} GB")

# 真正往 RX 9070 显存里塞两个矩阵并算一次 GEMM
a = torch.randn(2048, 2048, device="cuda")
b = torch.randn(2048, 2048, device="cuda")
c = a @ b
torch.cuda.synchronize()
print("GEMM OK, sum =", c.sum().item())
