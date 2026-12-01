# Colab check: which GPU did we get, and can we build and run our own CUDA kernel here?
import os
import subprocess
import textwrap


def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()


print("GPU:", sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader"))
print("nvcc:", sh("nvcc --version | tail -2 | head -1"))
print("RAM:", sh("free -g | awk '/Mem:/ {print $2 \" GB\"}'"), "| disk free:", sh("df -h /content | awk 'NR==2 {print $4}'"))

import torch
print("torch:", torch.__version__, "| cuda:", torch.version.cuda, "| available:", torch.cuda.is_available())

# a tiny CUDA kernel (vector add), built with nvcc and run on the GPU
src = textwrap.dedent(r"""
    #include <cstdio>
    #include <cuda_runtime.h>
    __global__ void add(const float* a, const float* b, float* c, int n) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) c[i] = a[i] + b[i];
    }
    int main() {
        const int n = 1 << 20;
        float *a, *b, *c;
        cudaMallocManaged(&a, n * sizeof(float));
        cudaMallocManaged(&b, n * sizeof(float));
        cudaMallocManaged(&c, n * sizeof(float));
        for (int i = 0; i < n; i++) { a[i] = 1.0f; b[i] = 2.0f; }
        add<<<(n + 255) / 256, 256>>>(a, b, c, n);
        cudaDeviceSynchronize();
        double sum = 0;
        for (int i = 0; i < n; i++) sum += c[i];
        printf("kernel result: sum = %.0f (expected %d)\n", sum, 3 * n);
        return 0;
    }
""")
os.makedirs("/content/check", exist_ok=True)
open("/content/check/vecadd.cu", "w").write(src)
print(sh("cd /content/check && nvcc -O2 -o vecadd vecadd.cu && ./vecadd"))
