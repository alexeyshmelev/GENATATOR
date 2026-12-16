// Match the binary, noncausal ModernBERT SDPA mask on CUDA without a CPU distance matrix.
#include <cuda_runtime.h>
#include <cfloat>
#include <cstdint>

__global__ void make_masks(float const* mask, float* global, float* local,
                           int n, int radius, int count) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  int row = idx / n;
  int col = idx - row * n;
  float g = mask[col] == 1.f ? 0.f : -FLT_MAX;
  global[idx] = g;
  local[idx] = abs(row - col) <= radius ? g : -FLT_MAX;
}
extern "C" int h100_masks(float const* mask, float* global, float* local,
                           int n, int radius, std::uintptr_t stream) {
  if (n <= 0 || n > 32768 || radius < 0) return -1;
  int count = n*n;
  make_masks<<<(count+255)/256,256,0,reinterpret_cast<cudaStream_t>(stream)>>>(
      mask,global,local,n,radius,count);
  return static_cast<int>(cudaGetLastError());
}
