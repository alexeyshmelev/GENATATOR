// DPFP leaves for instance-local AMT. No fast math; all accumulation is FP32.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

namespace {
__device__ __forceinline__ float relu(float x) {
  return isnan(x) ? x : fmaxf(x, 0.0f);
}
template <typename T>
__device__ __forceinline__ float signed_feature(T const* row, int j, int width) {
  float x = float(row[j % width]);
  return relu(j < width ? x : -x);
}
template <typename T>
__global__ void dpfp_forward(T const* input, T* output, int rows, int width, int nu) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  int expanded = 2 * width, features = expanded * nu;
  if (index >= rows * features) return;
  int row = index / features, feature = index % features;
  int j = feature % expanded, shift = feature / expanded + 1;
  int k = (j - shift + expanded) % expanded;
  output[index] = T(signed_feature(input + row * width, j, width)
                  * signed_feature(input + row * width, k, width));
}
__global__ void dpfp_backward(float const* input, float const* gradient,
                              float* output, int rows, int width, int nu) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= rows * width) return;
  int row = index / width, column = index % width;
  float x = input[index];
  if (x == 0.0f) { output[index] = 0.0f; return; }
  int expanded = 2 * width, features = expanded * nu;
  int j = column + (x < 0.0f ? width : 0);
  float const* values = input + row * width;
  float const* grad = gradient + row * features;
  float result = 0.0f;
  // The repeated tensor contributes first, in cat input order. Autograd
  // then visits the individual roll nodes in reverse creation order.
  for (int shift = 1; shift <= nu; ++shift) {
    int before = (j - shift + expanded) % expanded;
    result += grad[(shift - 1) * expanded + j] * signed_feature(values, before, width);
  }
  for (int shift = nu; shift >= 1; --shift) {
    int after = (j + shift) % expanded;
    result += grad[(shift - 1) * expanded + after] * signed_feature(values, after, width);
  }
  output[index] = x < 0.0f ? -result : result;
}
int status() { return int(cudaGetLastError()); }
}

extern "C" int amt_dpfp_forward(void const* input, void* output, int rows,
                                 int width, int nu, int dtype, std::uintptr_t stream) {
  if (!input || !output || rows < 1 || width < 1 || nu < 1 || nu > 2 * width) return -1;
  int count = rows * 2 * width * nu;
  auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
  if (dtype == 0)
    dpfp_forward<<<(count + 255) / 256, 256, 0, cuda_stream>>>(
        static_cast<float const*>(input), static_cast<float*>(output), rows, width, nu);
  else if (dtype == 1)
    dpfp_forward<<<(count + 255) / 256, 256, 0, cuda_stream>>>(
        static_cast<__nv_bfloat16 const*>(input), static_cast<__nv_bfloat16*>(output), rows, width, nu);
  else return -2;
  return status();
}
extern "C" int amt_dpfp_backward(float const* input, float const* gradient,
                                  float* output, int rows, int width, int nu,
                                  std::uintptr_t stream) {
  if (!input || !gradient || !output || rows < 1 || width < 1 || nu < 1 || nu > 2 * width) return -1;
  int count = rows * width;
  dpfp_backward<<<(count + 255) / 256, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      input, gradient, output, rows, width, nu);
  return status();
}
