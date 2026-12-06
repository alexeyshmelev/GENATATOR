// B1 inference leaf proofs, pinned to Torch2.5.1 native formulas. No fast math.
#include <cuda_runtime.h>
#include <c10/util/BFloat16.h>
#include <cmath>
#include <cstdint>

using BF16 = c10::BFloat16;
static_assert(sizeof(BF16) == 2, "BF16 pointer ABI");
namespace {
__global__ void exact_geglu(BF16 const* input, BF16* output, std::int64_t rows, int width) {
  std::int64_t index = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= rows * width) return;
  std::int64_t row = index / width;
  int column = int(index % width);
  float x = float(input[row * (2 * width) + column]);
  float gate = float(input[row * (2 * width) + width + column]);
  constexpr float kAlpha = M_SQRT1_2;
  float activated = (x * 0.5f) * (1.0f + ::erf(x * kAlpha));
  BF16 rounded_activation(activated);
  output[index] = BF16(float(rounded_activation) * gate);
}

__device__ __forceinline__ float original_relu(float x) {
  return ::isnan(x) ? x : ::max(x, 0.0f);
}
__global__ void exact_dpfp(float const* input, float* output, int tokens) {
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= tokens * 384) return;
  int row = index / 384, feature = index % 384;
  int j = feature & 127, shift = (feature >> 7) + 1;
  int k = (j - shift + 128) & 127;
  float a = input[row * 64 + (j & 63)];
  float b = input[row * 64 + (k & 63)];
  if (j >= 64) a = -a;
  if (k >= 64) b = -b;
  output[index] = original_relu(a) * original_relu(b);
}

template <typename T>
__global__ void exact_reverse_add(T const* forward, T const* reverse, T* output, int tokens, int width) {
  std::int64_t index = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= std::int64_t(tokens) * width) return;
  std::int64_t row = index / width;
  int column = int(index % width);
  // Original operand roles/order: out_f + flip(out_r), one output rounding.
  output[index] = T(float(forward[index]) + float(reverse[(tokens - 1 - row) * width + column]));
}
int status() { auto error = cudaGetLastError(); return error == cudaSuccess ? 0 : -1000 - int(error); }
}

extern "C" char const* pointwise_build_id() {
  return "Torch2.5.1;SM80;exact-erf-BF16-round-gate;DPFP64-nu3;ordered-reverse-add;no-fast-math";
}
extern "C" int geglu_bf16(void const* input, void* output, std::int64_t rows, int width, std::uintptr_t stream) {
  if (!input || !output || rows <= 0 || width <= 0) return -1;
  exact_geglu<<<(rows * width + 255) / 256, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<BF16 const*>(input), static_cast<BF16*>(output), rows, width);
  return status();
}
extern "C" int dpfp_fp32(float const* input, float* output, int tokens, std::uintptr_t stream) {
  if (!input || !output || (tokens != 20 && tokens != 1024)) return -1;
  exact_dpfp<<<(tokens * 384 + 255) / 256, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(input, output, tokens);
  return status();
}
extern "C" int reverse_add_bf16(void const* forward, void const* reverse, void* output, int tokens, int width, std::uintptr_t stream) {
  if (!forward || !reverse || !output || tokens <= 0 || width <= 0) return -1;
  exact_reverse_add<<<(std::int64_t(tokens) * width + 255) / 256, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<BF16 const*>(forward), static_cast<BF16 const*>(reverse), static_cast<BF16*>(output), tokens, width);
  return status();
}
extern "C" int reverse_add_fp32(float const* forward, float const* reverse, float* output, int tokens, int width, std::uintptr_t stream) {
  if (!forward || !reverse || !output || tokens <= 0 || width <= 0) return -1;
  exact_reverse_add<<<(std::int64_t(tokens) * width + 255) / 256, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(forward, reverse, output, tokens, width);
  return status();
}
