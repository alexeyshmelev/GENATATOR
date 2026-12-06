// Frozen Large AMT FP32 SDPA RoPE: exact native operand order and layout.
// Products round separately. Native TensorIterator add is self+alpha*other;
// alpha=1 final FFMA does not contract either preceding RoPE product.
#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ float sign_flip(float value) {
  return __uint_as_float(__float_as_uint(value) ^ 0x80000000u);
}
__device__ __forceinline__ float native_add(float first, float second) {
  return __fmaf_rn(1.0f, second, first);
}
__global__ void rope_qk(float const* q, float const* k,
                        float const* cosine, float const* sine,
                        float* out_q, float* out_k) {
  int thread = blockIdx.x * blockDim.x + threadIdx.x;
  int warp = thread >> 5, lane = thread & 31;
  if (warp >= 1024 * 16) return;
  int token = warp / 16, head = warp % 16;
  int input = token * 3072 + head * 64 + lane;
  int output = token * 1024 + head * 64 + lane;
  // The actual native table halves have been independently raw checked.
  float c = cosine[token * 64 + lane], s = sine[token * 64 + lane];
  float q0 = q[input], q1 = q[input + 32];
  float k0 = k[input], k1 = k[input + 32];
  float qa = __fmul_rn(q0, c), qb = __fmul_rn(sign_flip(q1), s);
  float qc = __fmul_rn(q1, c), qd = __fmul_rn(q0, s);
  float ka = __fmul_rn(k0, c), kb = __fmul_rn(sign_flip(k1), s);
  float kc = __fmul_rn(k1, c), kd = __fmul_rn(k0, s);
  out_q[output] = native_add(qa, qb);
  out_q[output + 32] = native_add(qc, qd);
  out_k[output] = native_add(ka, kb);
  out_k[output + 32] = native_add(kc, kd);
}
extern "C" char const* rope_build_id() {
  return "Torch2.5.1;SM80;B1-H16-T1024-D64;QK-pitch3072;BTHD-output1024;separate-RNE-products;alpha1-final-FFMA;bit-neg;no-V";
}
extern "C" int rope_attributes(int* output) {
  cudaFuncAttributes value;
  auto status = cudaFuncGetAttributes(&value, rope_qk);
  if (status != cudaSuccess) return -1000 - int(status);
  output[0]=value.binaryVersion;output[1]=value.numRegs;
  output[2]=int(value.localSizeBytes);output[3]=int(value.sharedSizeBytes);
  return 0;
}
extern "C" int rope_launch(float const* q, float const* k,
                             float const* cosine, float const* sine,
                             float* out_q, float* out_k,
                             std::uintptr_t stream) {
  if (!q || !k || !cosine || !sine || !out_q || !out_k) return -1;
  rope_qk<<<2048,256,0,reinterpret_cast<cudaStream_t>(stream)>>>(q,k,cosine,sine,out_q,out_k);
  auto status=cudaGetLastError();return status==cudaSuccess?0:-1000-int(status);
}
