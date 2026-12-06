// Candidate variable-tail Large residual + vectorized FP32 LayerNorm + BF16 projection cast.
// Welford expressions/order follow pinned ATen a8d6afb layer_norm_kernel.cu.
// Normal CUDA math only; no fast math or reassociation contract changes.
#include <cuda_runtime.h>
#include <c10/util/BFloat16.h>
#include <cstdint>
#include <cmath>

using BF16 = c10::BFloat16;
namespace {
template<typename T> struct alignas(sizeof(T) * 4) Vec4 { T val[4]; };
struct WelfordDataLN {
    float mean, sigma2, count;
    __device__ WelfordDataLN(float m=0.f, float s=0.f, float c=0.f):mean(m),sigma2(s),count(c){}
};
template<typename U> __device__ WelfordDataLN online(U val, WelfordDataLN const& curr_sum) {
    U delta = val - curr_sum.mean;
    U new_count = curr_sum.count + 1.f;
    U new_mean = curr_sum.mean + delta * (1.f / new_count);
    return {new_mean, curr_sum.sigma2 + delta * (val - new_mean), new_count};
}
__device__ WelfordDataLN combine(WelfordDataLN dataB, WelfordDataLN dataA) {
    using U = decltype(dataB.count);
    U delta = dataB.mean - dataA.mean;
    U count = dataA.count + dataB.count;
    U mean, sigma2;
    if (count > decltype(dataB.count){0}) {
        auto coef = 1.f / count;
        auto nA = dataA.count * coef;
        auto nB = dataB.count * coef;
        mean = nA * dataA.mean + nB * dataB.mean;
        sigma2 = dataA.sigma2 + dataB.sigma2 + delta * delta * dataA.count * nB;
    } else { mean = U(0); sigma2 = U(0); }
    return {mean, sigma2, count};
}

__global__ void residual_norm(
    float const* residual, BF16 const* branch, float const* gamma,
    float* rounded_residual, BF16* normalized, float* means, float* rstds,
    int N, float eps, float alpha) {
    extern __shared__ float buf[];
    int row = blockIdx.x, numx = blockDim.x * blockDim.y;
    int thrx = threadIdx.x + threadIdx.y * blockDim.x;
    int n_vec = N / 4;
    auto const* old_vec = reinterpret_cast<Vec4<float> const*>(residual + row * N);
    auto const* branch_vec = reinterpret_cast<Vec4<BF16> const*>(branch + row * N);
    auto* residual_vec = reinterpret_cast<Vec4<float>*>(rounded_residual + row * N);
    float cached0[4], cached1[4];
    WelfordDataLN wd;
    int iteration = 0;
    for (int i = thrx; i < n_vec; i += numx, ++iteration) {
        Vec4<float> prior = old_vec[i], sum;
        Vec4<BF16> added = branch_vec[i];
        #pragma unroll
        for (int ii = 0; ii < 4; ++ii) {
            // Pinned ufunc/add.h: self + alpha * other, opmath float.
            float value = prior.val[ii] + alpha * float(added.val[ii]);
            sum.val[ii] = value;
            if (iteration == 0) cached0[ii] = value; else cached1[ii] = value;
            wd = online(value, wd);
        }
        residual_vec[i] = sum;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        WelfordDataLN other{__shfl_down_sync(0xffffffff, wd.mean, offset),
                            __shfl_down_sync(0xffffffff, wd.sigma2, offset),
                            __shfl_down_sync(0xffffffff, wd.count, offset)};
        wd = combine(wd, other);
    }
    float* meansigma = buf;
    float* counts = buf + blockDim.y;
    for (int offset = blockDim.y / 2; offset > 0; offset /= 2) {
        if (threadIdx.x == 0 && threadIdx.y >= offset && threadIdx.y < 2 * offset) {
            int y = threadIdx.y - offset;
            meansigma[2*y] = wd.mean; meansigma[2*y+1] = wd.sigma2; counts[y] = wd.count;
        }
        __syncthreads();
        if (threadIdx.x == 0 && threadIdx.y < offset) {
            WelfordDataLN other{meansigma[2*threadIdx.y], meansigma[2*threadIdx.y+1], counts[threadIdx.y]};
            wd = combine(wd, other);
        }
        __syncthreads();
    }
    if (thrx == 0) { meansigma[0] = wd.mean; meansigma[1] = wd.sigma2 / float(N); }
    __syncthreads();
    float mean = meansigma[0], rstd = ::rsqrtf(meansigma[1] + eps);
    auto const* gamma_vec = reinterpret_cast<Vec4<float> const*>(gamma);
    auto* output_vec = reinterpret_cast<Vec4<BF16>*>(normalized + row * N);
    iteration = 0;
    for (int i = thrx; i < n_vec; i += numx, ++iteration) {
        Vec4<float> scale = gamma_vec[i];
        Vec4<BF16> out;
        #pragma unroll
        for (int ii = 0; ii < 4; ++ii) {
            float value = iteration == 0 ? cached0[ii] : cached1[ii];
            float y = scale.val[ii] * (rstd * (value - mean));
            out.val[ii] = BF16(y);
        }
        output_vec[i] = out;
    }
    if (thrx == 0) {
        if (means != nullptr) means[row] = mean;
        if (rstds != nullptr) rstds[row] = rstd;
    }
}
}

extern "C" char const* residual_norm_build_id() {
    return "Torch2.5.1-a8d6afb;SM80;N1024;FP32residual+BF16branch;nativeWelford128;gammaonly;BF16out;normalmath;candidate-variable-T21-through1024";
}
extern "C" int residual_norm_attributes(int* output) {
    cudaFuncAttributes a;
    auto status = cudaFuncGetAttributes(&a, residual_norm);
    if (status != cudaSuccess) return int(status);
    output[0] = a.binaryVersion; output[1] = a.numRegs; output[2] = int(a.localSizeBytes); output[3] = 24;
    return 0;
}
extern "C" int residual_norm_launch(
    float const* residual, void const* branch, float const* gamma,
    float* rounded, void* normalized, float* means, float* rstds,
    int rows, int width, float eps, float alpha, std::uintptr_t stream) {
    if (!residual || !branch || !gamma || !rounded || !normalized || (rows < 21 || rows > 1024) || width != 1024 || eps != 1.e-5f || alpha != 1.f) return -1;
    residual_norm<<<rows, dim3(32, 4), 24, reinterpret_cast<cudaStream_t>(stream)>>>(residual, static_cast<BF16 const*>(branch), gamma, rounded, static_cast<BF16*>(normalized), means, rstds, width, eps, alpha);
    return int(cudaGetLastError());
}
