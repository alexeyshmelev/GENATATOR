// Local 129-position backward. Each CTA evaluates one intersecting 64x64
// (query,key) block. Native attention supplies output, LSE and Philox state.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <cstdint>
#include <type_traits>

using B = __nv_bfloat16;
using namespace nvcuda;
using ull = unsigned long long;

// Philox4x32-10, subsequence zero, random access to a group of four.
__device__ uint4 philox(ull seed, ull group) {
    uint4 x = make_uint4(unsigned(group),unsigned(group >> 32),0,0);
    unsigned a = unsigned(seed), b = unsigned(seed >> 32);
    #pragma unroll
    for (int i = 0; i < 10; ++i) {
        const unsigned m = 0xD2511F53u, n = 0xCD9E8D57u;
        x = make_uint4(__umulhi(n,x.z)^x.y^a, n*x.z, __umulhi(m,x.x)^x.w^b, m*x.x);
        a += 0x9E3779B9u;
        b += 0xBB67AE85u;
    }
    return x;
}

template <class Left, class Right>
__device__ void product(const B* a, const B* b, float* dst) {
    constexpr bool a_row = std::is_same<Left, wmma::row_major>::value;
    constexpr bool b_row = std::is_same<Right, wmma::row_major>::value;
    int warp = threadIdx.x / 32;
    #pragma unroll
    for (int i=0;i<2;++i) {
        int row = (warp/4 + 2*i)*16;
        int col = (warp%4)*16;
        wmma::fragment<wmma::matrix_a,16,16,16,B,Left> lhs;
        wmma::fragment<wmma::matrix_b,16,16,16,B,Right> rhs;
        wmma::fragment<wmma::accumulator,16,16,16,float> acc;
        wmma::fill_fragment(acc,0.f);
        #pragma unroll
        for (int k=0;k<64;k+=16) {
            wmma::load_matrix_sync(lhs,a+(a_row ? row*64+k : k*64+row),64);
            wmma::load_matrix_sync(rhs,b+(b_row ? k*64+col : col*64+k),64);
            wmma::mma_sync(acc,lhs,rhs,acc);
        }
        wmma::store_matrix_sync(dst+row*64+col,acc,64,wmma::mem_row_major);
    }
}

using Row = wmma::row_major;
using Col = wmma::col_major;

// Match the two-lane, eight-element striped reduction used in the native
// 64x64 backward before rounding the score gradient to BF16.
__global__ void row_delta(const B* y, const B* dy, float* delta, int n, int padded) {
    int lane=threadIdx.x%2;
    int row=blockIdx.x*64+threadIdx.x/2;
    int head=blockIdx.y;
    float sum=0.f;
    if (row<n) {
        #pragma unroll
        for (int base=lane*8;base<64;base+=16) {
            #pragma unroll
            for (int col=0;col<8;col++) {
                int i=(head*padded+row)*64+base+col;
                sum+=float(y[i])*float(dy[i]);
            }
        }
    }
    sum+=__shfl_xor_sync(0xffffffff,sum,1);
    if (!lane && row<n) delta[head*n+row]=sum;
}

__global__ void local_grad(const B* q, const B* k, const B* v, const B* dy,
                            const B* bias, const float* lse, const float* delta, float* partial,
                            int n, int padded, int pitch, int stride, float dropout, ull seed, ull offset,
                            const int64_t* device_seed, const int64_t* device_offset) {
    if (device_seed) {
        seed = static_cast<ull>(*device_seed);
        offset = static_cast<ull>(*device_offset);
    }
    int h=blockIdx.z, region=blockIdx.x;
    int start=blockIdx.y*64, key=start+(region-1)*64;
    if (key<0 || key>=n) return;
    int query_offset=(h*padded+start)*64, key_offset=(h*padded+key)*64;
    __shared__ float score[4096], grad[4096];
    __shared__ __align__(32) unsigned short storage[8192];
    B* dp=reinterpret_cast<B*>(storage);
    B* prob=dp+4096;
    product<Row,Col>(q+query_offset,k+key_offset,score);
    product<Row,Col>(dy+query_offset,v+key_offset,grad);
    __syncthreads();
    float factor=float(1.0/(1.0-double(dropout)));
    #pragma unroll
    for (int idx=threadIdx.x*4;idx<4096;idx+=1024) {
        int row=start+idx/64, col=key+idx%64;
        ull position=offset+(ull(h)*n+row)*n+col;
        uint4 random=philox(seed,position/4);
        uint4 next;
        if (position%4) next=philox(seed,position/4+1);
        #pragma unroll
        for (int t=0;t<4;t++) {
            int p=idx+t;
            if (row<n && col+t<n && abs(row-col-t)<=64 && float(bias[row*stride+col+t])==0.f) {
                int j=int(position%4)+t;
                unsigned r=j<4 ? (&random.x)[j] : (&next.x)[j-4];
                float keep=(float(r)*2.3283064365386963e-10f+1.1641532182693481e-10f)>dropout?factor:0.f;
                B a=B(expf(score[p]*0.125f-lse[h*pitch+row]));
                dp[p]=B((grad[p]*keep-delta[h*n+row])*float(a)*0.125f);
                prob[p]=B(float(a)*float(B(keep)));
            } else {
                dp[p]=B(0.f);
                prob[p]=B(0.f);
            }
        }
    }
    __syncthreads();
    int span=gridDim.z*padded*64;
    product<Row,Row>(dp,k+key_offset,partial+region*span+query_offset);
    product<Col,Row>(dp,q+query_offset,partial+(3+region)*span+key_offset);
    product<Col,Row>(prob,dy+query_offset,partial+(6+region)*span+key_offset);
}

__global__ void reduce_tiles(const float* partial, B* dst, int blocks, int span) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if (i>=span) return;
    int tile=(i/4096)%blocks;
    int axis=blockIdx.y;
    const float* x=partial+axis*3*span+i;
    bool prev=tile>0, next=tile+1<blocks;
    float total=x[span];
    if (axis==0 ? prev : next) total+=x[0];
    if (axis==0 ? next : prev) total+=x[2*span];
    dst[axis*span+i]=B(total);
}

extern "C" int h100_band_grad(const B* q, const B* k, const B* v, const B* dy,
                               const B* y, const B* bias, const float* lse, float* delta, float* partial, B* out,
                               int heads, int n, int pitch, int stride, float dropout, ull seed, ull offset,
                               const int64_t* device_seed, const int64_t* device_offset,
                               std::uintptr_t stream) {
    if (heads<1 || heads>32 || n<1 || n>32768 || pitch<n || stride<n) return -1;
    auto s=reinterpret_cast<cudaStream_t>(stream);
    int blocks=(n+63)/64, span=blocks*4096*heads;
    row_delta<<<dim3(blocks,heads),128,0,s>>>(y,dy,delta,n,blocks*64);
    int status=int(cudaGetLastError());
    if (status) return status;
    local_grad<<<dim3(3,blocks,heads),256,0,s>>>(q,k,v,dy,bias,lse,delta,partial,n,blocks*64,pitch,stride,dropout,
                                                seed,offset,device_seed,device_offset);
    int code=int(cudaGetLastError());
    if (code) return code;
    reduce_tiles<<<dim3(span/256,3),256,0,s>>>(partial,out,blocks,span);
    return int(cudaGetLastError());
}
