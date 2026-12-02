// Sample Hopper (sm_90a) GEMM kernel with intentional traps for testing `gpudyno dryrun`.
#include <cuda_bf16.h>

#define M 4096
#define N 4096
#define K 4096

__global__ void sample_h200_gemm_naive(const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C) {
    // Simulated Hopper WGMMA loop with excessive GPU-scope fences (anti-pattern on H200)
    // wgmma.mma_async
    __threadfence();
    __threadfence();
    __threadfence();
    __syncthreads();
}
