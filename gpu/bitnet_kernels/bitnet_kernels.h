#include <cuda_runtime.h>
#include <math_constants.h>
#include <math.h>
#include <mma.h>
#include <iostream>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>


#if (((__CUDACC_VER_MAJOR__ == 11) && (__CUDACC_VER_MINOR__ >= 4)) || (__CUDACC_VER_MAJOR__ > 11))
#define TVM_ENABLE_L2_PREFETCH 1
#else
#define TVM_ENABLE_L2_PREFETCH 0
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
#define TVM_ENBALE_EFFICIENT_SMEM_PTR_CAST 1
#else
#define TVM_ENBALE_EFFICIENT_SMEM_PTR_CAST 0
#endif

template <typename T1, typename T2>
__device__ void decode_i2s_to_i8s(T1 *_i2s, T2 *_i8s, const int N = 16)
{
  // Bounds validation: check N is within safe range and pointers are non-null
  if (N <= 0 || N > 1024 || _i2s == nullptr || _i8s == nullptr) {
    return; // Reject invalid parameters
  }
  // convert 8 int2b_t to 8 int8b_t -> 2 int32
  uint *i8s = reinterpret_cast<uint *>(_i8s);

  // i2s = {e0, e4, e8, e12, e1, e5, e9, e13, e2, e6, e10, e14, e3, e7, e11, e15}
  uint const i2s = *_i2s;

  static constexpr uint immLut = (0xf0 & 0xcc) | 0xaa;     // 0b11101010
  static constexpr uint BOTTOM_MASK = 0x03030303;          // 0xf -> 0b11 select 0,3
  static constexpr uint I4s_TO_I8s_MAGIC_NUM = 0x00000000; 

#pragma unroll
  for (int i = 0; i < (N / 4); i++)
  {
    asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n"
                 : "=r"(i8s[i])
                 : "r"(i2s >> (2 * i)), "n"(BOTTOM_MASK), "n"(I4s_TO_I8s_MAGIC_NUM), "n"(immLut));
    i8s[i] = __vsubss4(i8s[i], 0x02020202);
  }
}

// Forward declaration of bounds checking helpers for device pointer arithmetic
__device__ inline bool safe_index_in_range(long long idx, long long max_size) {
  return idx >= 0 && idx < max_size;
}

__device__ inline bool safe_offset_arithmetic(long long base, long long offset, long long max_size) {
  // Check for overflow: (base + offset) must not exceed max_size and must be >= 0
  if (offset < 0 || base < 0) return false;
  if (offset > max_size - base) return false; // Prevents overflow
  return (base + offset) < max_size;
}

/**
 * Template parameter validation helpers
 * Ensures kernel launch parameters are valid and respect hardware limits
 */
namespace kernel_config {
    // Hardware constraints
    static constexpr int MAX_BLOCK_SIZE = 1024;
    static constexpr int MAX_DIMENSION = 65536;  // Max grid/block dimension
    static constexpr int MAX_SHARED_MEMORY = 98304; // 96KB per block
    
    // Compile-time template parameter validation
    template<int V>
    struct validate_positive {
        static_assert(V > 0, "Template parameter must be positive");
    };
    
    template<int M, int N, int K, int ws_num, int K_block_size, int N_block_size>
    struct validate_kernel_params {
        static_assert(M > 0 && M <= MAX_DIMENSION, "M parameter out of range");
        static_assert(N > 0 && N <= MAX_DIMENSION, "N parameter out of range");
        static_assert(K > 0 && K <= MAX_DIMENSION, "K parameter out of range");
        static_assert(ws_num > 0, "ws_num must be positive");
        static_assert(K_block_size > 0 && K_block_size <= K, "K_block_size invalid");
        static_assert(N_block_size > 0 && N_block_size <= N, "N_block_size invalid");
        static_assert(K_block_size * N_block_size <= MAX_BLOCK_SIZE, "Block size exceeds hardware limit");
    };
}

/**
 * Shared memory configuration validation
 * Ensures threadblock size is compatible with shared memory allocation
 */
__device__ inline bool validate_shared_memory_config(int block_size, size_t shared_mem_bytes) {
    // Maximum shared memory per thread on most modern GPUs: ~96KB
    // Allow safe margin: 80KB per threadblock
    const size_t MAX_SHARED_PER_BLOCK = 81920; // 80KB
    return shared_mem_bytes <= MAX_SHARED_PER_BLOCK && block_size > 0 && block_size <= 1024;
}

template <int M, int N, int K, int ws_num, int K_block_size, int N_block_size>
__global__ void __launch_bounds__(128) ladder_int8xint2_kernel(int8_t* __restrict__ A, int8_t* __restrict__ B, __nv_bfloat16* __restrict__ dtype_transform, __nv_bfloat16* __restrict__ s, __nv_bfloat16* __restrict__ ws) {
  constexpr int K_per_loop = 16;
  constexpr int wmma_K = 32;
  constexpr int wmma_N = 16;
  int in_thread_C_local[1];
  signed char A_local[K_per_loop];
  int B_reshape_local[1];
  signed char B_decode_local[K_per_loop];
  int red_buf0[1];
  in_thread_C_local[0] = 0;
  #pragma unroll
  for (int k_0 = 0; k_0 < K/(K_per_loop * K_block_size); ++k_0) {
    *(int4*)(A_local + 0) = *(int4*)(A + ((k_0 * K_per_loop * K_block_size) + (((int)threadIdx.x) * K_per_loop)));
    B_reshape_local[0] = *(int*)(B + 
      (((int)blockIdx.x) * N_block_size * K / 4) + 
      (k_0 * K_block_size * K_per_loop * wmma_N / 4) +
      ((((int)threadIdx.x) >> 1) * wmma_K * wmma_N / 4) +
      ((((int)threadIdx.y) >> 3) * (wmma_K * wmma_N / 2) / 4) + 
      ((((int)threadIdx.x) & 1) * (wmma_K * wmma_N / 4) / 4) + 
      ((((int)threadIdx.y) & 7) * (wmma_K / 2) / 4)
      );
    decode_i2s_to_i8s(B_reshape_local, B_decode_local, 16);
    #pragma unroll
    for (int k_2_0 = 0; k_2_0 < 4; ++k_2_0) {
      in_thread_C_local[0] = __dp4a(*(int *)&A_local[((k_2_0 * 4))],*(int *)&B_decode_local[((k_2_0 * 4))], in_thread_C_local[0]);
    }
  }
  red_buf0[0] = in_thread_C_local[0];
  #pragma unroll
  for (int offset = K_block_size/2; offset > 0; offset /= 2) {
    red_buf0[0] += __shfl_down_sync(__activemask(), red_buf0[0], offset, K_block_size);
  }
  // Compute output indices with overflow protection
  long long out_idx_check = ((long long)blockIdx.x * N_block_size) + (long long)threadIdx.y;
  int out_idx = ((((int)blockIdx.x) * N_block_size) + ((int)threadIdx.y));
  int ws_idx = out_idx / (N / ws_num);
  // Validate indices before memory access
  if (threadIdx.x == 0 && safe_index_in_range(out_idx_check, (long long)M * N) && safe_index_in_range((long long)ws_idx, ws_num))
    dtype_transform[out_idx] = (__nv_bfloat16)(((float)red_buf0[0])/(float)s[0]*(float)ws[ws_idx]);
}