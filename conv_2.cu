#include "conv.cuh"

#define a(_n, _x, _y, _c) a[(_n) * H * W * C + (_x) * W * C + (_y) * C + (_c)]
#define w(_k, _x, _y, _c) w[(_k) * R * S * C + (_x) * S * C + (_y) * C + (_c)]
#define b(_n, _x, _y, _k) b[(_n) * H * W * K + (_x) * W * K + (_y) * K + (_k)]

static constexpr int BLOCK = 16;

// INT8 (Unaltered)
template <>
KernelConfig get_kernel_config<int8_t>() {
    KernelConfig config;
    config.grid = dim3((H + BLOCK - 1) / BLOCK, (W + BLOCK - 1) / BLOCK);
    config.block = dim3(BLOCK, BLOCK);
    config.shared_memory_size = 0;  // Use default shared memory size
    return config;
}

template <>
__global__ void conv2d_cuda_kernel<int8_t, int>(const int8_t *__restrict__ a, const int8_t *__restrict__ w,
                                                int8_t *__restrict__ b) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < H && j < W) {
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
                int result = 0;
                for (int c = 0; c < C; ++c) {
                    int x = i - R / 2, y = j - S / 2;
                    for (int r = 0; r < R; ++r) {
                        for (int s = 0; s < S; ++s) {
                            if (!(x < 0 || x >= H || y < 0 || y >= W)) {
                                result += static_cast<int>(a(n, x, y, c)) * static_cast<int>(w(k, r, s, c));
                            }
                            y++;
                        }
                        x++;
                        y -= S;
                    }
                }
                b(n, i, j, k) = static_cast<int8_t>(result);
            }
        }
    }
}

// HALF (Optimized with Shared Memory)
template <>
KernelConfig get_kernel_config<half_t>() {
    KernelConfig config;
    config.grid = dim3((H + BLOCK - 1) / BLOCK, (W + BLOCK - 1) / BLOCK);
    config.block = dim3(BLOCK, BLOCK);
    // Calculate the size of the shared memory tile needed for the input tensor.
    // The tile size must accommodate the block's computation area plus the kernel halo.
    config.shared_memory_size = (BLOCK + R - 1) * (BLOCK + S - 1) * sizeof(half_t);
    return config;
}

template <>
__global__ void conv2d_cuda_kernel<half_t, float>(const half_t *__restrict__ a, const half_t *__restrict__ w,
                                                  half_t *__restrict__ b) {
    // Define the shared memory tile for input 'a'.
    // Its dimensions are larger than the block to include the halo required by the convolution filter.
    __shared__ half_t a_tile[(BLOCK + R - 1)][(BLOCK + S - 1)];

    // Calculate the global output coordinates (i, j) for this thread.
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;

    // Early exit for threads outside the output tensor dimensions.
    if (i >= H || j >= W) {
        return;
    }

    // Get the thread's local coordinates within the block.
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // Calculate the top-left corner of the block's target output tile.
    const int tile_i_base = blockIdx.x * blockDim.x;
    const int tile_j_base = blockIdx.y * blockDim.y;
    
    // The top-left corner of the input tile in global memory, considering the filter halo.
    const int x_start = tile_i_base - R / 2;
    const int y_start = tile_j_base - S / 2;

    // These loops iterate over each element of the output tensor `b` this thread is responsible for.
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            float result = 0.0f; // Use float for accumulation to maintain precision.

            // Iterate over input channels. For each channel, load a tile and compute.
            for (int c = 0; c < C; ++c) {
                
                // Cooperatively load the input tile from global memory into shared memory.
                // Each thread in the block loads one or more elements of the tile.
                // A grid-stride loop is used in case the tile is larger than the block.
                int thread_1d_idx = ty * blockDim.x + tx;
                int tile_size = (BLOCK + R - 1) * (BLOCK + S - 1);

                for (int l = thread_1d_idx; l < tile_size; l += blockDim.x * blockDim.y) {
                    int h = l / (BLOCK + S - 1); // local tile row
                    int w = l % (BLOCK + S - 1); // local tile col

                    int global_x = x_start + h;
                    int global_y = y_start + w;

                    // Check for boundaries and pad with zero if out of bounds.
                    if (global_x >= 0 && global_x < H && global_y >= 0 && global_y < W) {
                        a_tile[h][w] = a(n, global_x, global_y, c);
                    } else {
                        a_tile[h][w] = static_cast<half_t>(0.0f);
                    }
                }
                
                // Synchronize to ensure all threads have finished loading the tile.
                __syncthreads();

                // Perform the convolution using data from the fast shared memory tile.
                for (int r = 0; r < R; ++r) {
                    for (int s = 0; s < S; ++s) {
                        // Correctly cast to float for multiplication and accumulation.
                        result += static_cast<float>(a_tile[tx + r][ty + s]) * static_cast<float>(w(k, r, s, c));
                    }
                }

                // Synchronize to ensure all threads are done with the current tile
                // before loading the tile for the next input channel.
                __syncthreads();
            }
            // Write the final accumulated result to global memory.
            b(n, i, j, k) = static_cast<half_t>(result);
        }
    }
}