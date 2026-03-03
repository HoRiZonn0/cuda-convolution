#include "conv.cuh" 
#define a(_n, _x, _y, _c) a[(_n) * H * W * C + (_x) * W * C + (_y) * C + (_c)]
#define w(_k, _x, _y, _c) w[(_k) * R * S * C + (_x) * S * C + (_y) * C + (_c)]
#define b(_n, _x, _y, _k) b[(_n) * H * W * K + (_x) * W * K + (_y) * K + (_k)]

static constexpr int BLOCK_OUT_H = 16; // 每个线程块计算的输出高度
static constexpr int BLOCK_OUT_W = 16; // 每个线程块计算的输出宽度
static constexpr int BLOCK_SIZE_X = BLOCK_OUT_W; // 线程块维度X 
static constexpr int BLOCK_SIZE_Y = BLOCK_OUT_H; // 线程块维度Y

static constexpr int TILE_DEPTH = 32;
 
static constexpr int SHMEM_IN_H = BLOCK_OUT_H + R - 1;
static constexpr int SHMEM_IN_W = BLOCK_OUT_W + S - 1;

//INT8
template <>
KernelConfig get_kernel_config<int8_t>() {
    KernelConfig config;
    config.grid = dim3((W + BLOCK_OUT_W - 1) / BLOCK_OUT_W,
                       (H + BLOCK_OUT_H - 1) / BLOCK_OUT_H,
                       N * K);
    // 线程块大小
    config.block = dim3(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    // 共享内存大小计算：
    config.shared_memory_size = (SHMEM_IN_H * SHMEM_IN_W * TILE_DEPTH + R * S * TILE_DEPTH) * sizeof(int8_t);
    return config;
}
template <>
__global__ void conv2d_cuda_kernel<int8_t, int>(const int8_t *__restrict__ a, const int8_t *__restrict__ w,
                                                int8_t *__restrict__ b) {
    extern __shared__ int8_t shmem_data[];
    int8_t *shmem_in = shmem_data;
    int8_t *shmem_w = &shmem_data[SHMEM_IN_H * SHMEM_IN_W * TILE_DEPTH];
    const int tx = threadIdx.x; // 0 to BLOCK_SIZE_X - 1
    const int ty = threadIdx.y; // 0 to BLOCK_SIZE_Y - 1
    const int thread_id_in_block = ty * BLOCK_SIZE_X + tx;

    // 线程块在网格中的起始输出坐标
    const int block_out_y_start = blockIdx.y * BLOCK_OUT_H;
    const int block_out_x_start = blockIdx.x * BLOCK_OUT_W;

    const int n = blockIdx.z / K; // N-th batch
    const int k = blockIdx.z % K; // K-th output channel

    // 累加器在寄存器中，用于存储当前线程负责的输出像素的累加结果
    int output_pixel_acc = 0;

    // 循环遍历所有输入通道，以 TILE_DEPTH 为步长
    for (int c_start = 0; c_start < C; c_start += TILE_DEPTH) {
        for (int i_sh = thread_id_in_block; i_sh < SHMEM_IN_H * SHMEM_IN_W * TILE_DEPTH; i_sh += (BLOCK_SIZE_X * BLOCK_SIZE_Y)) {
            const int shmem_flat_idx = i_sh;
            const int shmem_c = shmem_flat_idx % TILE_DEPTH; // 共享内存中的通道偏移
            const int shmem_xy_flat = shmem_flat_idx / TILE_DEPTH; // 共享内存中的 (x,y) 扁平化索引
            const int shmem_x = shmem_xy_flat % SHMEM_IN_W; // 共享内存中的 x 坐标
            const int shmem_y = shmem_xy_flat / SHMEM_IN_W; // 共享内存中的 y 坐标

            // 计算全局内存中的对应输入坐标
            const int global_in_x = block_out_y_start + shmem_y - R / 2;
            const int global_in_y = block_out_x_start + shmem_x - S / 2;
            const int global_c = c_start + shmem_c; // 全局通道索引

            // 检查全局坐标是否在有效范围内
            if (global_in_x >= 0 && global_in_x < H &&
                global_in_y >= 0 && global_in_y < W &&
                global_c < C) {
                shmem_in[shmem_flat_idx] = a(n, global_in_x, global_in_y, global_c);
            } else {
                shmem_in[shmem_flat_idx] = 0; // 填充零，处理边界条件
            }
        }

        for (int i_sh = thread_id_in_block; i_sh < R * S * TILE_DEPTH; i_sh += (BLOCK_SIZE_X * BLOCK_SIZE_Y)) {
            const int shmem_flat_idx = i_sh;
            const int shmem_c = shmem_flat_idx % TILE_DEPTH; // 共享内存中的通道偏移
            const int shmem_rs_flat = shmem_flat_idx / TILE_DEPTH; // 共享内存中的 (r,s) 扁平化索引
            const int shmem_s = shmem_rs_flat % S; // 共享内存中的 s 坐标
            const int shmem_r = shmem_rs_flat / S; // 共享内存中的 r 坐标
            const int global_c = c_start + shmem_c; // 全局通道索引

            // 检查全局通道是否在有效范围内
            if (global_c < C) {
                shmem_w[shmem_flat_idx] = w(k, shmem_r, shmem_s, global_c);
            } else {
                shmem_w[shmem_flat_idx] = 0; // 填充零
            }
        }    
        __syncthreads();// 确保所有数据都已从全局内存加载到共享内存，才能开始计算
        const int out_local_y = ty;
        const int out_local_x = tx;
        // 遍历卷积核的维度 (r, s)
        for (int r = 0; r < R; ++r) {
            for (int s = 0; s < S; ++s) {
                // 计算当前卷积核元素对应的共享内存中输入瓦片的坐标
                const int shmem_in_y = out_local_y + r;
                const int shmem_in_x = out_local_x + s;
                // 遍历 TILE_DEPTH 个通道，使用 __dp4a 进行 4 个 int8_t 元素的乘加
                for (int c_tile_packed = 0; c_tile_packed < TILE_DEPTH; c_tile_packed += 4) {
                    // 从共享内存中获取打包的 int8_t 值 (4个int8_t打包成一个int)
                    const int a_packed = *reinterpret_cast<const int*>(&shmem_in[shmem_in_y * SHMEM_IN_W * TILE_DEPTH + shmem_in_x * TILE_DEPTH + c_tile_packed]);
                    const int w_packed = *reinterpret_cast<const int*>(&shmem_w[r * S * TILE_DEPTH + s * TILE_DEPTH + c_tile_packed]);
                    // 使用 __dp4a 指令进行乘加操作
                    output_pixel_acc = __dp4a(a_packed, w_packed, output_pixel_acc);
                }
            }
        }
        // 确保所有线程完成当前 TILE_DEPTH 批次的计算和累加，才能进入下一个 TILE_DEPTH 批次
        __syncthreads();
    }
    const int global_out_x = block_out_y_start + ty;
    const int global_out_y = block_out_x_start + tx;
    // 检查输出坐标是否在有效范围内
    if (global_out_x < H && global_out_y < W) {
        b(n, global_out_x, global_out_y, k) = static_cast<int8_t>(output_pixel_acc);
    }
}
// HALF
template <>
KernelConfig get_kernel_config<half_t>() {
    KernelConfig config;
    config.grid = dim3((H + BLOCK - 1) / BLOCK, (W + BLOCK - 1) / BLOCK);
    config.block = dim3(BLOCK, BLOCK);
    config.shared_memory_size = 0;  // Use default shared memory size
    return config;
}

template <>
__global__ void conv2d_cuda_kernel<half_t, float>(const half_t *__restrict__ a, const half_t *__restrict__ w,
                                                  half_t *__restrict__ b) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < size && j < size) {
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
                float result = 0;
                for (int c = 0; c < C; ++c) {
                    int x = i - R / 2, y = j - S / 2;
                    for (int r = 0; r < R; ++r) {
                        for (int s = 0; s < S; ++s) {
                            if (!(x < 0 || x >= size || y < 0 || y >= size)) {
                                result += static_cast<int>(a(n, x, y, c)) * static_cast<int>(w(k, r, s, c));
                            }
                            y++;
                        }
                        x++;
                        y -= S;
                    }
                }
                b(n, i, j, k) = static_cast<half_t>(result);
            }
        }
    }
}