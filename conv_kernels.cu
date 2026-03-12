
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include "../include/conv_kernels.cuh"

// =============================================================================
// BASELINE IMPLEMENTATION (PROVIDED - DO NOT MODIFY)
// =============================================================================
// This is an intentionally inefficient implementation for comparison purposes.

static __device__ __forceinline__ size_t idx3(int batch_index, int row, int col,
                                               int height, int width) {
    return static_cast<size_t>(batch_index) * height * width +
           static_cast<size_t>(row) * width +
           col;
}

__global__ void kernel_conv2d_baseline(const float* __restrict__ input_images,
                                       const float* __restrict__ kernel,
                                       float* __restrict__ output_images,
                                       int batch_size, int height, int width,
                                       int kernel_size) {
    int batch_index = blockIdx.z;

    int row = blockIdx.y * blockDim.y + threadIdx.x;  // Note: threadIdx.x for row
    int col = blockIdx.x * blockDim.x + threadIdx.y;  // Note: threadIdx.y for col

    if (batch_index >= batch_size || row >= height || col >= width) {
        return;
    }

    int radius = (kernel_size - 1) / 2;
    float accumulated_value = 0.0f;

    for (int kernel_row = 0; kernel_row < kernel_size; ++kernel_row) {
        int input_row = row + kernel_row - radius;
        if (input_row < 0 || input_row >= height) continue;

        for (int kernel_col = 0; kernel_col < kernel_size; ++kernel_col) {
            int input_col = col + kernel_col - radius;
            if (input_col < 0 || input_col >= width) continue;

            float ip_pixel = input_images[idx3(batch_index, input_row, input_col,
                                                   height, width)];
            float kernel_weight = kernel[kernel_row * kernel_size + kernel_col];
            accumulated_value += ip_pixel * kernel_weight;
        }
    }

    output_images[idx3(batch_index, row, col, height, width)] = accumulated_value;
}

void conv2d_baseline(const float* input, const float* kernel, float* output,
                     int batch_size, int height, int width, int kernel_size,
                     cudaStream_t stream) {
    dim3 threads_per_block(16, 16, 1);
    dim3 blocks_per_grid(
        (width + threads_per_block.x - 1) / threads_per_block.x,
        (height + threads_per_block.y - 1) / threads_per_block.y,
        batch_size
    );

    kernel_conv2d_baseline<<<blocks_per_grid, threads_per_block, 0, stream>>>(
        input, kernel, output, batch_size, height, width, kernel_size
    );
}

// =============================================================================
// VARIANT 1: GLOBAL-MEMORY ACCESS PATTERN (BANDWIDTH EFFICIENCY)
// =============================================================================
// TODO: Restructure the thread/data mapping so that the hardware can merge
//       per-thread loads into fewer, fuller memory transactions.
//
// GOAL:
// - Increase effective global-memory bandwidth by maximizing bytes used per
//   transaction and minimizing transactions per warp.
//
// WHAT TO MEASURE (before & after):
// - L1TEX/L2: average bytes used per sector (aim ~32/32 for 32B sectors).
// - Global load efficiency / requested vs. delivered bytes.
// - DRAM read throughput (GB/s) and “transactions per request” counters.
// - Kernel time and MPix/s.
//
// HINTS (discovery-oriented):
// - Inspect how a warp’s threads (lane 0..31) walk the image in memory.
//   Are neighboring lanes reading neighboring addresses, or are they striding?
// - Revisit your mapping from (threadIdx.x, threadIdx.y) → (row, col).
//   Which dimension in memory is contiguous, and do lanes advance along it?
// - Consider block shapes where each warp spans one logical row of the tile
//   rather than splitting a warp across multiple rows.
// - The order of inner loops matters: move the loop that advances along the
//   contiguous memory dimension into the per-lane direction.
// - When alignment permits, loading wider types (e.g., 16-byte aligned chunks)
//   reduces the number of memory transactions. Handle tails safely.
//
// =============================================================================


__global__ void kernel_conv2d_variant1(const float* __restrict__ input_images,
                                       const float* __restrict__ kernel,
                                       float* __restrict__ output_images,
                                       int batch_size, int height, int width,
                                       int kernel_size) {
    int batch_index = blockIdx.z;

    int row = blockIdx.y * blockDim.y + threadIdx.y;  // Note: threadIdx.x for row
    int col = blockIdx.x * blockDim.x + threadIdx.x;  // Note: threadIdx.y for col
    //ensuring memory coalescing

    if (batch_index >= batch_size || row >= height || col >= width) {
        return;
    }

    int radius = (kernel_size - 1) / 2;
    float accumulated_value = 0.0f;

    for (int kernel_row = 0; kernel_row < kernel_size; ++kernel_row) {
        int input_row = row + kernel_row - radius;
        if (input_row < 0 || input_row >= height) continue;

        for (int kernel_col = 0; kernel_col < kernel_size; ++kernel_col) {
            int input_col = col + kernel_col - radius;
            if (input_col < 0 || input_col >= width) continue;

            float ip_pixel = input_images[idx3(batch_index, input_row, input_col,
                                                   height, width)];
            float kernel_weight = kernel[kernel_row * kernel_size + kernel_col];
            accumulated_value += ip_pixel * kernel_weight;
        }
    }

    output_images[idx3(batch_index, row, col, height, width)] = accumulated_value;
}

void conv2d_variant1(const float* input, const float* kernel, float* output,
                     int batch_size, int height, int width, int kernel_size,
                     cudaStream_t stream) {
    dim3 threads_per_block(32, 8, 1);
    dim3 blocks_per_grid(
        (width + threads_per_block.x - 1) / threads_per_block.x,
        (height + threads_per_block.y - 1) / threads_per_block.y,
        batch_size
    );

    kernel_conv2d_variant1<<<blocks_per_grid, threads_per_block, 0, stream>>>(
        input, kernel, output, batch_size, height, width, kernel_size
    );
}

// =============================================================================
// VARIANT 2: ON-CHIP MEMORY (SHARED + CONSTANT)
// =============================================================================
//
// In this task, you will explore the different levels of the GPU memory hierarchy
// and analyze how they impact performance.
//
// Begin by profiling the naive convolution implementation using NVIDIA Nsight Compute.
// Record key metrics such as memory bandwidth utilization, cache hit rates, IPC, and
// other relevant performance indicators.
//
// Next, study the various GPU memory types — both on-chip and off-chip — and discuss
// their access latencies and bandwidths. Explain which of these memories are being
// used by the naive convolution kernel and how.
//
// Then, implement Variant 2 by modifying the kernel to make use of different on-chip
// memory spaces. Specifically, explore the use of shared memory and constant memory
// to improve data reuse and reduce global memory traffic.
//
// After your optimization, re-profile the kernel and report changes in cache
// utilization, bandwidth utilization, and overall performance.
//
// Finally, observe and explain an interesting phenomenon: certain optimizations may
// increase memory bandwidth utilization while decreasing cache hit rates, yet still
// lead to better performance. Provide a detailed reasoning for why this happens,
// relating it to reduced cache dependence, more efficient data reuse, and improved
// throughput across the GPU memory hierarchy.
//
// =============================================================================



    __constant__ float onChipKernel[11*11];

__global__ void kernel_conv2d_variant2(const float* __restrict__ input_images,
                                       float* __restrict__ output_images,
                                       int batch_size, int height, int width,
                                       int kernel_size)
{
    int radius = (kernel_size - 1) / 2;
    int shared_h = blockDim.y + 2 * radius;
    int shared_w = blockDim.x + 2 * radius;
    extern __shared__ float shared_ip_image[];

    int batch_index = blockIdx.z;
    int ty = threadIdx.y;
    int tx = threadIdx.x;
    int by = blockIdx.y;
    int bx = blockIdx.x;
    int shared_mem_size = shared_w * shared_h;
    int current_thread = ty * blockDim.x + tx;
    int threads_per_block = blockDim.x * blockDim.y;
    // int col = blockIdx.x * blockDim.x + threadIdx.x;  // Note: threadIdx.y for col
    // int row = blockIdx.y * blockDim.y + threadIdx.y;  // Note: threadIdx.x for row

    if (batch_index >= batch_size) {
        return;
    }
    int block_col = bx * blockDim.x - radius;
    int block_row = by * blockDim.y - radius;
    //continue from here!
    for (int y = ty; y < shared_h; y += blockDim.y) {
        for (int x = tx; x < shared_w; x += blockDim.x) {
            int global_col = block_col + x;
            int global_row = block_row + y;
            
            int s_idx = y * shared_w + x;

            if (global_row < 0 || global_row >= height || global_col < 0 || global_col >= width) {
                shared_ip_image[s_idx] = 0.0f;
            } else {
                shared_ip_image[s_idx] = input_images[idx3(batch_index, global_row, global_col, height, width)];
            }
        }
    }
    __syncthreads();
    int output_col = bx * blockDim.x + tx;
    int output_row = by * blockDim.y + ty;
    
    if( output_row >= height || output_col >= width){
        return ;
    }
    float accumulated_value = 0.0f;
    for(int k_row = 0; k_row < kernel_size; k_row++){
        for(int k_col = 0; k_col < kernel_size; k_col++){
            int s_col = tx + k_col;
            int s_row = ty + k_row;

            float ip_pixel = shared_ip_image[s_row * shared_w + s_col];
            float kernel_weight = onChipKernel[k_row * kernel_size + k_col];

            accumulated_value += ip_pixel * kernel_weight;
        }
    }
    // shared_ip_image[threadIdx.y][threadIdx.x] = input_image[idx3(batch_index, row, col, height, width)];
    
    output_images[idx3(batch_index, output_row, output_col, height, width)] = accumulated_value;
}

void conv2d_variant2(const float* input, const float* kernel, float* output,
                     int batch_size, int height, int width, int kernel_size,
                     cudaStream_t stream) {

    // Your code here
    cudaMemcpyToSymbol(onChipKernel, kernel, kernel_size*kernel_size*sizeof(float));
    dim3 threads_per_block(32, 8, 1);
    dim3 blocks_per_grid(
        (width + threads_per_block.x - 1) / threads_per_block.x,
        (height + threads_per_block.y - 1) / threads_per_block.y,
        batch_size
    );
    int radius = (kernel_size - 1) / 2;
    int shared_h = threads_per_block.y + 2 * radius;
    int shared_w = threads_per_block.x + 2 * radius;
   
    size_t shared_mem_size = shared_h * shared_w * sizeof(float);
    kernel_conv2d_variant2<<<blocks_per_grid, threads_per_block, shared_mem_size, stream>>>(
        input, output, batch_size, height, width, kernel_size
    );
}

    // Your code here


// =============================================================================
// VARIANT 3: REGISTER-LEVEL OPTIMIZATION AND DATA LOCALITY
// =============================================================================
//
// In this task, you will investigate the role of the GPU’s register file and
// how exploiting data locality at the thread level can further improve
// performance beyond what shared and global memory optimizations achieve.
//
// Begin by profiling your previous variant and examine metrics related to
// register utilization, instruction-level parallelism (ILP), and arithmetic
// efficiency. Observe how many registers are used per thread and whether
// memory operations still dominate execution time.
//
// Next, study how the GPU register file serves as the fastest storage resource
// available to each thread. Think about ways to reuse data already loaded into
// registers to reduce redundant memory accesses and improve computational
// intensity. Consider whether each thread could perform more useful work by
// computing multiple nearby output elements rather than just one.
//
// Modify the kernel to take advantage of this thread-level reuse and the
// available registers. After your optimization, re-profile and report changes
// in achieved FLOP/s, register utilization, and memory bandwidth usage.
//
// Finally, discuss in your report how locality within the register file and
// the reuse of data across computations can reduce memory pressure and improve
// throughput. Relate your findings to the GPU’s execution model and to the
// balance between register usage, occupancy, and ILP.
//
// =============================================================================




// =============================================================================
// KERNEL: VARIANT 3 (Thread Coarsening / Register Tiling)
// =============================================================================
#define ELEMS_PER_THREAD 4
__global__ void kernel_conv2d_variant3(const float* __restrict__ input_images,
                                       float* __restrict__ output_images,
                                       int batch_size, int height, int width,
                                       int kernel_size)
{
 
    int radius = (kernel_size - 1) / 2;
    
    // The output tile width is getting  handled by this BLOCK
    int output_tile_width = blockDim.x * ELEMS_PER_THREAD;
    int output_tile_height = blockDim.y;

    // The required Shred Memory tile dimensons 
    int shared_w = output_tile_width + 2 * radius;
    int shared_h = output_tile_height + 2 * radius;

    // Dynamic shared memory allocation
    extern __shared__ float s_img[];

    int batch_index = blockIdx.z;
    if (batch_index >= batch_size) return;

    int ty = threadIdx.y;
    int tx = threadIdx.x;
    

    int tid = ty * blockDim.x + tx;
    int num_threads = blockDim.x * blockDim.y;

    // Top-left corner of the o/p tile in global mem
    int block_out_row = blockIdx.y * blockDim.y;
    int block_out_col = blockIdx.x * (blockDim.x * ELEMS_PER_THREAD);

    // Top-left corner of the i/p tile 
    int block_in_row = block_out_row - radius;
    int block_in_col = block_out_col - radius;

    // COOPERATIVE LOAD INTO SHARED MEMORY
    // The shared memory tile is larger than the number of threads. 
    // We treat shred memory as a 1D array and loop to fill it.
    
    int total_smem_elems = shared_w * shared_h;

    for (int i = tid; i < total_smem_elems; i += num_threads) {
        int s_r = i / shared_w;
        int s_c = i % shared_w;

        int global_r = block_in_row + s_r;
        int global_c = block_in_col + s_c;

        float val = 0.0f;
        // Boundary checking
        if (global_r >= 0 && global_r < height && global_c >= 0 && global_c < width) {
            val = input_images[idx3(batch_index, global_r, global_c, height, width)];
        }
        s_img[i] = val;
    }

    __syncthreads(); 

 
    // Register reuse computation

    
    // Registers to accumulate results for ELEMS_PER_THREAD pixels
    float accumulators[ELEMS_PER_THREAD];
    
    // Initializing registers
    #pragma unroll
    for (int i = 0; i < ELEMS_PER_THREAD; i++) {
        accumulators[i] = 0.0f;
    }

    // Checking if this thread calculates valid rows
    int g_out_row = block_out_row + ty;

    if (g_out_row < height) {
        
        // Looping over the convolution kernel
        for (int ky = 0; ky < kernel_size; ky++) {
            for (int kx = 0; kx < kernel_size; kx++) {
                
                // weight from Const Mem(
                float weight = onChipKernel[ky * kernel_size + kx];

                // Base Shred Mem row for this kernel row
                int s_row = ty + ky;

                // For each pixel this thread is responsible for:
                #pragma unroll
                for (int i = 0; i < ELEMS_PER_THREAD; i++) {
                    // Calculate column in shred mem
                    // (thread_x * ELEMS) + offset_i + kernel_x
                    int s_col = (tx * ELEMS_PER_THREAD) + i + kx;
                    
                    // Read from shared mem and accumulate
                    accumulators[i] += s_img[s_row * shared_w + s_col] * weight;
                }
            }
        }


        // write into global mem
      
        for (int i = 0; i < ELEMS_PER_THREAD; i++) {
            int g_out_col = block_out_col + (tx * ELEMS_PER_THREAD) + i;

            if (g_out_col < width) {
                output_images[idx3(batch_index, g_out_row, g_out_col, height, width)] = accumulators[i];
            }
        }
    }
}


void conv2d_variant3(const float* input, const float* kernel, float* output,
                     int batch_size, int height, int width, int kernel_size,
                     cudaStream_t stream) {

    // Copy Kernel to Const Mem
    cudaMemcpyToSymbolAsync(onChipKernel, kernel, kernel_size * kernel_size * sizeof(float), 0, cudaMemcpyHostToDevice, stream);

    
    // We use fewer threads in X because each thread does 4x work.
    // 32x8 = 256 threads per block.
    // But effective output width is 32 * 4 = 128 pixels wide.
    dim3 threads_per_block(32, 8, 1);

   
    // Width is divided by (blockDim.x * ELEMS_PER_THREAD) because of thread coarsening
    int b_op_height = threads_per_block.y;
    int per_thread_elements = ELEMS_PER_THREAD;
    int b_op_width = threads_per_block.x * per_thread_elements;

    dim3 blocks_per_grid(
        (width + b_op_width - 1) / b_op_width,
        (height + b_op_height - 1) / b_op_height,
        batch_size
    );

  
    int radius = (kernel_size - 1) / 2;
    int shared_h = b_op_height + 2 * radius;
    int shared_w = b_op_width + 2 * radius;
    size_t shared_mem_size = shared_w * shared_h * sizeof(float);

    
    kernel_conv2d_variant3<<<blocks_per_grid, threads_per_block, shared_mem_size, stream>>>(
        input, output, batch_size, height, width, kernel_size
    );
}

    // Your code here


// =============================================================================
// BONUS: MULTI-STREAM CONCURRENT EXECUTION
// =============================================================================
//
// In this task, use Nsight Systems to understand the end-to-end timeline and
// then improve throughput by overlapping independent work with CUDA streams.
//
// GOAL:
// - Reduce idle gaps on the copy and compute engines by overlapping operations
//   (e.g., host to device transfers with kernel execution) across a large batch.
//
// WHAT TO EXAMINE IN NSIGHT SYSTEMS (BEFORE):
// - Are H2D/D2H copies serialized with kernel launches?
// - Do copy engines (C/E) or SMs sit idle between batches?
// - Where are the longest gaps on the timeline (host prep, copies, kernels)?
//
// WHAT TO MEASURE (before & after):
// - End-to-end time per full batch; GPU utilization (%), copy engine utilization.
// - Degree of overlap visible on the NSYS timeline (copies concurrent with kernels).
// - Any change in kernel performance (avoid starving compute with too many small chunks).
//
// =============================================================================


void conv2d_variant4(const float* input, const float* kernel, float* output,
                     int batch_size, int height, int width, int kernel_size,
                     cudaStream_t stream) {
    // TODO: Configure and launch

    // Your code here
}

// =============================================================================
// BONUS ROUND
// =============================================================================


void conv2d_bonus(const float* input, const float* kernel1, const float* kernel2,
                  float* output, int batch_size, int height, int width,
                  int kernel_size, cudaStream_t stream) {
    // TODO: Implement multi-stream version
    // You can reuse any of your previous kernels

    // Your code here
}