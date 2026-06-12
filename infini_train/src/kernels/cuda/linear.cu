#include "cublas_v2.h"
#include "cublasLt.h"
#include "glog/logging.h"
#include <cub/block/block_reduce.cuh>

#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::cuda {

#define CUDA_CHECK(call)                                                                                               \
    do {                                                                                                               \
        cudaError_t status = call;                                                                                     \
        if (status != cudaSuccess) {                                                                                   \
            LOG(FATAL) << "CUDA Error: " << cudaGetErrorString(status) << " at " << __FILE__ << ":" << __LINE__;       \
        }                                                                                                              \
    } while (0)

#define CUBLAS_CHECK(call)                                                                                             \
    do {                                                                                                               \
        cublasStatus_t status = call;                                                                                  \
        if (status != CUBLAS_STATUS_SUCCESS) {                                                                         \
            LOG(FATAL) << "CUBLAS Error: " << cublasGetStatusString(status) << " at " << __FILE__ << ":" << __LINE__;  \
        }                                                                                                              \
    } while (0)

std::shared_ptr<Tensor> MatmulForward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &other) {
    // =================================== 作业 ===================================
    // TODO：实现CUDA上的矩阵乘法前向计算
    // REF:
    const auto &input_dims = input->Dims();
    const auto &other_dims = other->Dims();

    CHECK_GE(input_dims.size(), 2);
    CHECK_EQ(input_dims.size(), other_dims.size());
    CHECK(input->Dtype() == other->Dtype());
    CHECK(input->GetDevice() == other->GetDevice());

    const int64_t batch_size = std::accumulate(input_dims.begin(), input_dims.end() - 2, int64_t{1}, std::multiplies<int64_t>{});
    
    const int64_t M = input_dims[input_dims.size() - 2];
    const int64_t K = input_dims[input_dims.size() - 1];
    const int64_t N = other_dims[other_dims.size() - 1];

    CHECK_EQ(other_dims[other_dims.size() - 2], K);
    for(size_t i = 0; i + 2 < input_dims.size(); ++i){
        CHECK_EQ(input_dims[i], other_dims[i]);
    }

    std::vector<int64_t> output_dims = input_dims;
    output_dims.back() = N;
    auto output = std::make_shared<Tensor>(output_dims, input->Dtype(), input->GetDevice());

    const int m = static_cast<int>(M);
    const int n = static_cast<int>(N);
    const int k = static_cast<int>(K);
    const float alpha = 1.0f;
    const float beta = 0.0f;

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSgemmStridedBatched(
        handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha,
        static_cast<const float *>(other->DataPtr()), n, K * N,
        static_cast<const float *>(input->DataPtr()), k, M * K,
        &beta, static_cast<float *>(output->DataPtr()), n, M * N,
        static_cast<int>(batch_size)));

    CUBLAS_CHECK(cublasDestroy(handle));
    return output;
    // =================================== 作业 ===================================
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
MatmulBackward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &other,
               const std::shared_ptr<Tensor> &grad_output) {
    // =================================== 作业 ===================================
    // TODO：实现CUDA上的矩阵乘法反向传播
    // REF:
    const auto &input_dims = input->Dims();
    const auto &other_dims = other->Dims();
    const auto &grad_dims = grad_output->Dims();

    CHECK_GE(input_dims.size(), 2);
    CHECK_EQ(input_dims.size(), other_dims.size());
    CHECK_EQ(input_dims.size(), grad_dims.size());

    const int64_t batch_size = std::accumulate(input_dims.begin(), input_dims.end() - 2, int64_t{1}, std::multiplies<int64_t>{});
    const int64_t M = input_dims[input_dims.size() - 2];
    const int64_t K = input_dims[input_dims.size() - 1];
    const int64_t N = other_dims[other_dims.size() - 1];

    CHECK_EQ(other_dims[other_dims.size() - 2], K);
    CHECK_EQ(grad_dims[grad_dims.size() - 2], M);
    CHECK_EQ(grad_dims[grad_dims.size() - 1], N);

    auto grad_input = std::make_shared<Tensor>(input_dims, input->Dtype(), input->GetDevice());
    auto grad_other = std::make_shared<Tensor>(other_dims, other->Dtype(), other->GetDevice());

    const int m = static_cast<int>(M);
    const int n = static_cast<int>(N);
    const int k = static_cast<int>(K);

    const int batch = static_cast<int>(batch_size);
    const float alpha = 1.0f;
    const float beta = 0.0f;

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    // grad_input(M,K) = grad_output(M,N) * other(K,N)^T
    CUBLAS_CHECK(cublasSgemmStridedBatched(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, k, m, n, &alpha,
        static_cast<const float *>(other->DataPtr()), n, K * N,
        static_cast<const float *>(grad_output->DataPtr()), n, M * N,
        &beta, static_cast<float *>(grad_input->DataPtr()), k, M * K,
        batch));

    // grad_other(K,N) = input(M,K)^T * grad_output(M,N)
    CUBLAS_CHECK(cublasSgemmStridedBatched(
        handle, CUBLAS_OP_N, CUBLAS_OP_T, n, k, m, &alpha,
        static_cast<const float *>(grad_output->DataPtr()), n, M * N,
        static_cast<const float *>(input->DataPtr()), k, M * K,
        &beta, static_cast<float *>(grad_other->DataPtr()), n, K * N,
        batch));

    CUBLAS_CHECK(cublasDestroy(handle));
    return {grad_input, grad_other};
    // =================================== 作业 ===================================
}

__global__ void BiasCopyKernel(float *output, const float *bias, int bs, int out_features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bs * out_features) {
        return;
    }
    int j = idx % out_features;
    output[idx] = bias[j];
}

std::shared_ptr<Tensor> LinearForward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
                                      bool transpose, const std::shared_ptr<Tensor> &bias) {

    /*
        !transpose: output = input * weight + bias
        output[*, out_features] = input[*, in_features] * weight[in_features, out_features] + bias[out_features]

        transpose:  output = input * weight^T + bias
        output[*, out_features] = input[*, in_features] * weight[out_features, in_features]^T + bias[out_features]
    */

    const auto &input_dims = input->Dims();
    CHECK_GE(input_dims.size(), 2);
    const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(), 1, std::multiplies<int64_t>{});
    const int64_t in_features = *input_dims.rbegin();

    const auto &weight_dims = weight->Dims();
    CHECK_EQ(weight_dims.size(), 2);
    CHECK_EQ(in_features, weight_dims[transpose ? 1 : 0]);

    // As for cublas:
    // C = alpha * op(B) * op(A) + beta * C
    // Dimensions:
    //   input:  (bs, in_features)
    //   weight: (in_features, out_features) or (out_features, in_features) if transposed
    //   output: (bs, out_features)
    const int64_t out_features = weight_dims[transpose ? 0 : 1];

    auto output_dims = input_dims;
    *output_dims.rbegin() = out_features;
    auto output = std::make_shared<Tensor>(output_dims, DataType::kFLOAT32, input->GetDevice());

    if (bias) {
        CHECK_EQ(bias->Dims().size(), 1);
        CHECK_EQ(bias->Dims()[0], out_features);
        int threads_per_block = 256;
        int num_blocks = (bs * out_features + threads_per_block - 1) / threads_per_block;
        BiasCopyKernel<<<num_blocks, threads_per_block>>>(
            static_cast<float *>(output->DataPtr()), static_cast<const float *>(bias->DataPtr()), bs, out_features);
    } else {
        output->Fill<float>(0.0f);
    }

    const float alpha = 1.0f;
    const float beta = 1.0f;
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    if (transpose) {
        // weight is [out_features, in_features] here

        // output = input * weight.T --> output.T = weight * input.T
        // C = output.T[out_features, bs]
        // A = weight.T[in_features, out_features]
        // B = input.T[in_features, bs]
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, out_features, bs, in_features, &alpha,
                                 static_cast<const float *>(weight->DataPtr()), in_features,
                                 static_cast<const float *>(input->DataPtr()), in_features, &beta,
                                 static_cast<float *>(output->DataPtr()), out_features));
    } else {
        // output = input * weight --> output.T =  weight.T * input.T
        // C = output.T[out_features, bs]
        // A = weight.T[out_features, in_features]
        // B = input.T[in_features, bs]
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, out_features, bs, in_features, &alpha,
                                 static_cast<const float *>(weight->DataPtr()), out_features,
                                 static_cast<const float *>(input->DataPtr()), in_features, &beta,
                                 static_cast<float *>(output->DataPtr()), out_features));
    }
    CUBLAS_CHECK(cublasDestroy(handle));
    return output;
}

template <int BLOCK_SIZE>
__global__ void ReduceColumnsKernel(const float *__restrict__ input, float *__restrict__ output, int num_rows,
                                    int num_cols) {
    using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
    __shared__ typename BlockReduce::TempStorage temp_storage;

    int row = blockIdx.x;
    float sum = 0.0f;

    for (int col = threadIdx.x; col < num_cols; col += blockDim.x) { sum += input[row * num_cols + col]; }

    float reduced = BlockReduce(temp_storage).Sum(sum);

    if (threadIdx.x == 0) {
        output[row] = reduced;
    }
}

namespace {

// For a very large reduction dimension, cuBLAS selects an architecture-dependent
// split-K configuration. Fix the reduction configuration explicitly so that the
// accumulation order remains stable across GPUs with different SM counts and
// does not drift from the reference training trajectory.
cublasStatus_t GemmLargeKSplitK(cublasOperation_t transa, cublasOperation_t transb, int m, int n, int k,
                                const float *alpha, const float *A, int lda, const float *B, int ldb,
                                const float *beta, float *C, int ldc) {
    constexpr int kAlgoId = 1;
    constexpr int kTileId = CUBLASLT_MATMUL_TILE_128x32;
    constexpr int kSplitKNum = 9;
    constexpr int kCtaSwizzling = 1;

    cublasLtHandle_t lt_handle = nullptr;
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    void *workspace = nullptr;

    auto cleanup = [&]() {
        if (workspace) {
            cudaFree(workspace);
        }
        if (c_desc) {
            cublasLtMatrixLayoutDestroy(c_desc);
        }
        if (b_desc) {
            cublasLtMatrixLayoutDestroy(b_desc);
        }
        if (a_desc) {
            cublasLtMatrixLayoutDestroy(a_desc);
        }
        if (op_desc) {
            cublasLtMatmulDescDestroy(op_desc);
        }
        if (lt_handle) {
            cublasLtDestroy(lt_handle);
        }
    };

    cublasStatus_t status = cublasLtCreate(&lt_handle);
    if (status != CUBLAS_STATUS_SUCCESS) {
        return status;
    }
    status = cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    if (status != CUBLAS_STATUS_SUCCESS) {
        cleanup();
        return status;
    }
    status = cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa));
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb));
    }
    const int a_rows = (transa == CUBLAS_OP_N) ? m : k;
    const int a_cols = (transa == CUBLAS_OP_N) ? k : m;
    const int b_rows = (transb == CUBLAS_OP_N) ? k : n;
    const int b_cols = (transb == CUBLAS_OP_N) ? n : k;
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_32F, a_rows, a_cols, lda);
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_32F, b_rows, b_cols, ldb);
    }
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_32F, m, n, ldc);
    }
    if (status != CUBLAS_STATUS_SUCCESS) {
        cleanup();
        return status;
    }

    cublasLtMatmulAlgo_t algo{};
    status = cublasLtMatmulAlgoInit(lt_handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_32F, CUDA_R_32F,
                                    CUDA_R_32F, CUDA_R_32F, kAlgoId, &algo);
    if (status == CUBLAS_STATUS_SUCCESS) {
        int tile_id = kTileId;
        int split_k_num = kSplitKNum;
        int reduction_scheme = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
        int cta_swizzling = kCtaSwizzling;
        status = cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile_id, sizeof(tile_id));
        if (status == CUBLAS_STATUS_SUCCESS) {
            status = cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split_k_num,
                                                          sizeof(split_k_num));
        }
        if (status == CUBLAS_STATUS_SUCCESS) {
            status = cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                                                          &reduction_scheme, sizeof(reduction_scheme));
        }
        if (status == CUBLAS_STATUS_SUCCESS) {
            status = cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &cta_swizzling,
                                                          sizeof(cta_swizzling));
        }
    }
    cublasLtMatmulHeuristicResult_t heuristic_result{};
    if (status == CUBLAS_STATUS_SUCCESS) {
        status = cublasLtMatmulAlgoCheck(lt_handle, op_desc, a_desc, b_desc, c_desc, c_desc, &algo,
                                         &heuristic_result);
    }
    if (status != CUBLAS_STATUS_SUCCESS) {
        cleanup();
        return status;
    }

    const size_t workspace_size = heuristic_result.workspaceSize;
    if (workspace_size > 0) {
        if (cudaMalloc(&workspace, workspace_size) != cudaSuccess) {
            cleanup();
            return CUBLAS_STATUS_ALLOC_FAILED;
        }
    }
    status = cublasLtMatmul(lt_handle, op_desc, alpha, A, a_desc, B, b_desc, beta, C, c_desc, C, c_desc, &algo,
                            workspace, workspace_size, nullptr);
    cleanup();
    return status;
}

} // namespace

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
LinearBackward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight, bool transpose,
               int64_t out_features, const std::shared_ptr<Tensor> &grad_output, const bool bias) {
    const auto &input_dims = input->Dims();
    CHECK_GE(input_dims.size(), 2);
    const int64_t bs = std::accumulate(input_dims.rbegin() + 1, input_dims.rend(), 1, std::multiplies<int64_t>{});
    const int64_t in_features = *input_dims.rbegin();

    const auto &weight_dims = weight->Dims();
    CHECK_EQ(weight_dims.size(), 2);
    CHECK_EQ(in_features, weight_dims[transpose ? 1 : 0]);
    CHECK_EQ(out_features, weight_dims[transpose ? 0 : 1]);

    auto grad_input = std::make_shared<Tensor>(input_dims, DataType::kFLOAT32, grad_output->GetDevice());
    auto grad_weight = std::make_shared<Tensor>(weight_dims, DataType::kFLOAT32, grad_output->GetDevice());
    grad_input->Fill<float>(0.0f);
    grad_weight->Fill<float>(0.0f);
    std::shared_ptr<Tensor> grad_bias = nullptr;
    if (bias) {
        grad_bias = std::make_shared<Tensor>(std::vector<int64_t>{out_features}, DataType::kFLOAT32,
                                             grad_output->GetDevice());
        grad_bias->Fill<float>(0.0f);
    }

    float alpha = 1.0f;
    float beta = 0.0f;
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    if (transpose) {
        // weight is [out_features, in_features] here

        // d_input = d_output * weight --> d_input.T = weight.T * d_output.T
        // C = d_input.T[in_features, bs]
        // A = weight.T[in_features, out_features]
        // B = d_output.T[out_features, bs]
        bool used_lt = false;
        if (out_features >= 4096) {
            used_lt = GemmLargeKSplitK(CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(in_features),
                                       static_cast<int>(bs), static_cast<int>(out_features), &alpha,
                                       static_cast<const float *>(weight->DataPtr()), static_cast<int>(in_features),
                                       static_cast<const float *>(grad_output->DataPtr()),
                                       static_cast<int>(out_features), &beta,
                                       static_cast<float *>(grad_input->DataPtr()), static_cast<int>(in_features))
                      == CUBLAS_STATUS_SUCCESS;
        }
        if (!used_lt) {
            CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, in_features, bs, out_features, &alpha,
                                     static_cast<const float *>(weight->DataPtr()), in_features,
                                     static_cast<const float *>(grad_output->DataPtr()), out_features, &beta,
                                     static_cast<float *>(grad_input->DataPtr()), in_features));
        }

        // d_weight = d_output.T * input --> d_weight.T = input.T * d_output
        // C = d_weight.T[in_features, out_features]
        // A = input.T[in_features, bs]
        // B = d_output.T[out_features, bs]
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, in_features, out_features, bs, &alpha,
                                 static_cast<const float *>(input->DataPtr()), in_features,
                                 static_cast<const float *>(grad_output->DataPtr()), out_features, &beta,
                                 static_cast<float *>(grad_weight->DataPtr()), in_features));
    } else {
        // weight is [in_features, out_features] here

        // d_input = d_output * weight.T --> d_input.T = weight * d_output.T
        // C = d_input.T[in_features, bs]
        // A = weight.T[out_features, in_features]
        // B = d_output.T[out_features, bs]
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, in_features, bs, out_features, &alpha,
                                 static_cast<const float *>(weight->DataPtr()), out_features,
                                 static_cast<const float *>(grad_output->DataPtr()), out_features, &beta,
                                 static_cast<float *>(grad_input->DataPtr()), in_features));

        // d_weight = input.T * d_output --> d_weight.T = d_output.T * input
        // C = d_weight.T[out_features, in_features]
        // A = d_output.T[out_features, bs]
        // B = input.T[in_features, bs]
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, out_features, in_features, bs, &alpha,
                                 static_cast<const float *>(grad_output->DataPtr()), out_features,
                                 static_cast<const float *>(input->DataPtr()), in_features, &beta,
                                 static_cast<float *>(grad_weight->DataPtr()), out_features));
    }

    // d_bias = \sum_i(i=0, bs-1) d_output[i]
    if (bias) {
        constexpr int BLOCK_SIZE = 256;
        int threads_per_block = BLOCK_SIZE;
        int num_blocks = out_features;
        ReduceColumnsKernel<BLOCK_SIZE>
            <<<num_blocks, threads_per_block>>>(static_cast<const float *>(grad_output->DataPtr()),
                                                static_cast<float *>(grad_bias->DataPtr()), out_features, bs);
    }

    CUBLAS_CHECK(cublasDestroy(handle));

    return {grad_input, grad_weight, grad_bias};
}
} // namespace infini_train::kernels::cuda

#define REGISTER_CUDA_LINEAR_KERNEL(kernel_name)                                                                       \
    REGISTER_KERNEL(infini_train::DeviceType::kCUDA, kernel_name, infini_train::kernels::cuda::kernel_name)

REGISTER_CUDA_LINEAR_KERNEL(MatmulForward)
REGISTER_CUDA_LINEAR_KERNEL(MatmulBackward)
REGISTER_CUDA_LINEAR_KERNEL(LinearForward)
REGISTER_CUDA_LINEAR_KERNEL(LinearBackward)

#undef REGISTER_CUDA_LINEAR_KERNEL
