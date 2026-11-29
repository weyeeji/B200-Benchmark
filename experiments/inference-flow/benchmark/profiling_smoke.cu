#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <nvtx3/nvtx3.hpp>

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

void check(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "%s: %s\n", operation, cublasGetStatusString(status));
        std::exit(EXIT_FAILURE);
    }
}

#define CHECK(operation) check((operation), #operation)

struct Options {
    bool gemm = true;
    bool copy = true;
    bool capture = false;
    int matrix_size = 4096;
    int copy_mib = 256;
    int iterations = 20;
};

void usage(const char* name) {
    std::printf("Usage: %s [--workload both|gemm|copy] [--matrix-size N]\n"
                "       [--copy-mib N] [--iterations N] [--capture]\n"
                "Exactly one CUDA device must be visible. --capture gates profiler collection.\n",
                name);
}

int positive_int(const char* name, const char* value, int limit) {
    char* end = nullptr;
    const long number = std::strtol(value, &end, 10);
    if (value == end || *end != '\0' || number < 1 || number > limit) {
        std::fprintf(stderr, "%s requires an integer from 1 to %d\n", name, limit);
        std::exit(EXIT_FAILURE);
    }
    return static_cast<int>(number);
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        if (std::strcmp(arg, "--help") == 0) {
            usage(argv[0]);
            std::exit(EXIT_SUCCESS);
        }
        if (std::strcmp(arg, "--capture") == 0) {
            options.capture = true;
            continue;
        }
        if (i + 1 < argc) {
            const char* value = argv[++i];
            if (std::strcmp(arg, "--workload") == 0) {
                options.gemm = std::strcmp(value, "both") == 0 || std::strcmp(value, "gemm") == 0;
                options.copy = std::strcmp(value, "both") == 0 || std::strcmp(value, "copy") == 0;
                if (options.gemm || options.copy) continue;
            }
            if (std::strcmp(arg, "--matrix-size") == 0) {
                options.matrix_size = positive_int(arg, value, 16384);
                continue;
            }
            if (std::strcmp(arg, "--copy-mib") == 0) {
                options.copy_mib = positive_int(arg, value, 1024);
                continue;
            }
            if (std::strcmp(arg, "--iterations") == 0) {
                options.iterations = positive_int(arg, value, 200);
                continue;
            }
        }
        std::fprintf(stderr, "Invalid option or value for %s\n", arg);
        std::exit(EXIT_FAILURE);
    }
    return options;
}

__global__ void fill_bf16(__nv_bfloat16* result, size_t elements) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < elements;
         i += gridDim.x * blockDim.x) {
        result[i] = __float2bfloat16(1.0f);
    }
}

template <typename Launch>
double measure(const char* range, cudaStream_t stream, int iterations, Launch launch) {
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    {
        const nvtx3::scoped_range marker{range};
        CHECK(cudaEventRecord(start, stream));
        for (int i = 0; i < iterations; ++i) launch();
        CHECK(cudaEventRecord(stop, stream));
        CHECK(cudaEventSynchronize(stop));
    }
    float milliseconds = 0;
    CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return static_cast<double>(milliseconds) / iterations;
}

} // namespace

extern "C" __global__ void cq_copy_u128(uint4* destination, const uint4* source, size_t vectors) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < vectors;
         i += gridDim.x * blockDim.x) {
        destination[i] = source[i];
    }
}

int main(int argc, char** argv) {
    const Options options = parse_options(argc, argv);
    int devices = 0;
    CHECK(cudaGetDeviceCount(&devices));
    if (devices != 1) {
        std::fprintf(stderr, "Expected one visible CUDA device, found %d\n", devices);
        return EXIT_FAILURE;
    }
    CHECK(cudaSetDevice(0));
    cudaDeviceProp device;
    CHECK(cudaGetDeviceProperties(&device, 0));
    char pci_id[32];
    CHECK(cudaDeviceGetPCIBusId(pci_id, sizeof(pci_id), 0));
    std::printf("GPU %s, PCI %s, SM %d.%d, L2 %d B\n",
                device.name, pci_id, device.major, device.minor, device.l2CacheSize);

    const size_t elements = size_t(options.matrix_size) * options.matrix_size;
    const size_t bytes = size_t(options.copy_mib) * 1024 * 1024;
    const size_t vectors = bytes / sizeof(uint4);
    cudaStream_t stream;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    __nv_bfloat16 *a = nullptr, *b = nullptr;
    float* c = nullptr;
    uint4 *source = nullptr, *destination = nullptr;
    cublasHandle_t blas = nullptr;

    const auto gemm = [&] {
        const int n = options.matrix_size;
        const float alpha = 1, beta = 0;
        CHECK(cublasGemmEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha,
                           a, CUDA_R_16BF, n, b, CUDA_R_16BF, n, &beta,
                           c, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    };
    const auto copy = [&] {
        cq_copy_u128<<<4096, 256, 0, stream>>>(destination, source, vectors);
        CHECK(cudaPeekAtLastError());
    };

    // Initialization and library warm-up happen before the profiling range.
    if (options.gemm) {
        CHECK(cudaMalloc(&a, elements * sizeof(*a)));
        CHECK(cudaMalloc(&b, elements * sizeof(*b)));
        CHECK(cudaMalloc(&c, elements * sizeof(*c)));
        CHECK(cublasCreate(&blas));
        CHECK(cublasSetStream(blas, stream));
        fill_bf16<<<4096, 256, 0, stream>>>(a, elements);
        fill_bf16<<<4096, 256, 0, stream>>>(b, elements);
        CHECK(cudaPeekAtLastError());
        for (int i = 0; i < 3; ++i) gemm();
    }
    if (options.copy) {
        CHECK(cudaMalloc(&source, bytes));
        CHECK(cudaMalloc(&destination, bytes));
        CHECK(cudaMemsetAsync(source, 0xa5, bytes, stream));
        CHECK(cudaMemsetAsync(destination, 0, bytes, stream));
        for (int i = 0; i < 3; ++i) copy();
    }
    CHECK(cudaStreamSynchronize(stream));

    if (options.capture) CHECK(cudaProfilerStart());
    double gemm_ms = 0, copy_ms = 0;
    if (options.gemm) gemm_ms = measure("cq_bf16_gemm", stream, options.iterations, gemm);
    if (options.copy) copy_ms = measure("cq_streaming_copy", stream, options.iterations, copy);
    if (options.capture) CHECK(cudaProfilerStop());

    if (options.gemm) {
        float first, last;
        CHECK(cudaMemcpy(&first, c, sizeof(first), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(&last, c + elements - 1, sizeof(last), cudaMemcpyDeviceToHost));
        if (first != options.matrix_size || last != options.matrix_size) {
            std::fprintf(stderr, "GEMM validation failed: %f %f\n", first, last);
            return EXIT_FAILURE;
        }
        const double flops = 2.0 * elements * options.matrix_size;
        std::printf("{\"case\":\"bf16_gemm\",\"n\":%d,\"iterations\":%d,\"ms_per_iter\":%.6f,"
                    "\"effective_tflops\":%.3f}\n",
                    options.matrix_size, options.iterations, gemm_ms, flops / (gemm_ms * 1e9));
        CHECK(cublasDestroy(blas));
        CHECK(cudaFree(a));
        CHECK(cudaFree(b));
        CHECK(cudaFree(c));
    }
    if (options.copy) {
        uint4 first, last;
        CHECK(cudaMemcpy(&first, destination, sizeof(first), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(&last, destination + vectors - 1, sizeof(last), cudaMemcpyDeviceToHost));
        if (first.x != 0xa5a5a5a5U || last.w != 0xa5a5a5a5U) {
            std::fprintf(stderr, "Copy validation failed: %x %x\n", first.x, last.w);
            return EXIT_FAILURE;
        }
        std::printf("{\"case\":\"streaming_copy\",\"buffer_bytes\":%zu,\"iterations\":%d,"
                    "\"ms_per_iter\":%.6f,\"effective_tbps\":%.3f}\n",
                    bytes, options.iterations, copy_ms, 2.0 * bytes / (copy_ms * 1e9));
        CHECK(cudaFree(source));
        CHECK(cudaFree(destination));
    }
    CHECK(cudaStreamDestroy(stream));
    return EXIT_SUCCESS;
}
