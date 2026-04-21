#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>
#include <math.h>

cudaError_t matmulWithCuda(float *C, const float *A, const float *B, int n, int m, int p);

__global__ void matmulKernel(const float *A, const float *B, float *C, int n, int m, int p)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= n || col >= p) return;

    float sum = 0.0f;
    for (int k = 0; k < m; k++) {
        sum += A[row * m + k] * B[k * p + col];
    }
    C[row * p + col] = sum;
}

int main()
{
    int n, m, p;
    printf("n m p (пример 512 512 512): ");
    if (scanf("%d %d %d", &n, &m, &p) != 3 || n<1 || m<1 || p<1) {
        printf("Некорректные размеры\n");
        return 1;
    }

    size_t sizeA = (size_t)n * m * sizeof(float);
    size_t sizeB = (size_t)m * p * sizeof(float);
    size_t sizeC = (size_t)n * p * sizeof(float);

    float *A = (float*)malloc(sizeA);
    float *B = (float*)malloc(sizeB);
    float *C_cpu = (float*)malloc(sizeC);
    float *C_gpu = (float*)malloc(sizeC);

    if (!A || !B || !C_cpu || !C_gpu) {
        free(A); free(B); free(C_cpu); free(C_gpu);
        return 1;
    }

    srand(42);
    for (size_t i = 0; i < n*m; i++) A[i] = (rand() % 2001 - 1000) * 0.001f;
    for (size_t i = 0; i < m*p; i++) B[i] = (rand() % 2001 - 1000) * 0.001f;

    // CPU
    struct timeval tv1, tv2;
    gettimeofday(&tv1, NULL);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < p; j++) {
            float s = 0;
            for (int k = 0; k < m; k++)
                s += A[i*m + k] * B[k*p + j];
            C_cpu[i*p + j] = s;
        }
    gettimeofday(&tv2, NULL);
    double cpu_ms = (tv2.tv_sec - tv1.tv_sec) * 1000.0 + (tv2.tv_usec - tv1.tv_usec) / 1000.0;
    printf("CPU: %.2f мс\n", cpu_ms);

    // GPU
    cudaError_t status = matmulWithCuda(C_gpu, A, B, n, m, p);

    if (status == cudaSuccess) {
        int errors = 0;
        float max_diff = 0;
        for (size_t i = 0; i < (size_t)n * p && errors < 5; i++) {
            float d = fabs(C_cpu[i] - C_gpu[i]);
            if (d > max_diff) max_diff = d;
            if (d > 5e-3f) errors++;
        }
        printf("Макс. разница: %.6f   ошибок: %d\n", max_diff, errors);
    }

    free(A); free(B); free(C_cpu); free(C_gpu);
    cudaDeviceReset();
    return (status != cudaSuccess) ? 1 : 0;
}

cudaError_t matmulWithCuda(float *C, const float *A, const float *B, int n, int m, int p)
{
    float *dA = NULL, *dB = NULL, *dC = NULL;
    cudaError_t status = cudaSuccess;

    struct timeval tv_start, tv_end;
    double elapsed_ms = 0.0;

    status = cudaSetDevice(0);
    if (status != cudaSuccess) return status;

    status = cudaMalloc(&dA, n * m * sizeof(float));
    if (status != cudaSuccess) return status;

    status = cudaMalloc(&dB, m * p * sizeof(float));
    if (status != cudaSuccess) { cudaFree(dA); return status; }

    status = cudaMalloc(&dC, n * p * sizeof(float));
    if (status != cudaSuccess) { cudaFree(dA); cudaFree(dB); return status; }

    gettimeofday(&tv_start, NULL);

    cudaMemcpy(dA, A, n * m * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B, m * p * sizeof(float), cudaMemcpyHostToDevice);

    dim3 block(16, 16);
    dim3 grid((p + block.x - 1) / block.x, (n + block.y - 1) / block.y);

    matmulKernel<<<grid, block>>>(dA, dB, dC, n, m, p);

    status = cudaGetLastError();
    if (status != cudaSuccess) goto cleanup;

    status = cudaDeviceSynchronize();
    if (status != cudaSuccess) goto cleanup;

    cudaMemcpy(C, dC, n * p * sizeof(float), cudaMemcpyDeviceToHost);

    gettimeofday(&tv_end, NULL);
    elapsed_ms = (tv_end.tv_sec - tv_start.tv_sec) * 1000.0 + (tv_end.tv_usec - tv_start.tv_usec) / 1000.0;
    printf("GPU: %.2f мс\n", elapsed_ms);

cleanup:
    cudaFree(dC);
    cudaFree(dB);
    cudaFree(dA);
    return status;
}