#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>
#include <math.h>

cudaError_t subtractWithCuda(float *c_gpu, const float *a, const float *b, int n);

__global__ void subtractKernel(float *c, const float *a, const float *b, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
    {
        c[idx] = a[idx] - b[idx];
    }
}

int main()
{
    const int n = 100000000;

    printf("Тестируемый размер векторов: %d элементов", n);

    float *a = (float*)malloc(n * sizeof(float));
    float *b = (float*)malloc(n * sizeof(float));
    float *c_cpu = (float*)malloc(n * sizeof(float));
    float *c_gpu = (float*)malloc(n * sizeof(float));

    if (!a || !b || !c_cpu || !c_gpu)
    {
        printf("Ошибка выделения памяти на хосте\n");
        free(a); free(b); free(c_cpu); free(c_gpu);
        return 1;
    }

    srand(12345);
    for (int i = 0; i < n; i++)
    {
        a[i] = (rand() % 2000 - 1000) * 0.1f;
        b[i] = (rand() % 2000 - 1000) * 0.1f;
    }

    // CPU
    struct timeval tv1, tv2;
    gettimeofday(&tv1, NULL);

    for (int i = 0; i < n; i++)
    {
        c_cpu[i] = a[i] - b[i];
    }

    gettimeofday(&tv2, NULL);
    double cpu_ms = (tv2.tv_sec - tv1.tv_sec) * 1000.0 +
                    (tv2.tv_usec - tv1.tv_usec) / 1000.0;

    printf("CPU время: %.2f мс\n", cpu_ms);

    //GPU
    cudaError_t status = subtractWithCuda(c_gpu, a, b, n);

    if (status != cudaSuccess)
    {
        fprintf(stderr, "subtractWithCuda failed!\n");
    }
    else
    {
        // проверка корректности
        int errors = 0;
        for (int i = 0; i < n && errors < 5; i += (n / 20 + 1))
        {
            if (fabs(c_cpu[i] - c_gpu[i]) > 1e-4f)
            {
                printf("Ошибка на индексе %d:  %.6f  vs  %.6f\n", i, c_cpu[i], c_gpu[i]);
                errors++;
            }
        }
        printf("Результаты векторов совпадают: %s", (errors == 0) ? "ДА" : "НЕТ (есть ошибки)");
    }

    free(a);
    free(b);
    free(c_cpu);
    free(c_gpu);
    cudaDeviceReset();

    return (status != cudaSuccess) ? 1 : 0;
}

cudaError_t subtractWithCuda(float *c_gpu, const float *a, const float *b, int n)
{
    float *dev_a = NULL;
    float *dev_b = NULL;
    float *dev_c = NULL;
    cudaError_t status = cudaSuccess;

    status = cudaSetDevice(0);
    if (status != cudaSuccess)
    {
        fprintf(stderr, "cudaSetDevice failed: %s\n", cudaGetErrorString(status));
        return status;
    }

    status = cudaMalloc((void**)&dev_a, n * sizeof(float));
    if (status != cudaSuccess)
    {
        fprintf(stderr, "cudaMalloc dev_a failed\n");
        return status;
    }

    status = cudaMalloc((void**)&dev_b, n * sizeof(float));
    if (status != cudaSuccess)
    {
        fprintf(stderr, "cudaMalloc dev_b failed\n");
        cudaFree(dev_a);
        return status;
    }

    status = cudaMalloc((void**)&dev_c, n * sizeof(float));
    if (status != cudaSuccess)
    {
        fprintf(stderr, "cudaMalloc dev_c failed\n");
        cudaFree(dev_a);
        cudaFree(dev_b);
        return status;
    }

    struct timeval tv_start, tv_end;
    gettimeofday(&tv_start, NULL);

    cudaMemcpy(dev_a, a, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dev_b, b, n * sizeof(float), cudaMemcpyHostToDevice);

    int blockSize = 256;
    int gridSize  = (n + blockSize - 1) / blockSize;

    subtractKernel<<<gridSize, blockSize>>>(dev_c, dev_a, dev_b, n);

    status = cudaGetLastError();
    if (status != cudaSuccess)
    {
        fprintf(stderr, "Kernel launch failed: %s\n", cudaGetErrorString(status));
        cudaFree(dev_c); cudaFree(dev_b); cudaFree(dev_a);
        return status;
    }

    status = cudaDeviceSynchronize();
    if (status != cudaSuccess)
    {
        fprintf(stderr, "cudaDeviceSynchronize failed: %d\n", status);
        cudaFree(dev_c); cudaFree(dev_b); cudaFree(dev_a);
        return status;
    }


    gettimeofday(&tv_end, NULL);
    double elapsed_ms = (tv_end.tv_sec - tv_start.tv_sec) * 1000.0 +
                        (tv_end.tv_usec - tv_start.tv_usec) / 1000.0;

    printf("GPU время: %.2f мс\n", elapsed_ms);

    cudaFree(dev_c);
    cudaFree(dev_b);
    cudaFree(dev_a);

    return cudaSuccess;
}