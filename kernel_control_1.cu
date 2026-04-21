#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>

#define HIST_SIZE 256

cudaError_t histogramWithCuda(unsigned int *hist, const unsigned char *text, size_t n);

__global__ void histogramKernel(const unsigned char *data, unsigned int *hist, size_t n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    for (size_t i = idx; i < n; i += stride) {
        atomicAdd(&hist[data[i]], 1U);
    }
}

int main()
{
    const char *filename = "/content/drive/MyDrive/CUDA/Makiavelli__Gosudar.pdf";

    FILE *f = fopen(filename, "rb");
    if (!f) {
        printf("Не удалось открыть файл %s\n", filename);
        return 1;
    }

    fseek(f, 0, SEEK_END);
    size_t n = ftell(f);
    fseek(f, 0, SEEK_SET);

    unsigned char *text = (unsigned char*)malloc(n);
    if (!text) {
        fclose(f);
        return 1;
    }

    fread(text, 1, n, f);
    fclose(f);

    printf("Размер файла: %zu байт (%.1f МБ)\n", n, n / 1048576.0);

    // CPU
    unsigned int hist_cpu[HIST_SIZE] = {0};
    struct timeval tv1, tv2;
    gettimeofday(&tv1, NULL);
    for (size_t i = 0; i < n; i++) hist_cpu[text[i]]++;
    gettimeofday(&tv2, NULL);
    double cpu_ms = (tv2.tv_sec - tv1.tv_sec) * 1000.0 + (tv2.tv_usec - tv1.tv_usec) / 1000.0;
    printf("CPU: %.2f мс\n", cpu_ms);

    // GPU
    unsigned int hist_gpu[HIST_SIZE] = {0};
    cudaError_t status = histogramWithCuda(hist_gpu, text, n);

    if (status == cudaSuccess) {
        printf("\nСимвол  dec  hex    кол-во\n");
        for (int i = 0; i < HIST_SIZE; i++) {
            if (hist_gpu[i] > 0) {
                printf("%4d   0x%02x   %u\n", i, i, hist_gpu[i]);
            }
        }
    }

    free(text);
    cudaDeviceReset();
    return (status != cudaSuccess) ? 1 : 0;
}

cudaError_t histogramWithCuda(unsigned int *hist, const unsigned char *text, size_t n)
{
    unsigned char *dev_text = NULL;
    unsigned int *dev_hist = NULL;
    cudaError_t status = cudaSuccess;

    struct timeval tv_start, tv_end;
    double elapsed_ms = 0.0;

    status = cudaSetDevice(0);
    if (status != cudaSuccess) return status;

    status = cudaMalloc(&dev_text, n);
    if (status != cudaSuccess) return status;

    status = cudaMalloc(&dev_hist, HIST_SIZE * sizeof(unsigned int));
    if (status != cudaSuccess) {
        cudaFree(dev_text);
        return status;
    }

    cudaMemset(dev_hist, 0, HIST_SIZE * sizeof(unsigned int));

    gettimeofday(&tv_start, NULL);

    cudaMemcpy(dev_text, text, n, cudaMemcpyHostToDevice);

    int bs = 256;
    int gs = (int)((n + (size_t)bs * 4 - 1) / ((size_t)bs * 4));
    histogramKernel<<<gs, bs>>>(dev_text, dev_hist, n);

    status = cudaGetLastError();
    if (status != cudaSuccess) goto cleanup;

    status = cudaDeviceSynchronize();
    if (status != cudaSuccess) goto cleanup;

    cudaMemcpy(hist, dev_hist, HIST_SIZE * sizeof(unsigned int), cudaMemcpyDeviceToHost);

    gettimeofday(&tv_end, NULL);
    elapsed_ms = (tv_end.tv_sec - tv_start.tv_sec) * 1000.0 + (tv_end.tv_usec - tv_start.tv_usec) / 1000.0;
    printf("GPU: %.2f мс\n", elapsed_ms);

cleanup:
    cudaFree(dev_text);
    cudaFree(dev_hist);
    return status;
}