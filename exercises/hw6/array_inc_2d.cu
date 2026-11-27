#include <cstdio>
#include <cstdlib>
// error checking macro
#define cudaCheckErrors(msg)                             \
  do                                                     \
  {                                                      \
    cudaError_t __err = cudaGetLastError();              \
    if (__err != cudaSuccess)                            \
    {                                                    \
      fprintf(stderr, "Fatal error: %s (%s at %s:%d)\n", \
              msg, cudaGetErrorString(__err),            \
              __FILE__, __LINE__);                       \
      fprintf(stderr, "*** FAILED - ABORTING\n");        \
      exit(1);                                           \
    }                                                    \
  } while (0)

template <typename T>
void alloc_bytes(T &ptr, size_t num_bytes)
{
  cudaMallocManaged(&ptr, num_bytes);
  // ptr = (T)malloc(num_bytes);
}

__global__ void inc(int *array, size_t n)
{
  size_t idx = threadIdx.x + blockDim.x * blockIdx.x;
  while (idx < n)
  {
    array[idx]++;
    idx += blockDim.x * gridDim.x; // grid-stride loop
  }
}

const size_t ds = 32ULL * 1024ULL * 1024ULL;
const size_t numRuns = 10000;
int main()
{

  cudaMemLocation deviceLocation = {}, hostLocation = {};
  deviceLocation.id = 0;
  deviceLocation.type = cudaMemLocationTypeDevice;
  hostLocation.type = cudaMemLocationTypeHost;
  int *h_array; //, *d_array;
  size_t num_bytes = ds * sizeof(h_array[0]);
  alloc_bytes(h_array, num_bytes);
  // cudaMalloc(&d_array, ds * sizeof(d_array[0]));
  cudaCheckErrors("cudaMalloc Error");
  memset(h_array, 0, ds * sizeof(h_array[0]));
  // cudaMemcpy(d_array, h_array, ds * sizeof(h_array[0]), cudaMemcpyHostToDevice);
  // cudaCheckErrors("cudaMemcpy H->D Error");
  cudaMemPrefetchAsync(h_array, num_bytes, deviceLocation, 0);
  for (size_t i = 0; i < numRuns; ++i)
  {
    inc<<<256, 256>>>(h_array, ds);
  }

  cudaCheckErrors("kernel launch error");
  cudaMemPrefetchAsync(h_array, num_bytes, hostLocation, 0);
  cudaDeviceSynchronize();
  // inc<<<256, 256>>>(d_array, ds);
  cudaCheckErrors("kernel execution or cudaMemcpy D->H Error");
  // cudaMemcpy(h_array, d_array, ds * sizeof(h_array[0]), cudaMemcpyDeviceToHost);

  for (int i = 0; i < ds; i++)
    if (h_array[i] != numRuns)
    {
      printf("mismatch at %d, was: %d, expected: %d\n", i, h_array[i], 1);
      cudaFree(h_array);
      return -1;
    }
  printf("success!\n");
  cudaFree(h_array);
  return 0;
}
