// Decode's matrix × vector product, 8-bit weights, on an NVIDIA GPU.
//
// This is the CUDA version of the engine's fastest WebGPU kernel (matvecSG in
// web/engine/kernels.js), with a benchmark over Qwen3-0.6B's matrix shapes and a correctness check
// against a CPU reference. See README.md in this folder for how to build and run it.
//
// Weight format, the same as the engine's 8-bit export (tools/export_quant.py):
//   W: int8, row-major [N, K], one row per output.
//   S: one float16 scale per 32 consecutive weights of a row; weight = W × S.
//
// Kernels:
//   1. naive        one thread per row (the WebGPU ladder's first rung)
//   2. warp<ROWS>   one 32-lane warp owns ROWS whole rows, like the subgroup kernel: 16-byte loads,
//                   x in registers, one shuffle reduction per row, no shared memory, no barriers
//   3. dp4a<ROWS>   the same, but x is first rounded to 8 bits per group of 32 (as llama.cpp does),
//                   so each group is 8 __dp4a instructions on packed bytes. Changes the arithmetic:
//                   its error is reported, not held to the float32 bound.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(call)                                                                       \
  do {                                                                                    \
    cudaError_t err_ = (call);                                                            \
    if (err_ != cudaSuccess) {                                                            \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_));       \
      exit(1);                                                                            \
    }                                                                                     \
  } while (0)

constexpr int GROUP = 32;  // weights per scale

// Byte i of a packed word as a signed number (same trick as i8x4 in kernels.js).
__device__ __forceinline__ float sbyte(int w, int i) {
  return float(int(unsigned(w) << (24 - 8 * i)) >> 24);
}

__device__ __forceinline__ float dot4(int w, float4 x) {
  return sbyte(w, 0) * x.x + sbyte(w, 1) * x.y + sbyte(w, 2) * x.z + sbyte(w, 3) * x.w;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// ---------------------------------------------------------------------------------------------
// 1. One thread per row. Neighbouring threads read memory K bytes apart, so loads don't coalesce.

__global__ void matvec_naive(const int8_t* __restrict__ W, const __half* __restrict__ S,
                             const float* __restrict__ x, float* __restrict__ y, int N, int K) {
  const int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N) return;
  const int8_t* w = W + size_t(n) * K;
  const __half* s = S + size_t(n) * (K / GROUP);
  float acc = 0.f;
  for (int g = 0; g < K / GROUP; g++) {
    float part = 0.f;
    for (int i = 0; i < GROUP; i++) part += float(w[g * GROUP + i]) * x[g * GROUP + i];
    acc += part * __half2float(s[g]);
  }
  y[n] = acc;
}

// ---------------------------------------------------------------------------------------------
// 2. One warp per ROWS rows. Lane l takes 32-weight groups l, l+32, l+64, ... of every one of its
// rows: two 16-byte loads per group, so a warp reads 1 KB of contiguous weights per row per step.
// The 32 numbers of x a group needs are loaded once per group and reused for all ROWS rows.

template <int ROWS>
__global__ void matvec_warp(const int8_t* __restrict__ W, const __half* __restrict__ S,
                            const float* __restrict__ x, float* __restrict__ y, int N, int K) {
  const int lane = threadIdx.x & 31;
  const int n0 = ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * ROWS;
  if (n0 >= N) return;  // whole warps only: N % ROWS == 0 is checked on the host
  const int G = K / GROUP;
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; r++) acc[r] = 0.f;

  for (int g = lane; g < G; g += 32) {
    const float4* xp = reinterpret_cast<const float4*>(x + g * GROUP);
    float4 xs[8];
#pragma unroll
    for (int i = 0; i < 8; i++) xs[i] = __ldg(xp + i);
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
      const size_t row = size_t(n0 + r);
      const int4* wp = reinterpret_cast<const int4*>(W + row * K + size_t(g) * GROUP);
      const int4 a = __ldg(wp);
      const int4 b = __ldg(wp + 1);
      const float s = __half2float(S[row * G + g]);
      acc[r] += s * (dot4(a.x, xs[0]) + dot4(a.y, xs[1]) + dot4(a.z, xs[2]) + dot4(a.w, xs[3]) +
                     dot4(b.x, xs[4]) + dot4(b.y, xs[5]) + dot4(b.z, xs[6]) + dot4(b.w, xs[7]));
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; r++) {
    const float v = warp_sum(acc[r]);
    if (lane == 0) y[n0 + r] = v;
  }
}

// ---------------------------------------------------------------------------------------------
// 3. x rounded to int8 per group of 32 (scale = max |x| / 127), then integer dot products.

__global__ void quantize_x(const float* __restrict__ x, int8_t* __restrict__ xq,
                           float* __restrict__ xscale, int K) {
  const int lane = threadIdx.x & 31;
  const int g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (g >= K / GROUP) return;
  const float v = x[g * GROUP + lane];
  float m = fabsf(v);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  const float s = m / 127.f;
  xq[g * GROUP + lane] = int8_t(s > 0.f ? __float2int_rn(v / s) : 0);
  if (lane == 0) xscale[g] = s;
}

template <int ROWS>
__global__ void matvec_dp4a(const int8_t* __restrict__ W, const __half* __restrict__ S,
                            const int8_t* __restrict__ xq, const float* __restrict__ xscale,
                            float* __restrict__ y, int N, int K) {
  const int lane = threadIdx.x & 31;
  const int n0 = ((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * ROWS;
  if (n0 >= N) return;
  const int G = K / GROUP;
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; r++) acc[r] = 0.f;

  for (int g = lane; g < G; g += 32) {
    const int4* xp = reinterpret_cast<const int4*>(xq + g * GROUP);
    const int4 xa = __ldg(xp);
    const int4 xb = __ldg(xp + 1);
    const float sx = __ldg(xscale + g);
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
      const size_t row = size_t(n0 + r);
      const int4* wp = reinterpret_cast<const int4*>(W + row * K + size_t(g) * GROUP);
      const int4 a = __ldg(wp);
      const int4 b = __ldg(wp + 1);
      int d = 0;
      d = __dp4a(a.x, xa.x, d);
      d = __dp4a(a.y, xa.y, d);
      d = __dp4a(a.z, xa.z, d);
      d = __dp4a(a.w, xa.w, d);
      d = __dp4a(b.x, xb.x, d);
      d = __dp4a(b.y, xb.y, d);
      d = __dp4a(b.z, xb.z, d);
      d = __dp4a(b.w, xb.w, d);
      acc[r] += float(d) * __half2float(S[row * G + g]) * sx;
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; r++) {
    const float v = warp_sum(acc[r]);
    if (lane == 0) y[n0 + r] = v;
  }
}

// ---------------------------------------------------------------------------------------------
// Host side.

struct Shape {
  const char* name;
  int N, K;
  int copies;  // per-layer matrices get 28 copies, cycled through, so L2 can't hold them
};

// Qwen3-0.6B: 28 layers of these four, plus the 151,936-row output table once per token.
static const Shape SHAPES[] = {
    {"q, k, v      4096 x 1024", 4096, 1024, 28},
    {"output proj  1024 x 2048", 1024, 2048, 28},
    {"gate + up    6144 x 1024", 6144, 1024, 28},
    {"down         1024 x 3072", 1024, 3072, 28},
    {"scores     151936 x 1024", 151936, 1024, 1},
};

struct Matrix {
  int8_t* W;
  __half* S;
};

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static uint32_t rnd() {
  rng_state ^= rng_state << 13;
  rng_state ^= rng_state >> 7;
  rng_state ^= rng_state << 17;
  return uint32_t(rng_state >> 32);
}
static float rnd_unit() { return (rnd() >> 8) * (1.0f / 16777216.0f); }  // [0, 1)

// Relative error ||a - b|| / ||b||, the same measure as web/test.js.
static double rel_err(const std::vector<float>& a, const std::vector<double>& b) {
  double num = 0, den = 0;
  for (size_t i = 0; i < a.size(); i++) {
    num += (a[i] - b[i]) * (a[i] - b[i]);
    den += b[i] * b[i];
  }
  return std::sqrt(num / den);
}

enum Kind { NAIVE, WARP, DP4A };

struct Variant {
  Kind kind;
  int rows;     // rows per warp (WARP, DP4A)
  int threads;  // threads per block
};

static void launch(const Variant& v, const Matrix& m, const float* x, const int8_t* xq,
                   const float* xs, float* y, int N, int K) {
  if (v.kind == NAIVE) {
    matvec_naive<<<(N + v.threads - 1) / v.threads, v.threads>>>(m.W, m.S, x, y, N, K);
    return;
  }
  const int warps = N / v.rows;
  const int blocks = (warps * 32 + v.threads - 1) / v.threads;
#define CASE(R)                                                                          \
  case R:                                                                                \
    if (v.kind == WARP) matvec_warp<R><<<blocks, v.threads>>>(m.W, m.S, x, y, N, K);     \
    else matvec_dp4a<R><<<blocks, v.threads>>>(m.W, m.S, xq, xs, y, N, K);               \
    break;
  switch (v.rows) {
    CASE(1)
    CASE(2)
    CASE(4)
    CASE(8)
    default:
      fprintf(stderr, "unsupported rows per warp %d\n", v.rows);
      exit(1);
  }
#undef CASE
}

static const char* kind_name(Kind k) { return k == NAIVE ? "naive" : k == WARP ? "warp" : "dp4a"; }

int main(int argc, char** argv) {
  double peak = 0;  // GB/s; estimated from the memory clock and bus width unless given
  int reps = 20;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--peak") && i + 1 < argc) peak = atof(argv[++i]);
    else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
    else {
      fprintf(stderr, "usage: %s [--peak GB/s] [--reps n]\n", argv[0]);
      return 1;
    }
  }

  int dev = 0;
  CHECK(cudaSetDevice(dev));
  cudaDeviceProp prop;
  CHECK(cudaGetDeviceProperties(&prop, dev));
  if (peak <= 0) {
    int clock_khz = 0, bus_bits = 0;
    cudaDeviceGetAttribute(&clock_khz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev);
    peak = 2.0 * clock_khz * 1e3 * (bus_bits / 8.0) / 1e9;  // double data rate
  }
  printf("%s, sm_%d%d, %.0f GB/s peak memory bandwidth%s\n\n", prop.name, prop.major, prop.minor,
         peak, peak > 0 ? "" : " (unknown: pass --peak)");

  const int maxK = 3072;
  std::vector<float> hx(maxK);
  for (auto& v : hx) v = 2.f * rnd_unit() - 1.f;
  float *x, *y, *xs;
  int8_t* xq;
  CHECK(cudaMalloc(&x, maxK * sizeof(float)));
  CHECK(cudaMalloc(&xq, maxK));
  CHECK(cudaMalloc(&xs, maxK / GROUP * sizeof(float)));
  CHECK(cudaMalloc(&y, 151936 * sizeof(float)));
  CHECK(cudaMemcpy(x, hx.data(), maxK * sizeof(float), cudaMemcpyHostToDevice));

  std::vector<Variant> variants = {{NAIVE, 1, 64}};
  for (Kind k : {WARP, DP4A})
    for (int rows : {1, 2, 4, 8})
      for (int threads : {64, 128, 256}) variants.push_back({k, rows, threads});

  cudaEvent_t t0, t1;
  CHECK(cudaEventCreate(&t0));
  CHECK(cudaEventCreate(&t1));

  printf("%-26s %-6s %4s %7s %9s %8s %7s %10s\n", "matrix", "kernel", "rows", "threads", "us",
         "GB/s", "% peak", "rel. error");
  double token_us[3] = {0, 0, 0};  // per kernel kind: best time per token over all shapes
  for (const Shape& sh : SHAPES) {
    const int N = sh.N, K = sh.K, G = K / GROUP;
    // Random weights and scales, made once and copied to every slot.
    std::vector<int8_t> hW(size_t(N) * K);
    std::vector<__half> hS(size_t(N) * G);
    for (auto& w : hW) w = int8_t(int(rnd() % 255) - 127);
    for (auto& s : hS) s = __float2half(0.001f + 0.02f * rnd_unit());
    std::vector<Matrix> mats(sh.copies);
    for (auto& m : mats) {
      CHECK(cudaMalloc(&m.W, hW.size()));
      CHECK(cudaMalloc(&m.S, hS.size() * sizeof(__half)));
      CHECK(cudaMemcpy(m.W, hW.data(), hW.size(), cudaMemcpyHostToDevice));
      CHECK(cudaMemcpy(m.S, hS.data(), hS.size() * sizeof(__half), cudaMemcpyHostToDevice));
    }
    // The CPU answer, in double precision.
    std::vector<double> want(N);
    for (int n = 0; n < N; n++) {
      double acc = 0;
      for (int g = 0; g < G; g++) {
        double part = 0;
        for (int i = 0; i < GROUP; i++) part += double(hW[size_t(n) * K + g * GROUP + i]) * hx[g * GROUP + i];
        acc += part * double(__half2float(hS[size_t(n) * G + g]));
      }
      want[n] = acc;
    }

    const double bytes = double(N) * K + double(N) * G * 2 + K * 4.0 + N * 4.0;
    double best_us[3] = {1e30, 1e30, 1e30};
    Variant best_v[3];
    for (const Variant& v : variants) {
      if (N % v.rows) continue;
      auto run = [&](const Matrix& m) {
        if (v.kind == DP4A) quantize_x<<<(K / GROUP * 32 + 255) / 256, 256>>>(x, xq, xs, K);
        launch(v, m, x, xq, xs, y, N, K);
      };
      // Correctness on the first copy.
      run(mats[0]);
      CHECK(cudaGetLastError());
      CHECK(cudaDeviceSynchronize());
      std::vector<float> got(N);
      CHECK(cudaMemcpy(got.data(), y, N * sizeof(float), cudaMemcpyDeviceToHost));
      const double err = rel_err(got, want);
      const bool ok = v.kind == DP4A ? err < 2e-2 : err < 1e-5;
      // Timing: every copy once to warm up, then `reps` passes over all copies.
      for (const Matrix& m : mats) run(m);
      CHECK(cudaEventRecord(t0));
      for (int r = 0; r < reps; r++)
        for (const Matrix& m : mats) run(m);
      CHECK(cudaEventRecord(t1));
      CHECK(cudaEventSynchronize(t1));
      float ms = 0;
      CHECK(cudaEventElapsedTime(&ms, t0, t1));
      const double us = 1000.0 * ms / (reps * sh.copies);
      const double gbs = bytes / (us * 1e3);
      printf("%-26s %-6s %4d %7d %9.1f %8.0f %6.0f%% %10.1e%s\n", sh.name, kind_name(v.kind),
             v.rows, v.threads, us, gbs, peak > 0 ? 100 * gbs / peak : 0.0, err, ok ? "" : "  WRONG");
      if (ok && us < best_us[v.kind]) {
        best_us[v.kind] = us;
        best_v[v.kind] = v;
      }
    }
    for (int k = 0; k < 3; k++) {
      if (best_us[k] < 1e30) {
        printf("  best %-5s: %d rows/warp, %d threads, %.1f us, %.0f GB/s\n", kind_name(Kind(k)),
               best_v[k].rows, best_v[k].threads, best_us[k], bytes / (best_us[k] * 1e3));
        token_us[k] += best_us[k] * (sh.copies == 28 ? 28 : 1);
      }
    }
    printf("\n");
    for (auto& m : mats) {
      CHECK(cudaFree(m.W));
      CHECK(cudaFree(m.S));
    }
  }

  // One token's matrix work: 28 layers × the four layer matrices, plus the output table.
  double token_bytes = 0;
  for (const Shape& sh : SHAPES)
    token_bytes += (sh.copies == 28 ? 28.0 : 1.0) * (double(sh.N) * sh.K * (1 + 2.0 / GROUP));
  printf("one token's matrices: %.0f MB of weights and scales\n", token_bytes / 1e6);
  for (int k = 0; k < 3; k++)
    if (token_us[k] > 0)
      printf("  %-5s %7.3f ms  ->  %6.0f tokens/s if nothing else took time\n", kind_name(Kind(k)),
             token_us[k] / 1e3, 1e6 / token_us[k]);
  if (peak > 0) printf("  memory limit: %.0f tokens/s\n", peak * 1e9 / token_bytes);
  return 0;
}
