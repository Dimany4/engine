// Standalone regression and CUDA graph timing. Build with nvcc -std=c++17 -O3 --fmad=false
// -arch=sm_121.
#include "../hanzo-quant/kernels/moe/route.cu"
#include "../hanzo-quant/kernels/moe/combine.cu"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#define CHECK(expr)                                                                                \
  do {                                                                                             \
    auto rc = (expr);                                                                              \
    if (rc) {                                                                                      \
      fprintf(stderr, "%s failed: %d\n", #expr, int(rc));                                          \
      exit(1);                                                                                     \
    }                                                                                              \
  } while (0)

template <class Launch> void measure(cudaStream_t stream, Launch launch) {
  if (std::getenv("HANZO_ROUTE_CHECK_ONLY"))
    return;
  auto time_us = [&](bool fast) {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cudaEvent_t start, end;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&end));
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int j = 0; j < 256; ++j)
      launch(fast);
    CHECK(cudaStreamEndCapture(stream, &graph));
    CHECK(cudaGraphInstantiate(&exec, graph, 0));
    CHECK(cudaGraphLaunch(exec, stream));
    CHECK(cudaEventRecord(start, stream));
    for (int j = 0; j < 16; ++j)
      CHECK(cudaGraphLaunch(exec, stream));
    CHECK(cudaEventRecord(end, stream));
    CHECK(cudaEventSynchronize(end));
    float ms;
    CHECK(cudaEventElapsedTime(&ms, start, end));
    CHECK(cudaGraphExecDestroy(exec));
    CHECK(cudaGraphDestroy(graph));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(end));
    return ms * 1000 / 4096;
  };
  std::vector<float> ref, opt;
  for (int j = 0; j < 7; ++j) {
    if (j % 2)
      opt.push_back(time_us(true));
    ref.push_back(time_us(false));
    if (!(j % 2))
      opt.push_back(time_us(true));
  }
  std::sort(ref.begin(), ref.end());
  std::sort(opt.begin(), opt.end());
  printf("old=%.3f us new=%.3f us ratio=%.2fx\n", ref[3], opt[3], ref[3] / opt[3]);
}

int main() {
  cudaStream_t stream;
  CHECK(cudaStreamCreate(&stream));
  CHECK(hanzo_moe_prepare(0));
  int *data;
  CHECK(cudaMalloc(&data, 8192 * sizeof(int)));
  std::mt19937 rng(121);
  int cases = 0;
  for (int e : {1, 7, 32, 127, 128, 255, 256, 257, 512}) {
    for (int r : {1, 7, 8, 16, 31, 32, 33, 63, 64, 65, 96, 127, 128, 129}) {
      const int g = std::min(r, e);
      auto *off = data + r, *src = off + e + 1, *dst = src + r;
      auto *group = dst + r, *active = group + e, *count = active + g;
      auto launch = [&](bool fast) {
        if (fast)
          CHECK(hanzo_moe_route(data, r, 1, e, off, src, dst, group, active, count, nullptr,
                                nullptr, stream));
        else
          route_one<<<1, THREADS, rank_smem(e), stream>>>(data, r, e, g, off, src, dst, group,
                                                          active, count);
      };
      for (int mode = 0; mode < 5; ++mode) {
        std::vector<int> ids(r);
        for (int i = 0; i < r; ++i)
          ids[i] = mode == 0 ? e - 1 : mode == 1 ? i % e : mode == 2 ? (e - 1 - i % e) : rng() % e;
        CHECK(cudaMemcpy(data, ids.data(), r * sizeof(int), cudaMemcpyHostToDevice));
        std::vector<int> expected;
        for (int x = 0; x < e; ++x)
          expected.push_back(std::count_if(ids.begin(), ids.end(), [=](int v) { return v < x; }));
        expected.push_back(r);
        std::vector<int> inv(r), experts;
        for (int x = 0; x < e; ++x) {
          if (expected[x] < expected[x + 1])
            experts.push_back(x);
          for (int i = 0; i < r; ++i)
            if (ids[i] == x) {
              inv[i] = expected.size() - e - 1;
              expected.push_back(i);
            }
        }
        expected.insert(expected.end(), inv.begin(), inv.end());
        for (int x = 0; x < e; ++x) {
          auto it = std::find(experts.begin(), experts.end(), x);
          expected.push_back(it == experts.end() ? -1 : int(it - experts.begin()));
        }
        expected.insert(expected.end(), experts.begin(), experts.end());
        expected.resize(expected.size() + g - experts.size(), -1);
        expected.push_back(experts.size());
        for (bool fast : {false, true}) {
          std::vector<int> got(expected.size());
          CHECK(cudaMemsetAsync(off, 0xcd, got.size() * sizeof(int), stream));
          launch(fast);
          CHECK(cudaStreamSynchronize(stream));
          CHECK(cudaMemcpy(got.data(), off, got.size() * sizeof(int), cudaMemcpyDeviceToHost));
          if (got != expected) {
            fprintf(stderr, "mismatch e=%d r=%d mode=%d fast=%d\n", e, r, mode, fast);
            return 2;
          }
        }
        ++cases;
      }
      if (e != 256 || (r != 8 && r != 32 && r != 64 && r != 128))
        continue;
      printf("route rows=%d ", r);
      measure(stream, launch);
    }
  }
  printf("%d cases matched CPU reference\n", cases);
  constexpr int size = 17 * 4096;
  __nv_bfloat16 *y, *out;
  float *weights;
  CHECK(cudaMalloc(&y, size * 9 * sizeof(*y)));
  CHECK(cudaMalloc(&out, size * sizeof(*out)));
  CHECK(cudaMalloc(&weights, 17 * 8 * sizeof(float)));
  std::vector<__nv_bfloat16> input(size * 9);
  for (auto &x : input)
    x = __float2bfloat16(float(int(rng() % 2001) - 1000) / 71);
  CHECK(cudaMemcpy(y, input.data(), input.size() * sizeof(*y), cudaMemcpyHostToDevice));
  std::vector<float> scales(17 * 8);
  for (auto &x : scales)
    x = (rng() % 1000) * 0.001f;
  CHECK(cudaMemcpy(weights, scales.data(), scales.size() * sizeof(float), cudaMemcpyHostToDevice));
  int checks = 0;
  for (int m : {1, 2, 8, 16, 17})
    for (int h : {504, 512, 520, 2048, 4096}) {
      std::vector<int> dst(m * 8);
      for (int j = 0; j < m * 8; ++j)
        dst[j] = m * 8 - 1 - j;
      CHECK(cudaMemcpy(data, dst.data(), dst.size() * sizeof(int), cudaMemcpyHostToDevice));
      for (int rule : {0, 1})
        for (bool add : {false, true}) {
          auto *bias = add ? y + size * 8 : nullptr;
          auto launch = [&](bool fast) {
            if (fast) {
              CHECK(hanzo_moe_combine(y, data, weights, bias, out, m, 8, h, rule, stream));
            } else {
              int threads = ((h / 8 + 31) / 32) * 32;
#define REF(A, B) combine_kernel<A, B><<<m, threads, 0, stream>>>(y, data, weights, bias, out, 8, h)
              if (rule == 0) {
                if (add)
                  REF(0, true);
                else
                  REF(0, false);
              } else {
                if (add)
                  REF(1, true);
                else
                  REF(1, false);
              }
#undef REF
            }
          };
          std::vector<unsigned short> expected(m * h), actual(m * h);
          for (bool fast : {false, true}) {
            CHECK(cudaMemsetAsync(out, fast ? 0xcd : 0xab, m * h * 2, stream));
            launch(fast);
            CHECK(cudaStreamSynchronize(stream));
            CHECK(cudaMemcpy((fast ? actual : expected).data(), out, m * h * 2,
                             cudaMemcpyDeviceToHost));
          }
          if (actual != expected) {
            fprintf(stderr, "combine mismatch m=%d h=%d\n", m, h);
            return 3;
          }
          ++checks;
          if (rule == 0 && h == 2048 && m <= 16 && add) {
            printf("combine batch=%d ", m);
            measure(stream, launch);
          }
        }
    }
  printf("%d combine cases matched bitwise\n", checks);
  CHECK(cudaFree(y));
  CHECK(cudaFree(out));
  CHECK(cudaFree(weights));
  CHECK(cudaFree(data));
  CHECK(cudaStreamDestroy(stream));
}
