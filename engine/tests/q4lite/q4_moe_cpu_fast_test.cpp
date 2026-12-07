// tests/q4lite/q4_moe_cpu_fast_test.cpp - cpu::dot_rows_fast (the CPU expert helper's row dots) against cpu::dot_row, bit for bit, for every superblock code,
// 1 .. 17 tokens, both expert widths; then the speed of one expert's gate/up and down on one thread.  No GPU, no model.  `--bench` prints the speed only.
#include "q4_moe_cpu.hpp"
#include "q4_moe_cpu_fast.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::q4lite;

namespace {

std::vector<uint8_t> random_rows(int code, int rows, int K, std::mt19937& rng) {
    const int sbb = sb_bytes(code);
    std::vector<uint8_t> w(static_cast<size_t>(rows) * (K / 256) * sbb);
    for (auto& b : w) b = static_cast<uint8_t>(rng());
    std::uniform_int_distribution<int> ex(0x2C00, 0x3BFF);   // fp16 D between ~2^-4 and ~1: finite, normal
    for (size_t o = 0; o < w.size(); o += sbb) {
        const uint16_t h = static_cast<uint16_t>(ex(rng));
        w[o] = static_cast<uint8_t>(h & 0xFF);
        w[o + 1] = static_cast<uint8_t>(h >> 8);
        if (code == 1)
            for (int i = 0; i < 52; ++i) w[o + 6 + i] = static_cast<uint8_t>(w[o + 6 + i] % 243);   // valid base-3 bytes (5 trits)
    }
    return w;
}

uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

}  // namespace

int main(int argc, char** argv) {
    const bool bench_only = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    std::printf("fast path: %s\n", cpu::fast_available() ? "AVX2 + FMA" : "portable (dot_row)");
    std::mt19937 rng(7);
    int fails = 0;
    if (!bench_only) {
        for (int code = 1; code <= 8; ++code)
            for (int K : {512, 2048}) {
                const int rows = 37;
                const auto W = random_rows(code, rows, K, rng);
                for (int ntok : {1, 3, 16, 17}) {
                    std::normal_distribution<float> nd(0.0f, 1.0f);
                    std::vector<std::vector<float>> x(ntok, std::vector<float>(K)), xt(ntok, std::vector<float>(K));
                    std::vector<const float*> xp(ntok), xtp(ntok);
                    for (int t = 0; t < ntok; ++t) {
                        for (int i = 0; i < K; ++i) x[t][i] = (i % 97 == 0) ? 0.0f : nd(rng);
                        cpu::lane_order(x[t].data(), K, xt[t].data());
                        xp[t] = x[t].data();
                        xtp[t] = xt[t].data();
                    }
                    const int row0 = 5, nr = rows - 5;
                    std::vector<float> out(static_cast<size_t>(ntok) * nr, -1.0f);
                    cpu::dot_rows_fast(code, W.data(), row0, nr, K, xp.data(), xtp.data(), ntok, out.data(), nr);
                    int bad = 0;
                    for (int t = 0; t < ntok; ++t)
                        for (int r = 0; r < nr; ++r) {
                            const float want = cpu::dot_row(code, W.data() + static_cast<size_t>(row0 + r) * (K / 256) * sb_bytes(code), K, x[t].data());
                            const float got = out[static_cast<size_t>(t) * nr + r];
                            if (bits(want) != bits(got)) {
                                if (bad < 3) std::printf("  code %d K %d ntok %d row %d tok %d: %.9g != %.9g\n", code, K, ntok, r, t, got, want);
                                ++bad;
                            }
                        }
                    if (bad) { std::printf("FAIL code %d K %d ntok %d: %d of %d differ\n", code, K, ntok, bad, ntok * nr); ++fails; }
                }
            }
        std::printf("%s: dot_rows_fast against dot_row, codes 1..8, K 512 / 2048, 1 / 3 / 16 / 17 tokens\n", fails ? "FAIL" : "PASS");
    }
    // one expert of Qwen4-35B-A3B (D 2048, I 512): gate/up 1024 rows x 2048, down 2048 rows x 512, one token, one thread
    for (int code : {1, 2, 3, 4, 5, 6, 7, 8}) {
        const auto gu = random_rows(code, 1024, 2048, rng), dn = random_rows(code, 2048, 512, rng);
        std::vector<float> x(2048, 0.5f), xt(2048), a(512, 0.25f), at(512), o1(1024), o2(2048);
        cpu::lane_order(x.data(), 2048, xt.data());
        cpu::lane_order(a.data(), 512, at.data());
        const float *xp = x.data(), *xtp = xt.data(), *ap = a.data(), *atp = at.data();
        double best = 1e9;
        for (int it = 0; it < 7; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            cpu::dot_rows_fast(code, gu.data(), 0, 1024, 2048, &xp, &xtp, 1, o1.data(), 1024);
            cpu::dot_rows_fast(code, dn.data(), 0, 2048, 512, &ap, &atp, 1, o2.data(), 2048);
            best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        const double mb = (gu.size() + dn.size()) / 1e6;
        std::printf("code %d: one expert (%.2f MB) %.0f us on one thread = %.2f GB/s\n", code, mb, best * 1e6, mb / 1e3 / best);
    }
    return fails ? 1 : 0;
}
