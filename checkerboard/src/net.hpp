// PlazDraughts' network in plain C++, for the CheckerBoard engine: no LibTorch,
// no ONNX Runtime, nothing to install. The same network as model.py
// (PolicyValueNet: 6 residual blocks of 96 channels with squeeze-and-excitation,
// a policy head of 256 logits, a WDL value head), with every batch normalisation
// already folded into the convolution before it, as the ONNX export left it.
//
// Weights: the flat float32 file written by tools/export_weights.py, in the
// order read below. Activations are [channels][64], channel after channel.
//
// Speed: a 3x3 convolution is an im2col (864 x 64) followed by a product with
// the weights; the inner loop runs over the 64 squares and vectorises. The hot
// loop is compiled twice, for AVX2+FMA and for plain x86-64, and the right one
// is picked when the DLL loads, so the engine runs on any 64-bit PC.
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace plaz {

constexpr int C = 96, BLOCKS = 6, SE = 12, VC = 16, VH = 96, IN = 7, SLOTS = 8, POLICY = 256;

// out[o][p] = b[o] + sum_k w[o][k] * col[k][p]   (o < cout, k < K, p < 64)
__attribute__((always_inline)) inline void gemm_body(const float* w, const float* b, const float* col,
                                                     int cout, int K, float* out) {
    for (int o = 0; o < cout; o++) {
        float acc[64];
        for (int p = 0; p < 64; p++) acc[p] = b[o];
        const float* wo = w + (size_t)o * K;
        for (int k = 0; k < K; k++) {
            const float wk = wo[k];
            const float* ck = col + (size_t)k * 64;
            for (int p = 0; p < 64; p++) acc[p] += wk * ck[p];
        }
        std::memcpy(out + (size_t)o * 64, acc, sizeof acc);
    }
}
__attribute__((target("avx2,fma"))) inline void gemm_avx2(const float* w, const float* b, const float* col, int cout, int K, float* out) {
    gemm_body(w, b, col, cout, K, out);
}
inline void gemm_generic(const float* w, const float* b, const float* col, int cout, int K, float* out) {
    gemm_body(w, b, col, cout, K, out);
}
inline bool cpu_has_avx2() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}

// Scratch memory for one forward pass, allocated once per thread.
struct Scratch {
    std::vector<float> col, x, y, z;
    Scratch() : col((size_t)C * 9 * 64), x((size_t)C * 64), y((size_t)C * 64), z((size_t)C * 64) {}
};

// A fixed set of threads that take the positions of a batch one at a time, so
// faster cores take more of them. The caller works too: Pool(1) is the caller
// alone.
class Pool {
public:
    explicit Pool(int n) : scratch_(std::max(1, n)) {
        for (int w = 1; w < (int)scratch_.size(); w++) threads_.emplace_back([this, w] { loop(w); });
    }
    ~Pool() {
        { std::lock_guard<std::mutex> g(m_); stop_ = true; ++gen_; }
        cv_.notify_all();
        for (auto& t : threads_) t.join();
    }
    int size() const { return (int)scratch_.size(); }
    void run(int jobs, const std::function<void(int, Scratch&)>& fn) {
        if (threads_.empty()) { for (int j = 0; j < jobs; j++) fn(j, scratch_[0]); return; }
        {
            std::lock_guard<std::mutex> g(m_);
            fn_ = &fn; jobs_ = jobs; next_ = 0; pending_ = (int)threads_.size(); ++gen_;
        }
        cv_.notify_all();
        work(0);
        std::unique_lock<std::mutex> l(m_);
        done_.wait(l, [&] { return pending_ == 0; });
    }

private:
    std::vector<Scratch> scratch_;
    std::vector<std::thread> threads_;
    std::mutex m_;
    std::condition_variable cv_, done_;
    const std::function<void(int, Scratch&)>* fn_ = nullptr;
    int jobs_ = 0, pending_ = 0;
    std::atomic<int> next_{0};
    long long gen_ = 0;
    bool stop_ = false;

    void work(int w) {
        for (;;) {
            int j = next_.fetch_add(1);
            if (j >= jobs_) return;
            (*fn_)(j, scratch_[w]);
        }
    }
    void loop(int w) {
        long long seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> l(m_);
                cv_.wait(l, [&] { return gen_ != seen; });
                seen = gen_;
                if (stop_) return;
            }
            work(w);
            std::lock_guard<std::mutex> g(m_);
            if (--pending_ == 0) done_.notify_one();
        }
    }
};

class Network {
public:
    // `data` points at the float32 weights (after the 8-byte header), `count` floats
    Network(const float* data, size_t count, float contempt) : contempt_(contempt) {
        const float* p = data;
        auto take = [&](size_t n) { const float* q = p; p += n; return q; };
        stem_w = take((size_t)C * IN * 9); stem_b = take(C);
        for (int k = 0; k < BLOCKS; k++) {
            Block& bl = blocks[k];
            bl.c1w = take((size_t)C * C * 9); bl.c1b = take(C);
            bl.c2w = take((size_t)C * C * 9); bl.c2b = take(C);
            bl.f1w = take((size_t)SE * C); bl.f1b = take(SE);
            bl.f2w = take((size_t)C * SE); bl.f2b = take(C);
        }
        p0w = take((size_t)C * C); p0b = take(C);
        p3w = take((size_t)SLOTS * C); p3b = take(SLOTS);
        v0w = take((size_t)VC * C); v0b = take(VC);
        fc1w = take((size_t)VH * VC * 64); fc1b = take(VH);
        wdlw = take((size_t)3 * VH); wdlb = take(3);
        if ((size_t)(p - data) != count)
            throw std::runtime_error("weights: expected " + std::to_string(p - data) + " floats, found " + std::to_string(count));
        gemm_ = cpu_has_avx2() ? gemm_avx2 : gemm_generic;
        avx2_ = cpu_has_avx2();
        // the dark squares, in index order: the policy logit of slot s on dark
        // square d is index 8*d + s, as in model.py
        int n = 0;
        for (int s = 0; s < 64; s++) if (((s / 8 + s % 8) & 1) == 1) dark_[n++] = s;
    }

    bool avx2() const { return avx2_; }
    // tests: run the plain x86-64 path even on an AVX2 machine
    void use_generic() { gemm_ = gemm_generic; avx2_ = false; }

    // planes [n][7][64] -> logits [n][256], values [n] in [-1, 1], wdl [n][3]
    // (probabilities, optional). The positions are shared among the pool's threads.
    void forward(const float* planes, int n, float* logits, float* values, float* wdl, Pool& pool) const {
        pool.run(n, [&](int i, Scratch& s) {
            one(planes + (size_t)i * IN * 64, logits + (size_t)i * POLICY, values[i], wdl ? wdl + 3 * i : nullptr, s);
        });
    }

private:
    struct Block { const float *c1w, *c1b, *c2w, *c2b, *f1w, *f1b, *f2w, *f2b; };
    const float *stem_w, *stem_b;
    Block blocks[BLOCKS];
    const float *p0w, *p0b, *p3w, *p3b, *v0w, *v0b, *fc1w, *fc1b, *wdlw, *wdlb;
    float contempt_;
    bool avx2_ = false;
    void (*gemm_)(const float*, const float*, const float*, int, int, float*) = gemm_generic;
    int dark_[32];

    // 3x3 neighbourhoods, zero outside the board: col[(ci*9 + tap)][p]
    static void im2col3(const float* in, int cin, float* col) {
        for (int ci = 0; ci < cin; ci++)
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++) {
                    float* dst = col + ((size_t)ci * 9 + (dy + 1) * 3 + (dx + 1)) * 64;
                    const float* src = in + (size_t)ci * 64;
                    for (int r = 0; r < 8; r++)
                        for (int c = 0; c < 8; c++) {
                            int rr = r + dy, cc = c + dx;
                            dst[r * 8 + c] = (rr >= 0 && rr < 8 && cc >= 0 && cc < 8) ? src[rr * 8 + cc] : 0.0f;
                        }
                }
    }
    static void relu(float* x, size_t n) { for (size_t i = 0; i < n; i++) x[i] = x[i] > 0.0f ? x[i] : 0.0f; }

    void one(const float* in, float* logits, float& value, float* wdl_out, Scratch& sc) const {
        auto& col = sc.col; auto& x = sc.x; auto& y = sc.y; auto& z = sc.z;
        im2col3(in, IN, col.data());
        gemm_(stem_w, stem_b, col.data(), C, IN * 9, x.data());
        relu(x.data(), x.size());
        for (const Block& bl : blocks) {
            im2col3(x.data(), C, col.data());
            gemm_(bl.c1w, bl.c1b, col.data(), C, C * 9, y.data());
            relu(y.data(), y.size());
            im2col3(y.data(), C, col.data());
            gemm_(bl.c2w, bl.c2b, col.data(), C, C * 9, z.data());
            // squeeze and excitation: mean of each channel -> fc 96->12, ReLU -> fc 12->96, sigmoid
            float s[C], h[SE];
            for (int c = 0; c < C; c++) { float a = 0; for (int p = 0; p < 64; p++) a += z[c * 64 + p]; s[c] = a / 64.0f; }
            for (int j = 0; j < SE; j++) { float a = bl.f1b[j]; for (int c = 0; c < C; c++) a += bl.f1w[j * C + c] * s[c]; h[j] = a > 0 ? a : 0; }
            for (int c = 0; c < C; c++) {
                float a = bl.f2b[c];
                for (int j = 0; j < SE; j++) a += bl.f2w[c * SE + j] * h[j];
                float g = 1.0f / (1.0f + std::exp(-a));
                for (int p = 0; p < 64; p++) { float v = x[c * 64 + p] + z[c * 64 + p] * g; x[c * 64 + p] = v > 0 ? v : 0; }
            }
        }
        // policy head: 1x1 96->96, ReLU, 1x1 96->8, read on the dark squares
        gemm_(p0w, p0b, x.data(), C, C, y.data());
        relu(y.data(), y.size());
        float pol[SLOTS * 64];
        gemm_(p3w, p3b, y.data(), SLOTS, C, pol);
        for (int d = 0; d < 32; d++)
            for (int s = 0; s < SLOTS; s++) logits[d * SLOTS + s] = pol[s * 64 + dark_[d]];
        // value head: 1x1 96->16, ReLU, flatten (channel, square), fc 1024->96, ReLU, fc 96->3
        float v[VC * 64];
        gemm_(v0w, v0b, x.data(), VC, C, v);
        relu(v, VC * 64);
        float hid[VH];
        for (int j = 0; j < VH; j++) {
            float a = fc1b[j];
            const float* w = fc1w + (size_t)j * VC * 64;
            for (int k = 0; k < VC * 64; k++) a += w[k] * v[k];
            hid[j] = a > 0 ? a : 0;
        }
        float l[3];
        for (int j = 0; j < 3; j++) { float a = wdlb[j]; for (int k = 0; k < VH; k++) a += wdlw[j * VH + k] * hid[k]; l[j] = a; }
        float m = std::max(l[0], std::max(l[1], l[2]));
        float e0 = std::exp(l[0] - m), e1 = std::exp(l[1] - m), e2 = std::exp(l[2] - m), sum = e0 + e1 + e2;
        float pw = e0 / sum, pd = e1 / sum, pl = e2 / sum;
        value = std::clamp(pw - pl - contempt_ * pd, -1.0f, 1.0f);
        if (wdl_out) { wdl_out[0] = pw; wdl_out[1] = pd; wdl_out[2] = pl; }
    }
};

}  // namespace plaz
