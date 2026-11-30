// The C++ network against the browser engine (web/, ONNX Runtime Web), on the
// 300 positions of
// tests/data/reference.txt (tests/reference.mjs): same encoder input, same
// logits and value within float rounding. Both code paths (AVX2 and plain
// x86-64) are checked, and timed.
//   build/parity.exe tests/data/reference.txt
#include "../src/net.hpp"
#include "../../engine_c/encoder.hpp"
#include "../../engine_c/position.hpp"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>

extern "C" const unsigned char plaz_weights_start[];

struct Ref { dama::Position pos; float value; std::vector<float> logits; };

int main(int argc, char** argv) {
    std::ifstream in(argc > 1 ? argv[1] : "tests/data/reference.txt");
    std::vector<Ref> refs;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        int turn, np; ss >> turn >> np;
        dama::Board b{};
        for (int i = 0; i < 64; i++) { int v; ss >> v; b[i] = (int8_t)v; }
        Ref r{dama::Position(b, turn, np), 0.0f, std::vector<float>(256)};
        ss >> r.value;
        for (float& x : r.logits) ss >> x;
        refs.push_back(std::move(r));
    }
    uint32_t count; std::memcpy(&count, plaz_weights_start + 4, 4);
    float contempt; std::memcpy(&contempt, plaz_weights_start + 8 + (size_t)count * 4, 4);
    int failures = 0;
    plaz::Pool pool(1);
    for (int path = 0; path < 2; path++) {
        plaz::Network net(reinterpret_cast<const float*>(plaz_weights_start + 8), count, contempt);
        if (path == 1) net.use_generic();
        double max_logit = 0, max_value = 0;
        auto t0 = std::chrono::steady_clock::now();
        for (const Ref& r : refs) {
            auto planes = dama::encode(r.pos.board, r.pos.turn, r.pos.no_progress, dama::NO_PROGRESS_DRAW);
            float logits[256], value;
            net.forward(planes.data(), 1, logits, &value, nullptr, pool);
            for (int k = 0; k < 256; k++) max_logit = std::max(max_logit, (double)std::fabs(logits[k] - r.logits[k]));
            max_value = std::max(max_value, (double)std::fabs(value - r.value));
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / refs.size();
        bool ok = max_logit < 1e-3 && max_value < 1e-4;
        failures += !ok;
        std::printf("%-7s %zu positions: max |logit diff| %.2e, max |value diff| %.2e, %.2f ms per position, one thread  %s\n",
                    path == 0 ? (net.avx2() ? "AVX2" : "x86-64") : "x86-64", refs.size(), max_logit, max_value, ms, ok ? "OK" : "FAIL");
    }
    return failures;
}
