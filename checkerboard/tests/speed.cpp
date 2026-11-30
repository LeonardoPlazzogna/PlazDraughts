// Simulations per second of the engine's search, by number of threads.
//   build/speed.exe
#include "../src/engine.hpp"
#include <cstdio>
extern "C" const unsigned char plaz_weights_start[];
int main() {
    uint32_t count; std::memcpy(&count, plaz_weights_start + 4, 4);
    plaz::Network net(reinterpret_cast<const float*>(plaz_weights_start + 8), count, 0.0f);
    std::printf("cores: %u, AVX2: %s\n", std::thread::hardware_concurrency(), net.avx2() ? "yes" : "no");
    dama::Position pos;   // the opening position, then one a few moves in
    for (int threads : {4, 2, 3, 4, 5, 6, 8, 4}) {
        std::mt19937 rng(1);
        plaz::Pool pool(threads);
        auto t = plaz::think(net, pos, 1e9, 2000, nullptr, pool, rng);
        std::printf("%d threads: %d sims in %.2f s = %.0f sims/s\n", threads, t.sims, t.seconds, t.sims / t.seconds);
    }
}
