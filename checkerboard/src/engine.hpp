// The engine behind the CheckerBoard interface: the network (net.hpp) as an
// evaluator for the search (engine/mcts.hpp), and one call that thinks about a
// position for a given time and returns the move it would play.
#pragma once
#include "../../engine_c/encoder.hpp"
#include "../engine/mcts.hpp"
#include "net.hpp"
#include <chrono>
#include <random>

namespace plaz {

using dama::Move;
using dama::Position;

// Network outputs -> priors over the legal moves, as evaluators.py and
// engine_c/inference_hub.hpp do: softmax over the DISTINCT policy indices of
// the legal moves, the probability shared equally by moves with the same index.
inline dama::EvalResult priors_from_logits(const Position& pos, const float* logits, float value) {
    dama::EvalResult r;
    r.value = value;
    const auto& moves = pos.legal_moves();
    if (moves.empty()) return r;
    bool flip = (pos.turn == dama::BLACK);
    std::vector<int> idx(moves.size());
    for (size_t i = 0; i < moves.size(); i++) idx[i] = dama::move_policy_index(moves[i], flip);
    std::vector<int> uniq;
    for (int ix : idx) if (std::find(uniq.begin(), uniq.end(), ix) == uniq.end()) uniq.push_back(ix);
    double mx = -1e30;
    for (int ix : uniq) mx = std::max(mx, (double)logits[ix]);
    double sum = 0.0;
    std::vector<double> ex(uniq.size());
    for (size_t k = 0; k < uniq.size(); k++) { ex[k] = std::exp((double)logits[uniq[k]] - mx); sum += ex[k]; }
    r.priors.resize(moves.size());
    for (size_t i = 0; i < moves.size(); i++) {
        size_t k = std::find(uniq.begin(), uniq.end(), idx[i]) - uniq.begin();
        int count = 0;
        for (int ix : idx) if (ix == idx[i]) count++;
        r.priors[i] = (float)(ex[k] / sum / count);
    }
    return r;
}

class NetEvaluator : public dama::IEvaluator {
public:
    NetEvaluator(const Network& net, Pool& pool) : net_(net), pool_(pool) {}
    std::vector<dama::EvalResult> evaluate_batch(const std::vector<Position>& positions) override {
        const int n = (int)positions.size();
        planes_.resize((size_t)n * IN * 64);
        logits_.resize((size_t)n * POLICY);
        values_.resize(n);
        for (int i = 0; i < n; i++) {
            const Position& p = positions[i];
            auto pl = dama::encode(p.board, p.turn, p.no_progress, dama::NO_PROGRESS_DRAW);
            std::copy(pl.begin(), pl.end(), planes_.begin() + (size_t)i * IN * 64);
        }
        net_.forward(planes_.data(), n, logits_.data(), values_.data(), nullptr, pool_);
        evaluations += n;
        std::vector<dama::EvalResult> out;
        out.reserve(n);
        for (int i = 0; i < n; i++) out.push_back(priors_from_logits(positions[i], logits_.data() + (size_t)i * POLICY, values_[i]));
        return out;
    }
    long long evaluations = 0;

private:
    const Network& net_;
    Pool& pool_;
    std::vector<float> planes_, logits_, values_;
};

struct Thought {
    bool has_move = false;
    Move move{};
    int sims = 0;
    double seconds = 0;
    double score = 0.5;          // expected score of the side to move, 0..1, after the search
    std::vector<std::pair<Move, double>> top;   // most visited moves and their share of the visits
};

// Searches `pos` until `seconds` have passed, `max_sims` simulations are done or
// *playnow becomes nonzero, and returns the most visited move. Batches of 8 as
// in training, shared among the pool's threads.
inline Thought think(const Network& net, const Position& pos, double seconds, int max_sims,
                     const volatile int* playnow, Pool& pool, std::mt19937& rng) {
    Thought t;
    const auto& legal = pos.legal_moves();
    if (legal.empty()) return t;
    t.has_move = true;
    if (legal.size() == 1) { t.move = legal[0]; t.top = {{legal[0], 1.0}}; return t; }
    auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    NetEvaluator ev(net, pool);
    dama::MCTSConfig cfg;
    cfg.n_sims = max_sims;
    cfg.c_puct = 1.5f;
    cfg.batch_size = 8;
    cfg.stop = [&](int done) {
        if (playnow && *playnow) return true;
        return done >= 16 && elapsed() >= seconds;   // at least two waves, so the move is a searched one
    };
    dama::MCTS mcts(ev, cfg, rng);
    auto children = mcts.run(pos, false);
    double total = 0;
    for (auto& [m, st] : children) total += st.N;
    std::sort(children.begin(), children.end(), [](auto& a, auto& b) { return a.second.N > b.second.N; });
    t.move = children[0].first;
    t.sims = (int)total;
    t.seconds = elapsed();
    // Q is from the point of view of the side to move AFTER the move
    t.score = (1.0 - children[0].second.Q) / 2.0;
    for (size_t i = 0; i < children.size() && i < 3; i++) t.top.push_back({children[i].first, total > 0 ? children[i].second.N / total : 0});
    return t;
}

}  // namespace plaz
