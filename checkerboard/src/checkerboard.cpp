// PlazDraughts as a CheckerBoard engine (Italian draughts, gametype 22).
//
// CheckerBoard (Martin Fierz, 64-bit Windows) loads engines as DLLs with three
// functions: getmove, islegal and enginecommand. Their signatures and the
// meaning of the board and of struct CBmove follow the sample Italian engine
// that ships with CheckerBoard (source/dama.c); the orientation of the board
// between CheckerBoard and PlazDraughts is the one of tools/kingsrow.py, checked
// by its --validate.
//
// The network (run B's champion, cycle 200) is embedded in the DLL: one file to
// copy into CheckerBoard's engines folder, nothing else to install.
#include "engine.hpp"
#include <windows.h>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>

extern "C" const unsigned char plaz_weights_start[];
extern "C" const unsigned char plaz_weights_end[];

namespace {

constexpr int CB_WHITE = 1, CB_BLACK = 2, CB_MAN = 4, CB_KING = 8;
constexpr int CB_DRAW = 0, CB_WIN = 1, CB_LOSS = 2, CB_UNKNOWN = 3;
constexpr const char* NAME = "PlazDraughts 1.0";

struct coor { int x, y; };
struct CBmove {
    int jumps, newpiece, oldpiece;
    coor from, to;
    coor path[12];
    coor del[12];
    int delpiece[12];
};

// PlazDraughts square (row r, column c; row 0 = Black's side) <-> CheckerBoard
// coordinate b[x][y], as in tools/kingsrow.py, _to_cb.
inline coor to_cb(int s) { return {7 - (s & 7), s >> 3}; }
inline int from_cb(int x, int y) { return y * 8 + (7 - x); }
// CheckerBoard's square numbers for Italian draughts, as in dama.c: 1..4 on the
// row y = 0, from x = 0; on odd rows x starts at 1.
inline int cb_number(int s) { coor c = to_cb(s); return c.y * 4 + (c.x - (c.y & 1)) / 2 + 1; }

const plaz::Network& network() {
    static std::unique_ptr<plaz::Network> net;
    static std::once_flag once;
    std::call_once(once, [] {
        const unsigned char* p = plaz_weights_start;
        if (std::memcmp(p, "PDW1", 4) != 0) throw std::runtime_error("weights: bad header");
        uint32_t count;
        std::memcpy(&count, p + 4, 4);
        const float* data = reinterpret_cast<const float*>(p + 8);
        float contempt;
        std::memcpy(&contempt, p + 8 + (size_t)count * 4, 4);
        net = std::make_unique<plaz::Network>(data, count, contempt);
    });
    return *net;
}

// The search sends the network 8 positions at a time (as in training), shared
// among a few threads: by default half the logical cores, at most 6, since a
// batch waits for its slowest position. "set threads N" changes it (1..16) for
// the next move.
int threads_wanted = [] {
    unsigned hw = std::thread::hardware_concurrency();
    return (int)std::max(1u, std::min(6u, hw / 2));
}();
plaz::Pool& pool() {
    static std::unique_ptr<plaz::Pool> p;
    if (!p || p->size() != threads_wanted) { p.reset(); p = std::make_unique<plaz::Pool>(threads_wanted); }
    return *p;
}

dama::Position read_board(int b[8][8], int color) {
    dama::Board board{};
    for (int x = 0; x < 8; x++)
        for (int y = 0; y < 8; y++) {
            int v = b[x][y];
            if (!(v & (CB_MAN | CB_KING))) continue;
            int8_t piece = (v & CB_KING) ? 2 : 1;
            if (v & CB_BLACK) piece = -piece;
            board[from_cb(x, y)] = piece;
        }
    return dama::Position(board, color == CB_WHITE ? dama::WHITE : dama::BLACK, 0);
}

int cb_piece(int8_t p) {
    if (p == 0) return 0;
    return (p > 0 ? CB_WHITE : CB_BLACK) | (dama::is_king(p) ? CB_KING : CB_MAN);
}

CBmove to_cbmove(const dama::Position& pos, const dama::Move& m) {
    CBmove out{};
    int8_t piece = pos.board[m.frm];
    out.jumps = m.n_cap;
    out.oldpiece = cb_piece(piece);
    out.newpiece = (piece > 0 ? CB_WHITE : CB_BLACK) | ((dama::is_king(piece) || m.promotes) ? CB_KING : CB_MAN);
    out.from = to_cb(m.frm);
    out.to = to_cb(m.to);
    out.path[0] = out.from;
    if (m.n_cap == 0) {
        out.path[1] = out.to;
    } else {
        // Italian captures are short jumps: each landing square is just past the piece taken
        int cur = m.frm;
        for (int i = 0; i < m.n_cap && i < 12; i++) {
            int cap = m.captured[i];
            int land = dama::sq(2 * dama::rrow(cap) - dama::rrow(cur), 2 * dama::ccol(cap) - dama::ccol(cur));
            out.del[i] = to_cb(cap);
            out.delpiece[i] = cb_piece(pos.board[cap]);
            out.path[i + 1] = to_cb(land);
            cur = land;
        }
    }
    return out;
}

void write_board(int b[8][8], const CBmove& m) {
    b[m.from.x][m.from.y] = 0;
    for (int i = 0; i < m.jumps && i < 12; i++) b[m.del[i].x][m.del[i].y] = 0;
    b[m.to.x][m.to.y] = m.newpiece;
}

std::string notation(const dama::Move& m) {
    char buf[64];
    if (m.n_cap == 0) { std::snprintf(buf, sizeof buf, "%d-%d", cb_number(m.frm), cb_number(m.to)); return buf; }
    std::string s = std::to_string(cb_number(m.frm));
    int cur = m.frm;
    for (int i = 0; i < m.n_cap; i++) {
        int cap = m.captured[i];
        int land = dama::sq(2 * dama::rrow(cap) - dama::rrow(cur), 2 * dama::ccol(cap) - dama::ccol(cur));
        s += "x" + std::to_string(cb_number(land));
        cur = land;
    }
    return s;
}

std::mt19937 rng(20261115);
int max_sims = 100000;   // a ceiling for the tree's memory; time is the real limit

}  // namespace

extern "C" {

__declspec(dllexport) int WINAPI enginecommand(char command[256], char reply[256]) {
    char cmd[256] = {0}, p1[256] = {0}, p2[256] = {0};
    std::sscanf(command, "%255s %255s %255s", cmd, p1, p2);
    std::strcpy(reply, "?");
    if (!std::strcmp(cmd, "name")) { std::snprintf(reply, 256, "%s", NAME); return 1; }
    if (!std::strcmp(cmd, "about")) {
        std::snprintf(reply, 256,
                      "%s\n\nItalian draughts engine that learned by playing against itself: "
                      "a neural network (run B, cycle 200) and a Monte Carlo tree search.\n"
                      "(c) 2026 Leonardo Plazzogna, MIT licence.\n%s",
                      NAME, network().avx2() ? "AVX2" : "x86-64");
        return 1;
    }
    if (!std::strcmp(cmd, "get")) {
        if (!std::strcmp(p1, "gametype")) { std::strcpy(reply, "22"); return 1; }
        if (!std::strcmp(p1, "protocolversion")) { std::strcpy(reply, "2"); return 1; }
        if (!std::strcmp(p1, "maxsims")) { std::snprintf(reply, 256, "%d", max_sims); return 1; }
        if (!std::strcmp(p1, "threads")) { std::snprintf(reply, 256, "%d", threads_wanted); return 1; }
        return 0;
    }
    if (!std::strcmp(cmd, "set")) {
        if (!std::strcmp(p1, "maxsims")) { int n = std::atoi(p2); if (n >= 16) { max_sims = n; std::strcpy(reply, "ok"); return 1; } }
        if (!std::strcmp(p1, "threads")) { int n = std::atoi(p2); if (n >= 1 && n <= 16) { threads_wanted = n; std::strcpy(reply, "ok"); return 1; } }
        return 0;
    }
    return 0;
}

__declspec(dllexport) int WINAPI islegal(int b[8][8], int color, int from, int to, CBmove* move) {
    try {
        dama::Position pos = read_board(b, color);
        for (const dama::Move& m : pos.legal_moves())
            if (cb_number(m.frm) == from && cb_number(m.to) == to) {
                if (move) *move = to_cbmove(pos, m);
                return 1;
            }
    } catch (...) {}
    return 0;
}

__declspec(dllexport) int WINAPI getmove(int b[8][8], int color, double maxtime, char str[255], int* playnow,
                                         int info, int moreinfo, CBmove* move) {
    (void)info; (void)moreinfo;
    try {
        dama::Position pos = read_board(b, color);
        double seconds = maxtime > 0 ? maxtime * 0.9 : 1.0;
        plaz::Thought t = plaz::think(network(), pos, seconds, max_sims, playnow, pool(), rng);
        if (!t.has_move) { if (str) std::snprintf(str, 255, "%s: no legal moves", NAME); return CB_LOSS; }
        CBmove m = to_cbmove(pos, t.move);
        if (move) *move = m;
        write_board(b, m);
        if (str) {
            std::string others;
            for (size_t i = 1; i < t.top.size(); i++) others += ", " + notation(t.top[i].first) + " " + std::to_string((int)std::lround(100 * t.top[i].second)) + "%";
            std::snprintf(str, 255, "%s: %s (%d%% of the search%s), %d sims in %.1f s, expected score %d%%",
                          NAME, notation(t.move).c_str(), (int)std::lround(100 * t.top[0].second), others.c_str(),
                          t.sims, t.seconds, (int)std::lround(100 * t.score));
        }
        return CB_UNKNOWN;
    } catch (const std::exception& e) {
        if (str) std::snprintf(str, 255, "%s: error: %s", NAME, e.what());
    } catch (...) {
        if (str) std::snprintf(str, 255, "%s: error", NAME);
    }
    return CB_UNKNOWN;
}

}  // extern "C"
