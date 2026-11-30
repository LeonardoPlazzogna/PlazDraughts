// The DLL through CheckerBoard's own interface, against Kingsrow Italian.
//
//   build/cbmatch.exe <plazdraughts dll> <kingsrow dll> [games] [plazdraughts seconds] [kingsrow seconds]
//
// 1. islegal: on 150 positions from random play, every (from, to) pair 1..32 is
//    asked to both DLLs; the pairs they accept must be the same, and the same as
//    PlazDraughts' legal moves. This checks the square numbers and the board
//    orientation against an engine that CheckerBoard already uses.
// 2. Games, colours alternating: each engine's getmove answer must be one of the
//    legal moves (start, end and pieces taken), and the board the DLL writes back
//    must be the board after that move. Rules and the end of the game are
//    PlazDraughts' (no-progress draw after 80 plies, 300 plies at most).
#include "../../engine_c/position.hpp"
#include <windows.h>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <string>

struct coor { int x, y; };
struct CBmove { int jumps, newpiece, oldpiece; coor from, to; coor path[12]; coor del[12]; int delpiece[12]; };
using GetMove = int(WINAPI*)(int[8][8], int, double, char*, int*, int, int, CBmove*);
using IsLegal = int(WINAPI*)(int[8][8], int, int, int, CBmove*);
using Command = int(WINAPI*)(char*, char*);

struct Engine {
    HMODULE h; GetMove getmove; IsLegal islegal; Command command; std::string name;
    explicit Engine(const char* path) {
        h = LoadLibraryA(path);
        if (!h) { std::fprintf(stderr, "cannot load %s (error %lu)\n", path, GetLastError()); std::exit(2); }
        getmove = (GetMove)GetProcAddress(h, "getmove");
        islegal = (IsLegal)GetProcAddress(h, "islegal");
        command = (Command)GetProcAddress(h, "enginecommand");
        name = ask("name");
        std::string gt = ask("get gametype");
        std::printf("%s: gametype %s\n", name.c_str(), gt.c_str());
        if (gt != "22") std::exit(3);
    }
    std::string ask(const char* c) {
        char cmd[256] = {0}, reply[1024] = {0};
        std::snprintf(cmd, sizeof cmd, "%s", c);
        command(cmd, reply);
        return reply;
    }
};

constexpr int CB_WHITE = 1, CB_BLACK = 2, CB_MAN = 4, CB_KING = 8;
inline coor to_cb(int s) { return {7 - (s & 7), s >> 3}; }
inline int from_cb(coor c) { return c.y * 8 + (7 - c.x); }

void cb_board(const dama::Position& pos, int b[8][8]) {
    std::memset(b, 0, sizeof(int) * 64);
    for (int s = 0; s < 64; s++) {
        int8_t p = pos.board[s];
        if (!p) continue;
        coor c = to_cb(s);
        b[c.x][c.y] = (p > 0 ? CB_WHITE : CB_BLACK) | (dama::is_king(p) ? CB_KING : CB_MAN);
    }
}
int cb_color(const dama::Position& pos) { return pos.turn == dama::WHITE ? CB_WHITE : CB_BLACK; }

std::set<std::pair<int, int>> legal_pairs(Engine& e, const dama::Position& pos) {
    std::set<std::pair<int, int>> out;
    int b[8][8];
    for (int f = 1; f <= 32; f++)
        for (int t = 1; t <= 32; t++) {
            cb_board(pos, b);
            CBmove m{};
            if (e.islegal(b, cb_color(pos), f, t, &m)) out.insert({from_cb(m.from), from_cb(m.to)});
        }
    return out;
}

// the legal move matching a CheckerBoard answer, or -1
int match(const dama::Position& pos, const CBmove& m) {
    const auto& moves = pos.legal_moves();
    int frm = from_cb(m.from), to = from_cb(m.to);
    std::multiset<int> taken;
    for (int i = 0; i < m.jumps && i < 12; i++) taken.insert(from_cb(m.del[i]));
    int found = -1;
    for (size_t i = 0; i < moves.size(); i++) {
        if (moves[i].frm != frm || moves[i].to != to) continue;
        std::multiset<int> ours(moves[i].captured, moves[i].captured + moves[i].n_cap);
        if (ours == taken) return (int)i;
        if (found < 0 && m.jumps == 0) found = (int)i;
    }
    return found;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: cbmatch <plazdraughts dll> <kingsrow dll> [games] [plazdraughts s] [kingsrow s]\n"); return 1; }
    int games = argc > 3 ? std::atoi(argv[3]) : 2;
    double our_t = argc > 4 ? std::atof(argv[4]) : 0.5, kr_t = argc > 5 ? std::atof(argv[5]) : 0.1;
    char ours_full[MAX_PATH];
    GetFullPathNameA(argv[1], MAX_PATH, ours_full, nullptr);
    // Kingsrow needs egdb64.dll (CheckerBoard's folder) and finds its opening
    // book in the working folder, as in tools/kingsrow.py
    std::string kr = argv[2], engines = kr.substr(0, kr.find_last_of("\\/")), root = engines.substr(0, engines.find_last_of("\\/"));
    SetDllDirectoryA(root.c_str());
    SetCurrentDirectoryA(engines.c_str());
    Engine us(ours_full), them(kr.c_str());
    std::printf("about Kingsrow: %s\n", them.ask("about").c_str());

    // 1. islegal
    std::mt19937 rng(7);
    dama::Position pos;
    int same = 0, n = 0, captures = 0;
    while (n < 150) {
        if (pos.is_terminal()) { pos = dama::Position(); continue; }
        std::set<std::pair<int, int>> own;
        for (const auto& m : pos.legal_moves()) own.insert({m.frm, m.to});
        auto a = legal_pairs(us, pos), b = legal_pairs(them, pos);
        same += (a == b && a == own);
        captures += pos.legal_moves()[0].is_capture();
        if (!(a == b && a == own)) std::printf("  islegal differs at position %d: ours %zu, Kingsrow %zu, rules %zu\n", n, a.size(), b.size(), own.size());
        n++;
        const auto& mv = pos.legal_moves();
        pos = pos.play(mv[rng() % mv.size()]);
    }
    std::printf("islegal: %d/%d positions with the same moves in both DLLs and in PlazDraughts' rules (%d with captures)\n", same, n, captures);
    if (same != n) return 4;

    // 2. games
    int won = 0, drawn = 0, lost = 0, bad = 0;
    for (int g = 0; g < games; g++) {
        bool we_white = g % 2 == 0;
        dama::Position p;
        int plies = 0;
        std::string moves;
        while (!p.is_terminal() && plies < 300) {
            bool ours = (p.turn == dama::WHITE) == we_white;
            Engine& e = ours ? us : them;
            int b[8][8]; cb_board(p, b);
            char str[1024] = {0};
            int playnow = 0;
            CBmove m{};
            e.getmove(b, cb_color(p), ours ? our_t : kr_t, str, &playnow, 0, 0, &m);
            int k = match(p, m);
            if (k < 0) { std::printf("  game %d ply %d: %s answered a move that is not legal\n", g + 1, plies, e.name.c_str()); bad++; break; }
            dama::Position next = p.play(p.legal_moves()[k]);
            if (ours) {
                int want[8][8]; cb_board(next, want);
                if (std::memcmp(want, b, sizeof want) != 0) { std::printf("  game %d ply %d: the board written back is wrong\n", g + 1, plies); bad++; }
                if (plies < 2) std::printf("  status line: %s\n", str);
            }
            p = next;
            plies++;
        }
        auto r = p.result();
        int res = r ? (we_white ? *r : -*r) : 0;
        won += res > 0; drawn += res == 0; lost += res < 0;
        std::printf("game %d: PlazDraughts %s, %s, %d plies%s  [%dW %dD %dL]\n", g + 1, we_white ? "White" : "Black",
                    res > 0 ? "WON" : res < 0 ? "lost" : "draw", plies, plies >= 300 ? " (cut at 300)" : "", won, drawn, lost);
        std::fflush(stdout);
    }
    std::printf("illegal or wrong answers: %d\n", bad);
    return bad ? 5 : 0;
}
