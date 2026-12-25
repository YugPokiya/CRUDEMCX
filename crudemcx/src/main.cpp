#include <fstream>
#include <iostream>
#include "data.hpp"
using namespace cx;

static std::vector<Bar> load(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<Bar> bars; std::string line;
    std::getline(in, line);                                   // header
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        Bar b = parse(line);
        if (!bars.empty() && b.ts <= bars.back().ts) throw std::runtime_error("unsorted or duplicate: " + b.ts);
        bars.push_back(b);
    }
    return bars;
}

static std::vector<Params> grid() {                           // 3^4 = 81 settings
    std::vector<Params> g;
    for (int r : {7, 14, 21}) for (int f : {5, 9, 13})
        for (double l : {40.0, 50.0, 60.0}) for (double s : {1.5, 2.0, 3.0}) g.push_back({r, f, l, s});
    return g;
}

static void show(const char* name, const Stats& s) {
    std::printf("%-22s return %7.2f%%  sharpe %6.2f  maxDD %5.2f%%  trades %zu\n",
                name, 100 * s.ret, s.sharpe, 100 * s.max_dd, s.trades);
}

static void research(const std::vector<Bar>& bars) {
    const Config c;
    if (bars.size() < 1000) throw std::runtime_error("need at least 1000 bars");
    const std::size_t oos = bars.size() * 3 / 4, step = oos / 5;   // last 25% is held out
    const auto g = grid();
    std::vector<std::vector<double>> val(g.size());
    int good_folds = 0;
    for (int fold = 1; fold <= 4; ++fold) {                   // expanding walk-forward
        const std::size_t cut = step * fold, end = fold == 4 ? oos : cut + step;
        std::size_t best = 0; double best_train = -1e18;
        for (std::size_t i = 0; i < g.size(); ++i) {
            const double train = stats(run(bars, 0, cut, c, g[i]), c).sharpe;
            val[i].push_back(stats(run(bars, cut, end, c, g[i]), c).sharpe);
            if (train > best_train) { best_train = train; best = i; }
        }
        good_folds += val[best].back() > 0;
        std::printf("fold %d: train sharpe %6.2f -> next window %6.2f\n", fold, best_train, val[best].back());
    }
    std::size_t pick = 0; double pick_score = -1e18;          // best median across windows
    for (std::size_t i = 0; i < g.size(); ++i) {
        auto v = val[i]; std::sort(v.begin(), v.end());
        const double med = (v[1] + v[2]) / 2;
        if (med > pick_score) { pick_score = med; pick = i; }
    }
    const Params p = g[pick];
    std::printf("\nchosen: rsi=%d fisher=%d level=%.0f stopATR=%.1f (median window sharpe %.2f)\n",
                p.rsi_period, p.fisher_period, p.rsi_level, p.stop_atr, pick_score);
    show("in-sample", stats(run(bars, 0, oos, c, p), c));
    const Stats o = stats(run(bars, oos, bars.size(), c, p), c);
    show("out-of-sample (once)", o);
    if (good_folds < 3) std::puts("WARNING: walk-forward picks lost money in most windows");
    if (o.sharpe <= 0) std::puts("WARNING: no out-of-sample edge");
    if (o.sharpe < 0.5 * pick_score) std::puts("WARNING: out-of-sample sharpe under half of validation (overfit)");
    if (o.trades < 30) std::puts("WARNING: fewer than 30 out-of-sample trades");
}

// Simulated only: reads completed bars from stdin, sends no orders to any broker.
static void paper() {
    Engine e(Config{}, Params{});
    std::string line, last; std::size_t seen = 0;
    while (std::getline(std::cin, line)) {
        if (line.empty() || line.rfind("time", 0) == 0) continue;
        const Bar b = parse(line);
        if (b.ts <= last) continue;                           // ignore replayed bars
        last = b.ts; e.on_bar(b);
        for (; seen < e.trades.size(); ++seen) {
            const Trade& t = e.trades[seen];
            std::printf("closed %s %d lot(s) %.0f -> %.0f pnl %.0f (%s)\n",
                        t.side > 0 ? "long" : "short", t.lots, t.entry, t.exit, t.pnl, t.why.c_str());
        }
        std::printf("%s position %d equity %.0f%s\n", b.ts.c_str(), e.position(), e.equity(),
                    e.killed() ? " KILLED" : "");
        std::fflush(stdout);
    }
}

int main(int argc, char** argv) {
    const std::string cmd = argc > 1 ? argv[1] : "";
    try {
        if (cmd == "demo") { std::puts("SYNTHETIC random data: results mean nothing about crude.\n"); research(demo()); }
        else if (cmd == "research" && argc > 2) research(load(argv[2]));
        else if (cmd == "paper") paper();
        else { std::puts("usage: crudemcx demo | research bars.csv | paper < bars.csv"); return 2; }
    } catch (const std::exception& ex) { std::cerr << "error: " << ex.what() << '\n'; return 1; }
}
