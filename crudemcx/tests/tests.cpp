#include <cassert>
#include <cstdio>
#include "data.hpp"
using namespace cx;

int main() {
    // Flat window (zero range) then movement: values stay finite (NaN regression).
    Fisher f(5); Rsi r(5);
    for (int i = 0; i < 20; ++i) { f.update(100, 100); r.update(100); }
    for (int i = 0; i < 20; ++i) { f.update(101 + i, 99 + i); r.update(100 + i); assert(std::isfinite(f.value())); }
    assert(f.value() > 0 && r.value() > 99);

    const Config c; const auto bars = demo();
    const Engine e = run(bars, 0, bars.size(), c, Params{});
    assert(!e.trades.empty());                                   // the strategy does signal
    for (const auto& t : e.trades)                               // every entry: next open + slippage
        for (const auto& b : bars)
            if (b.ts == t.entry_ts) assert(t.entry == b.open + t.side * c.slip_ticks * c.tick);

    double pnl = 0; for (const auto& t : e.trades) pnl += t.pnl;
    assert(std::abs(c.capital + pnl - e.equity()) < 1e-6);       // ledger reconciles

    const Engine shorter = run(bars, 0, bars.size() / 2, c, Params{});   // no lookahead
    for (std::size_t i = 0; i + 1 < shorter.trades.size(); ++i)
        assert(shorter.trades[i].pnl == e.trades[i].pnl);

    Config tight; tight.max_dd = 0.001;
    const Engine k = run(bars, 0, bars.size(), tight, Params{});
    assert(k.killed() && k.position() == 0 && k.trades.size() < e.trades.size());

    Config poor; poor.capital = 1000;                            // cannot afford one lot
    assert(run(bars, 0, bars.size(), poor, Params{}).trades.empty());

    bool threw = false;
    try { parse("2026-01-01T09:00,100,90,110,100"); } catch (const std::exception&) { threw = true; }
    assert(threw && cost(c, 6000, 1, false) > cost(c, 6000, 1, true));
    std::puts("all tests passed");
}
