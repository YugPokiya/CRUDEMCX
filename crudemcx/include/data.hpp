#pragma once
#include <cstdio>
#include <random>
#include <sstream>
#include <stdexcept>
#include "engine.hpp"

namespace cx {

// timestamp,open,high,low,close[,...]  with ISO-8601 timestamps.
inline Bar parse(const std::string& line) {
    std::stringstream ss(line);
    Bar b; std::string f[4];
    std::getline(ss, b.ts, ',');
    for (auto& v : f) if (!std::getline(ss, v, ',')) throw std::runtime_error("short row: " + line);
    if (b.ts.size() < 10 || b.ts[4] != '-') throw std::runtime_error("need ISO timestamp: " + line);
    b.open = std::stod(f[0]); b.high = std::stod(f[1]); b.low = std::stod(f[2]); b.close = std::stod(f[3]);
    const bool ok = std::isfinite(b.open + b.high + b.low + b.close) && b.low > 0 &&
                    b.high >= std::max(b.open, b.close) && b.low <= std::min(b.open, b.close);
    if (!ok) throw std::runtime_error("bad prices: " + line);
    return b;
}

// Random-walk bars for checking that the program runs. Not market data.
inline std::vector<Bar> demo(int days = 500, int per_day = 14, unsigned seed = 42) {
    std::mt19937 rng(seed); std::normal_distribution<double> n(0, 1);
    std::vector<Bar> out; double px = 6000;
    for (int d = 0; d < days; ++d)
        for (int h = 0; h < per_day; ++h) {
            const double o = std::round(px + 4 * n(rng)), cl = std::round(o + 20 * n(rng));
            const double hi = std::max(o, cl) + std::round(std::abs(8 * n(rng)));
            const double lo = std::min(o, cl) - std::round(std::abs(8 * n(rng)));
            char ts[32];
            std::snprintf(ts, sizeof ts, "%04d-%02d-%02dT%02d:00",
                          2023 + d / 336, 1 + d / 28 % 12, 1 + d % 28, 9 + h);
            out.push_back({ts, o, hi, lo, cl}); px = cl;
        }
    return out;
}

}  // namespace cx
