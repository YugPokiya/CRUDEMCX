#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <deque>
#include <string>
#include <vector>

namespace cx {

struct Bar { std::string ts; double open, high, low, close; };

struct Params { int rsi_period = 14, fisher_period = 9; double rsi_level = 50, stop_atr = 2; };

// MCX crude defaults. Charges and margin change: check them against your broker.
struct Config {
    double capital = 1'000'000, lot = 100, tick = 1, slip_ticks = 2;
    double risk_frac = 0.01, margin_frac = 0.35, daily_loss = 0.02, max_dd = 0.15;
    int max_lots = 10, atr_period = 14;
    double brokerage = 20, exch = 0.000021, sebi = 0.000001, ctt_sell = 0.0001,
           stamp_buy = 0.00002, gst = 0.18;
};

inline double cost(const Config& c, double price, int lots, bool buy) {
    const double value = price * c.lot * lots;
    const double taxable = c.brokerage + value * (c.exch + c.sebi);
    return taxable * (1 + c.gst) + value * (buy ? c.stamp_buy : c.ctt_sell);
}

// Wilder RSI. ready() is false until `n` price changes have been seen.
class Rsi {
    int n_, count_ = 0; double prev_ = 0, gain_ = 0, loss_ = 0; bool has_ = false;
public:
    explicit Rsi(int n) : n_(n) {}
    void update(double close) {
        if (!has_) { prev_ = close; has_ = true; return; }
        const double d = close - prev_; prev_ = close;
        const double k = count_ < n_ ? count_ + 1 : n_;
        gain_ += (std::max(d, 0.0) - gain_) / k;
        loss_ += (std::max(-d, 0.0) - loss_) / k;
        ++count_;
    }
    bool ready() const { return count_ >= n_; }
    double value() const {
        const double sum = gain_ + loss_;
        return sum > 0 ? 100 * gain_ / sum : 50;   // flat market: no 0/0
    }
};

// Ehlers Fisher Transform. The recursion starts only on a full window and guards
// a zero range, so a NaN can never enter the state and poison every later value.
class Fisher {
    std::size_t n_; std::deque<double> mid_; double x_ = 0, f_ = 0, prev_ = 0; int count_ = 0;
public:
    explicit Fisher(int n) : n_(static_cast<std::size_t>(n)) {}
    void update(double high, double low) {
        const double m = (high + low) / 2;
        mid_.push_back(m);
        if (mid_.size() > n_) mid_.pop_front();
        if (mid_.size() < n_) return;
        const auto [lo, hi] = std::minmax_element(mid_.begin(), mid_.end());
        const double range = *hi - *lo;
        const double raw = range > 0 ? 2 * (m - *lo) / range - 1 : 0;
        x_ = std::clamp(0.33 * raw + 0.67 * x_, -0.999, 0.999);
        prev_ = f_;
        f_ = 0.5 * std::log((1 + x_) / (1 - x_)) + 0.5 * f_;
        ++count_;
    }
    bool ready() const { return count_ >= 2; }
    double value() const { return f_; }
    double previous() const { return prev_; }
};

struct Trade { std::string entry_ts, exit_ts; int side, lots; double entry, exit, pnl; std::string why; };

// One engine for both backtest and paper trading: it sees one bar at a time,
// so it cannot look ahead.
class Engine {
    Config c_; Params p_; Rsi rsi_; Fisher fisher_;
    double atr_ = 0, prev_close_ = 0; int atr_n_ = 0;
    int pos_ = 0, lots_ = 0, want_ = 0; bool pending_ = false;
    double entry_ = 0, stop_ = 0, entry_cost_ = 0, order_stop_dist_ = 0;
    std::string entry_ts_, day_, pending_why_;
    double cash_, equity_, peak_, day_start_;
    bool day_halt_ = false, killed_ = false;
    Bar last_{};

    double slip(double price, bool buy) const { return price + (buy ? 1 : -1) * c_.slip_ticks * c_.tick; }

    void close(double raw, const std::string& ts, const std::string& why) {
        if (!pos_) return;
        const bool buy = pos_ < 0;
        const double px = slip(raw, buy), fee = cost(c_, px, lots_, buy);
        const double gross = pos_ * (px - entry_) * c_.lot * lots_;
        cash_ += gross - fee;
        trades.push_back({entry_ts_, ts, pos_, lots_, entry_, px, gross - fee - entry_cost_, why});
        pos_ = lots_ = 0;
    }
    void open(int side, const Bar& b) {
        const bool buy = side > 0;
        const double px = slip(b.open, buy), dist = order_stop_dist_;
        if (dist <= 0) return;
        const double by_risk = cash_ * c_.risk_frac / (dist * c_.lot);
        const double by_margin = cash_ / (px * c_.lot * c_.margin_frac);
        const int lots = static_cast<int>(std::max(0.0, std::min({by_risk, by_margin, double(c_.max_lots)})));
        if (lots < 1) return;                       // never round up past the risk limit
        pos_ = side; lots_ = lots; entry_ = px; entry_ts_ = b.ts; stop_ = px - side * dist;
        entry_cost_ = cost(c_, px, lots, buy); cash_ -= entry_cost_;
    }
    void mark(double price) {
        equity_ = cash_ + pos_ * (price - entry_) * c_.lot * lots_;
    }

public:
    std::vector<Trade> trades;
    std::vector<double> daily_equity;               // one value per finished day

    Engine(const Config& c, const Params& p)
        : c_(c), p_(p), rsi_(p.rsi_period), fisher_(p.fisher_period),
          cash_(c.capital), equity_(c.capital), peak_(c.capital), day_start_(c.capital) {}

    void on_bar(const Bar& b, bool trading = true) {
        const std::string day = b.ts.substr(0, 10);
        if (trading && day != day_) {
            if (!day_.empty()) daily_equity.push_back(equity_);
            day_ = day; day_start_ = equity_; day_halt_ = false;
        }
        // 1. Orders decided on the previous close fill at this open.
        if (trading && pending_) {
            if (pos_ != want_) {
                close(b.open, b.ts, pending_why_);
                if (want_ && !killed_ && !day_halt_) open(want_, b);
            }
            pending_ = false;
        }
        // 2. Protective stop; a gap through it fills at the open.
        if (pos_ > 0 && b.low <= stop_) close(std::min(b.open, stop_), b.ts, "stop");
        else if (pos_ < 0 && b.high >= stop_) close(std::max(b.open, stop_), b.ts, "stop");

        // 3. Indicators use this completed bar.
        rsi_.update(b.close);
        fisher_.update(b.high, b.low);
        const double tr = atr_n_ == 0 ? b.high - b.low
            : std::max({b.high - b.low, std::abs(b.high - prev_close_), std::abs(b.low - prev_close_)});
        const int k = atr_n_ < c_.atr_period ? atr_n_ + 1 : c_.atr_period;
        atr_ += (tr - atr_) / k; ++atr_n_; prev_close_ = b.close; last_ = b;
        if (!trading) return;

        // 4. Risk limits, checked on the close.
        mark(b.close);
        peak_ = std::max(peak_, equity_);
        if (equity_ <= peak_ * (1 - c_.max_dd)) killed_ = true;
        if (equity_ <= day_start_ * (1 - c_.daily_loss)) day_halt_ = true;
        if (killed_ || day_halt_) {
            if (pos_) { pending_ = true; want_ = 0; pending_why_ = killed_ ? "kill switch" : "daily loss"; }
            return;
        }
        // 5. Signal: Fisher turns while RSI is still on the cheap (or rich) side.
        if (!rsi_.ready() || !fisher_.ready() || atr_n_ < c_.atr_period) return;
        const double f = fisher_.value(), g = fisher_.previous(), r = rsi_.value();
        int signal = 0;
        if (f > g && g < 0 && r < p_.rsi_level) signal = 1;
        else if (f < g && g > 0 && r > 100 - p_.rsi_level) signal = -1;
        if (signal && signal != pos_) {
            pending_ = true; want_ = signal; pending_why_ = "reverse";
            order_stop_dist_ = p_.stop_atr * atr_;
        }
    }

    // Flatten at the last close so a finished segment has no open position.
    void finish() {
        if (day_.empty()) return;
        close(last_.close, last_.ts, "end of data");
        equity_ = cash_; pending_ = false;
        daily_equity.push_back(equity_);
    }
    double equity() const { return equity_; }
    int position() const { return pos_ * lots_; }
    bool killed() const { return killed_; }
};

struct Stats { double ret = 0, sharpe = 0, max_dd = 0; std::size_t trades = 0; };

inline Stats stats(const Engine& e, const Config& c) {
    Stats s; s.trades = e.trades.size(); s.ret = e.equity() / c.capital - 1;
    double prev = c.capital, peak = c.capital, mean = 0, m2 = 0; int n = 0;
    for (double v : e.daily_equity) {
        const double r = v / prev - 1; prev = v; ++n;
        const double d = r - mean; mean += d / n; m2 += d * (r - mean);
        peak = std::max(peak, v); s.max_dd = std::max(s.max_dd, 1 - v / peak);
    }
    if (n > 1 && m2 > 0) s.sharpe = mean / std::sqrt(m2 / (n - 1)) * std::sqrt(252.0);
    return s;
}

// Trade bars [from, to); earlier bars only warm the indicators.
inline Engine run(const std::vector<Bar>& bars, std::size_t from, std::size_t to,
                  const Config& c, const Params& p) {
    Engine e(c, p);
    for (std::size_t i = from > 200 ? from - 200 : 0; i < to; ++i) e.on_bar(bars[i], i >= from);
    e.finish();
    return e;
}

}  // namespace cx
