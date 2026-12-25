# CRUDEMCX engine (C++20)

RSI + Fisher Transform backtester and paper trader for MCX crude oil futures.

    g++ -std=c++20 -O2 -Iinclude src/main.cpp -o crudemcx
    g++ -std=c++20 -O2 -Iinclude tests/tests.cpp -o tests && ./tests
    ./crudemcx demo                  # synthetic data
    ./crudemcx research bars.csv     # header, then time,open,high,low,close (ISO time, IST)
    ./crudemcx paper < bars.csv      # simulated fills only

(CMake: `cmake -B build && cmake --build build && ctest --test-dir build`)

## Rules
- Long: Fisher turns up from below zero with RSI under the level. Short: mirrored.
- Fill at next open with slippage; ATR stop; size by 1% risk, capped by margin and max lots.
- Daily loss 2% stops entries for the day; 15% drawdown stops the run.
- 81 settings, 4 expanding walk-forward windows on the first 75%, last 25% run once.

## Limits
- Charges, margin and lot size in `Config` are assumptions: verify them.
- No contract rollover or expiry handling. Use a properly stitched series.
- Paper mode uses fixed default parameters and keeps no state across restarts.
- Re-running research after seeing the out-of-sample result spoils that test.
