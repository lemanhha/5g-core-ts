#!/usr/bin/env bash
# Chay song song 9 lenh benchmark (moi lenh 1 process rieng -> tan dung nhieu core hon).
# Luu y: ca 9 process se cung goi Toto tren 1 GPU -> phan GPU se bi xep hang cho nhau,
# nhung phan CPU (fit cac candidate khac) se chay that song song tren nhieu core.
set -u

LOG_DIR="logs"
RESULTS_DIR="results"
mkdir -p "$LOG_DIR" "$RESULTS_DIR/synthetic" "$RESULTS_DIR/boom/n32" "$RESULTS_DIR/boom/n128" "$RESULTS_DIR/ett"

COMMON_ARGS="--horizon 12 --stride 12 --train-ratio 0.7 --include-calibrated --calibrated-preset full --include-global-best --include-simple-ensemble --include-toto"

echo "Bat dau 9 job song song..."

# 1) Synthetic
python3 benchmark_5gc_forecasting.py $COMMON_ARGS \
  --output-dir "$RESULTS_DIR/synthetic" \
  > "$LOG_DIR/synthetic.txt" 2>&1 &

# 2-4) BOOM N=32
python3 benchmark_5gc_forecasting.py --input-csv data/boom/n32_5T.csv --seasonal-period 288 $COMMON_ARGS \
  --output-dir "$RESULTS_DIR/boom/n32_5T" \
  > "$LOG_DIR/boom_n32_5T.txt" 2>&1 &

python3 benchmark_5gc_forecasting.py --input-csv data/boom/n32_T.csv --seasonal-period 1440 $COMMON_ARGS \
  --output-dir "$RESULTS_DIR/boom/n32_T" \
  > "$LOG_DIR/boom_n32_T.txt" 2>&1 &

python3 benchmark_5gc_forecasting.py --input-csv data/boom/n32_30T.csv --seasonal-period 48 $COMMON_ARGS \
  --output-dir "$RESULTS_DIR/boom/n32_30T" \
  > "$LOG_DIR/boom_n32_30T.txt" 2>&1 &

# 5-7) BOOM N=128
python3 benchmark_5gc_forecasting.py --input-csv data/boom/n128_5T.csv --seasonal-period 288 $COMMON_ARGS \
  --output-dir "$RESULTS_DIR/boom/n128_5T" \
  > "$LOG_DIR/boom_n128_5T.txt" 2>&1 &

python3 benchmark_5gc_forecasting.py --input-csv data/boom/n128_T.csv --seasonal-period 1440 $COMMON_ARGS \
  --output-dir "$RESULTS_DIR/boom/n128_T" \
  > "$LOG_DIR/boom_n128_T.txt" 2>&1 &

python3 benchmark_5gc_forecasting.py --input-csv data/boom/n128_30T.csv --seasonal-period 48 $COMMON_ARGS \
  --output-dir "$RESULTS_DIR/boom/n128_30T" \
  > "$LOG_DIR/boom_n128_30T.txt" 2>&1 &

# 8-9) ETT
python3 benchmark_5gc_forecasting.py --input-csv data/ett-small-hourly.csv --seasonal-period 24 $COMMON_ARGS \
  --output-dir "$RESULTS_DIR/ett/hourly" \
  > "$LOG_DIR/ett_hourly.txt" 2>&1 &

python3 benchmark_5gc_forecasting.py --input-csv data/ett-small-15min.csv --seasonal-period 96 $COMMON_ARGS \
  --output-dir "$RESULTS_DIR/ett/15min" \
  > "$LOG_DIR/ett_15min.txt" 2>&1 &

echo "Da submit 9 job (PID: $(jobs -p | tr '\n' ' '))"
echo "Theo doi: tail -f logs/*.txt   hoac   watch -n 5 'ls -la results/**/*.csv'"

wait
echo "=== TOAN BO 9 JOB DA XONG ==="