#!/usr/bin/env bash
set -euo pipefail

# Default order:
# 1. PROFILE_LOG_DIR environment variable, if set
# 2. Current directory
# 3. --log-dir overrides both
BASE_LOG_DIR="${PROFILE_LOG_DIR:-.}"

usage() {
  echo "Usage:"
  echo "  PROFILE_LOG_DIR=/path/to/logs $0 -- command [args...]"
  echo "  $0 [--log-dir /path/to/logs] -- command [args...]"
  echo
  echo "Examples:"
  echo "  $0 -- python train.py --config config.yaml"
  echo "  PROFILE_LOG_DIR=/data/logs $0 -- python train.py --config config.yaml"
  echo "  $0 --log-dir /data/logs -- python train.py --config config.yaml"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --log-dir)
      if [[ $# -lt 2 ]]; then
        echo "Error: --log-dir requires a path"
        exit 1
      fi
      BASE_LOG_DIR="$2"
      shift 2
      ;;
    --)
      shift
      break
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      break
      ;;
  esac
done

if [[ $# -eq 0 ]]; then
  usage
  exit 1
fi

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${BASE_LOG_DIR}/profile_logs_${TIMESTAMP}"

mkdir -p "$LOG_DIR"

LOG_GPU_CSV="${LOG_DIR}/gpu_usage.csv"
LOG_GPU_TXT="${LOG_DIR}/gpu_usage.txt"
LOG_TIME="${LOG_DIR}/time_usage.txt"
LOG_STDOUT="${LOG_DIR}/stdout.log"
LOG_STDERR="${LOG_DIR}/stderr.log"
LOG_COMMAND="${LOG_DIR}/command.txt"

printf "%q " "$@" > "$LOG_COMMAND"
echo >> "$LOG_COMMAND"

echo "Log directory: $LOG_DIR"
echo "GPU CSV log:   $LOG_GPU_CSV"
echo "GPU summary:   $LOG_GPU_TXT"
echo "Time log:      $LOG_TIME"
echo "Stdout log:    $LOG_STDOUT"
echo "Stderr log:    $LOG_STDERR"
echo "Command log:   $LOG_COMMAND"
echo

echo "timestamp,gpu_index,gpu_compute_util_percent,gpu_memory_controller_util_percent,memory_used_mb,memory_total_mb,power_watts" > "$LOG_GPU_CSV"

GPU_MONITOR_PID=""

start_gpu_monitor() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    (
      while true; do
        nvidia-smi \
          --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
          --format=csv,noheader,nounits >> "$LOG_GPU_CSV" 2>/dev/null || true
        sleep 1
      done
    ) &
    GPU_MONITOR_PID=$!
  else
    echo "nvidia-smi not found; GPU monitoring disabled" >&2
  fi
}

cleanup() {
  if [[ -n "${GPU_MONITOR_PID:-}" ]]; then
    kill "$GPU_MONITOR_PID" 2>/dev/null || true
    wait "$GPU_MONITOR_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

summarize_gpu_usage() {
  if [[ ! -s "$LOG_GPU_CSV" ]]; then
    echo "GPU CSV log not found or empty; skipping GPU summary" >&2
    return 0
  fi

  awk -F',' '
    function trim(x) {
      gsub(/^[ \t]+|[ \t]+$/, "", x)
      return x
    }

    NR == 1 {
      next
    }

    NF >= 7 {
      gpu_index = trim($2)

      gpu_compute = trim($3) + 0
      gpu_mem_controller = trim($4) + 0
      mem_used = trim($5) + 0
      mem_total = trim($6) + 0
      power = trim($7) + 0

      count[gpu_index]++

      sum_gpu_compute[gpu_index] += gpu_compute
      sum_gpu_mem_controller[gpu_index] += gpu_mem_controller
      sum_mem_used[gpu_index] += mem_used
      sum_power[gpu_index] += power

      if (count[gpu_index] == 1 || gpu_compute > max_gpu_compute[gpu_index]) {
        max_gpu_compute[gpu_index] = gpu_compute
      }

      if (count[gpu_index] == 1 || gpu_mem_controller > max_gpu_mem_controller[gpu_index]) {
        max_gpu_mem_controller[gpu_index] = gpu_mem_controller
      }

      if (count[gpu_index] == 1 || mem_used > max_mem_used[gpu_index]) {
        max_mem_used[gpu_index] = mem_used
      }

      if (count[gpu_index] == 1 || power > max_power[gpu_index]) {
        max_power[gpu_index] = power
      }

      mem_total_seen[gpu_index] = mem_total
    }

    END {
      print "GPU usage summary"
      print "================="
      print ""

      total_samples = 0
      for (gpu_index in count) {
        total_samples += count[gpu_index]
      }

      if (total_samples == 0) {
        print "No GPU samples found."
        exit 0
      }

      for (gpu_index in count) {
        avg_gpu_compute = sum_gpu_compute[gpu_index] / count[gpu_index]
        avg_gpu_mem_controller = sum_gpu_mem_controller[gpu_index] / count[gpu_index]
        avg_mem_used = sum_mem_used[gpu_index] / count[gpu_index]
        avg_power = sum_power[gpu_index] / count[gpu_index]

        mem_total = mem_total_seen[gpu_index]

        if (mem_total > 0) {
          avg_mem_used_percent = 100 * avg_mem_used / mem_total
          max_mem_used_percent = 100 * max_mem_used[gpu_index] / mem_total
        } else {
          avg_mem_used_percent = 0
          max_mem_used_percent = 0
        }

        print "GPU " gpu_index
        print "-----"
        printf "samples: %d\n", count[gpu_index]
        printf "avg_gpu_compute_util_percent: %.2f\n", avg_gpu_compute
        printf "max_gpu_compute_util_percent: %.2f\n", max_gpu_compute[gpu_index]
        printf "avg_gpu_memory_controller_util_percent: %.2f\n", avg_gpu_mem_controller
        printf "max_gpu_memory_controller_util_percent: %.2f\n", max_gpu_mem_controller[gpu_index]
        printf "avg_gpu_memory_used_mb: %.2f\n", avg_mem_used
        printf "max_gpu_memory_used_mb: %.2f\n", max_mem_used[gpu_index]
        printf "gpu_memory_total_mb: %.2f\n", mem_total
        printf "avg_gpu_memory_used_percent: %.2f\n", avg_mem_used_percent
        printf "max_gpu_memory_used_percent: %.2f\n", max_mem_used_percent
        printf "avg_power_watts: %.2f\n", avg_power
        printf "max_power_watts: %.2f\n", max_power[gpu_index]
        print ""
      }
    }
  ' "$LOG_GPU_CSV" > "$LOG_GPU_TXT"
}

start_gpu_monitor

set +e

/usr/bin/time -v -o "$LOG_TIME" "$@" \
  > >(tee "$LOG_STDOUT") \
  2> >(tee "$LOG_STDERR" >&2)

STATUS=$?

set -e

cleanup
trap - EXIT INT TERM

if [[ "$STATUS" -eq 0 ]]; then
  summarize_gpu_usage
  echo
  echo "Command exited successfully."
  echo "GPU summary written to: $LOG_GPU_TXT"
else
  echo
  echo "Command exited with non-zero status: $STATUS"
  echo "GPU summary was not written because the command failed."
fi

echo "Logs saved in: $LOG_DIR"

exit "$STATUS"
