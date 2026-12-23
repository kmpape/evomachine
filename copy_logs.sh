#!/usr/bin/env bash
# Copy one user's evomachine logs to their folder on shared storage.
#
# Usage: ./copy_logs.sh TAG [--dry-run]
#
# A run belongs to TAG when any of its log files (the run's evom_<start>.log and its
# rotated copies .log.1 ... .log.20) contains "strategy_<TAG>_": the logger name of a
# strategy file named strategies/strategy_<TAG>_*.py. The GUI/server log that starts
# within a few seconds of a matched run is copied with it.
#
# Logs are COPIED, never moved or changed, so this is safe while an experiment runs.
# Repeating it only sends new or changed files. Runs without a tagged strategy (plain
# GUI or AutoStrat sessions) cannot be attributed and are skipped.
set -euo pipefail

# Strategy tag -> folder under /mnt/shared_storage/data/. Add yours here.
declare -A user_dirs=(
    [VTF]=Vicen
)
SIBLING_WINDOW_S=15

usage() {
    echo "Usage: $0 TAG [--dry-run]" >&2
    echo "Known tags (case-sensitive): ${!user_dirs[*]}" >&2
    exit 1
}

[[ $# -ge 1 && $# -le 2 ]] || usage
tag=$1
dry_run=()
if [[ $# -eq 2 ]]; then
    [[ $2 == --dry-run ]] || usage
    dry_run=(--dry-run)
fi
[[ -n ${user_dirs[$tag]:-} ]] || { echo "Error: unknown tag \"$tag\"." >&2; usage; }

log_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/logs"
dest="/mnt/shared_storage/data/${user_dirs[$tag]}/Microscopy_data/logs/"

# Seconds since epoch from evom_YYYY-mm-dd_HH-MM-SS-ffffff+0000.log
start_seconds() {
    local name=${1#evom_}
    local day=${name:0:10} hms=${name:11:8}
    date -u -d "$day ${hms//-/:}" +%s
}

shopt -s nullglob
matched_starts=()
selected=()
others=()
for base in "$log_dir"/evom_*.log; do
    run=("$base" "$base".[0-9]*)
    if grep -qF "strategy_${tag}_" "${run[@]}"; then
        selected+=("${run[@]}")
        matched_starts+=("$(start_seconds "$(basename "$base")")")
    else
        others+=("$base")
    fi
done

for base in "${others[@]}"; do
    t=$(start_seconds "$(basename "$base")")
    for m in "${matched_starts[@]}"; do
        if (( t >= m - SIBLING_WINDOW_S && t <= m + SIBLING_WINDOW_S )); then
            selected+=("$base" "$base".[0-9]*)
            break
        fi
    done
done

if [[ ${#selected[@]} -eq 0 ]]; then
    echo "No logs found for tag $tag in $log_dir."
    exit 0
fi

echo "Copying ${#selected[@]} files from ${#matched_starts[@]} runs to $dest"
printf '%s\n' "${selected[@]##*/}" | sort -u \
    | rclone copy -P "${dry_run[@]}" --files-from - "$log_dir" "$dest"
