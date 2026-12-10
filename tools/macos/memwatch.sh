#!/bin/bash
# mac: records where the Mac's memory goes while the game runs, every 10 s, so
# a session that ends in swap shows which part grew. Measures only, changes nothing.
#   tools/macos/memwatch.sh [log file]      (default: memwatch-<time>.csv in the checkout's bench-logs folder; Ctrl-C stops)
# Columns, in GiB: the game process's resident memory (victory.exe, Wine's own
# processes together), Metal's compiler services, the GPU driver's in-use
# memory, wired, compressed, free, swap used; then the kernel's pressure level
# (1 normal, 2 warning, 4 critical).
set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
out="${1:-$REPO/bench-logs/memwatch-$(date +%H%M%S).csv}"
mkdir -p "$(dirname "$out")"
page=$(sysctl -n hw.pagesize)
gib() { awk -v b="$1" 'BEGIN{printf "%.2f", b/1073741824}'; }
# Resident bytes (ps RSS; pages compressed or swapped out are not in it) of the processes whose command matches $1.
mem_of() {
    local pids
    pids=$(pgrep -d, -f "$1" 2>/dev/null) || { echo 0; return; }
    ps -o rss= -p "$pids" | awk '{ s += $1 * 1024 } END { printf "%.0f", s }'
}
echo "time,victory_gib,wine_gib,mtlcompiler_gib,gpu_in_use_gib,wired_gib,compressed_gib,free_gib,swap_used_gib,pressure" | tee "$out"
while :; do
    vm=$(vm_stat)
    pg() { echo "$vm" | awk -v k="$1" -F: '$1==k {gsub(/[ .]/,"",$2); print $2}'; }
    wired=$(( $(pg "Pages wired down") * page ))
    comp=$(( $(pg "Pages occupied by compressor") * page ))
    free=$(( ($(pg "Pages free") + $(pg "Pages speculative")) * page ))
    swap=$(sysctl -n vm.swapusage | awk '{for(i=1;i<=NF;i++) if($i=="used") {v=$(i+2); u=substr(v,length(v)); n=substr(v,1,length(v)-1); printf "%.0f", n*(u=="G"?1073741824:u=="M"?1048576:1024)}}')
    gpu=$(ioreg -r -d 1 -c AGXAccelerator -w0 | grep -o '"In use system memory"=[0-9]*' | head -1 | cut -d= -f2)
    line="$(date +%H:%M:%S),$(gib "$(mem_of 'victory\.exe')"),$(gib "$(mem_of 'wineserver|winedevice|services\.exe|explorer\.exe|plugplay|rpcss')"),$(gib "$(mem_of MTLCompilerService)"),$(gib "${gpu:-0}"),$(gib $wired),$(gib $comp),$(gib $free),$(gib "${swap:-0}"),$(sysctl -n kern.memorystatus_vm_pressure_level)"
    echo "$line" | tee -a "$out"
    sleep 10
done
