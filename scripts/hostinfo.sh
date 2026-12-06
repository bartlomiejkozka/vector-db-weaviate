# Host facts logged with every result (cpu, OS, RAM). Sourced by scripts/run_all.sh and ./wvb.
# Values already in the environment (or in .env passed by compose) are kept.
_wvb_cpu_model() {
    if [ -r /proc/cpuinfo ] && grep -q 'model name' /proc/cpuinfo; then
        grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs
    else
        sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m
    fi
}
_wvb_ram_gb() {
    if [ -r /proc/meminfo ]; then
        awk '/MemTotal/{printf "%d", $2/1048576}' /proc/meminfo
    else
        echo $(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 ))
    fi
}
export HOST_CPU_MODEL="${HOST_CPU_MODEL:-$(_wvb_cpu_model)}"
export HOST_OS="${HOST_OS:-$(uname -sr)}"
export HOST_RAM_GB="${HOST_RAM_GB:-$(_wvb_ram_gb)}"
