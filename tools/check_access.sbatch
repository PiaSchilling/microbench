#!/bin/bash
# check_access.sbatch - which ways to clock control and per-domain energy work on this node?
#
# Read-only: changes nothing (no `amd-smi set`, no modprobe, no sudo with a real command).
# Every check prints a header, the command and its output, so the log can be sent to the admins.
#
# Use:   sbatch tools/check_access.sbatch        (adjust partition below if needed)
# Log:   check_access_<jobid>.log
#
#SBATCH --job-name=check_access
#SBATCH --nodelist=gpu401
#SBATCH --nodes=1
#SBATCH --time=00:10:00
#SBATCH --output=check_access_%j.log
##SBATCH --partition=CHANGE_ME          # remove the extra '#' and set the partition if one is required

run() {                       # run one check: header, command, output (stdout + stderr), exit code
    echo
    echo "----- $1"
    shift
    echo "\$ $*"
    timeout 20 bash -c "$*" 2>&1
    echo "[exit $?]"
}

echo "===== check_access on $(hostname) at $(date -Is), job ${SLURM_JOB_ID:-none}"

echo; echo "===== 1. System and user"
run "kernel" "uname -r"
run "CPU model" "grep -m1 'model name' /proc/cpuinfo"
run "user and groups in this Slurm session" "id"
run "groups of the user in the system database" "getent group wheel; id \$(whoami)"
run "NoNewPrivs (0 = setuid/sudo possible)" "grep NoNewPrivs /proc/self/status"

echo; echo "===== 2. sudo (only lists rights, runs nothing)"
run "sudo rights without password" "sudo -n -l"

echo; echo "===== 3. HSMP driver (per-domain energy XCD/AID/HBM/CCD)"
run "module available" "modinfo -F filename amd_hsmp; modinfo -F filename hsmp_acpi; modinfo -F filename hsmp_common"
run "module loaded" "lsmod | grep -i hsmp || echo 'not loaded'"
run "device file" "ls -l /dev/hsmp* 2>&1"
run "sysfs (platform devices)" "ls -d /sys/devices/platform/*hsmp* /sys/bus/platform/drivers/*hsmp* 2>&1"
run "sysfs metrics table (protocol 6)" "for f in \$(find /sys/devices/platform -maxdepth 3 -name 'metrics_bin' 2>/dev/null); do ls -l \$f; head -c 16 \$f | od -An -tx1; done; echo done"
run "kernel log about hsmp" "dmesg 2>&1 | grep -i hsmp | tail -5"

echo; echo "===== 4. Other energy sources"
run "hwmon sensors (amd_energy, k10temp, amdgpu ...)" "for h in /sys/class/hwmon/hwmon*; do echo \"\$h: \$(cat \$h/name 2>/dev/null)\"; ls \$h | grep -E 'energy|power' | head -5; done"
run "amd_energy module" "modinfo -F filename amd_energy; lsmod | grep -i amd_energy || echo 'not loaded'"
run "powercap / RAPL" "ls /sys/class/powercap/ 2>&1"
run "gpu_metrics in sysfs (used by amd-smi)" "ls -l /sys/class/drm/card*/device/gpu_metrics 2>&1"

echo; echo "===== 5. amd-smi (read-only commands)"
run "amd-smi path and version" "which amd-smi; amd-smi version"
run "amd-smi CPU part (uses E-SMI/HSMP)" "amd-smi static --cpu 2>&1 | head -40"
run "amd-smi CPU metrics" "amd-smi metric --cpu 2>&1 | head -60"
run "amd-smi GPU energy and power" "amd-smi metric -g 0 --energy --power 2>&1 | head -30"
run "amd-smi GPU clocks" "amd-smi metric -g 0 --clock 2>&1 | head -40"
run "amd-smi current perf level" "amd-smi static -g 0 2>&1 | grep -i -A2 perf | head -10; amd-smi metric -g 0 2>&1 | grep -i perf | head -5"
run "amd-smi set: options (help only, sets nothing)" "amd-smi set --help 2>&1 | head -60"

echo; echo "===== 6. E-SMI tool (if installed)"
run "e_smi_tool" "which e_smi_tool esmi_tool 2>&1; ls /opt/e-sms/e_smi/bin 2>&1"
run "e_smi_tool metrics table" "for t in e_smi_tool /opt/e-sms/e_smi/bin/e_smi_tool; do command -v \$t >/dev/null && \$t --showmetrictable 2>&1 | head -40; done; echo done"

echo; echo "===== done at $(date -Is)"
