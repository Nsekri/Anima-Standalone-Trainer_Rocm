const { spawn } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');
const TOML = require('@iarna/toml');
const WebSocket = require('ws');

const isWindows = process.platform === 'win32';
const isWSL = process.platform === 'linux' && !!process.env.WSL_DISTRO_NAME;
const HW_MONITOR_INTERVAL_MS = 1000;
const ROOT_DIR = path.join(__dirname, '..', '..');
const GLOBAL_CONFIG_PATH = path.join(__dirname, '..', 'global_config.toml');
const AMD_STATS_SCRIPT = path.join(__dirname, 'amd_gpu_stats.py');

let prevCpuInfo = null;

function getCpuUsagePct() {
    const cpus = os.cpus();
    if (!prevCpuInfo) {
        prevCpuInfo = cpus;
        return 0;
    }
    let totalDelta = 0, idleDelta = 0;
    cpus.forEach((cpu, i) => {
        const prev = prevCpuInfo[i];
        if (!prev) return;
        const prevTotal = Object.values(prev.times).reduce((a, b) => a + b, 0);
        const currTotal = Object.values(cpu.times).reduce((a, b) => a + b, 0);
        totalDelta += currTotal - prevTotal;
        idleDelta += cpu.times.idle - prev.times.idle;
    });
    prevCpuInfo = cpus;
    if (totalDelta === 0) return 0;
    return Math.round((1 - idleDelta / totalDelta) * 100);
}

function terminateChildProcess(child, { force = false } = {}) {
    if (!child || child.pid == null) return;

    if (isWindows) {
        const args = ['/PID', String(child.pid), '/T'];
        if (force) args.splice(2, 0, '/F');
        const killer = spawn('taskkill', args, { stdio: 'ignore', windowsHide: true });
        killer.on('error', () => { });
        return;
    }

    const signal = force ? 'SIGKILL' : 'SIGTERM';
    try {
        process.kill(child.pid, signal);
    } catch (_) {
        try { process.kill(-child.pid, signal); } catch (__) { }
    }
}

// 解析用于运行轻量 AMD ADL2 采集脚本的 Python 解释器（标准库 ctypes，不依赖 torch）
function resolvePythonForMonitor() {
    let venvPath = path.join(ROOT_DIR, 'venv');
    if (fs.existsSync(GLOBAL_CONFIG_PATH)) {
        try {
            const cfg = TOML.parse(fs.readFileSync(GLOBAL_CONFIG_PATH, 'utf8'));
            if (cfg.venv_path && cfg.venv_path.trim()) {
                venvPath = cfg.venv_path.trim();
            }
        } catch (_) { }
    }
    if (isWindows) {
        const venvPy = path.join(venvPath, 'Scripts', 'python.exe');
        if (fs.existsSync(venvPy)) return venvPy;
        const portablePy = path.join(venvPath, 'python.exe');
        if (fs.existsSync(portablePy)) return portablePy;
        return 'python';
    }
    const venvPy = path.join(venvPath, 'bin', 'python');
    return fs.existsSync(venvPy) ? venvPy : 'python3';
}

function runSingleFlightProbe(state, spawnChild, timeoutMs, parseResult) {
    if (state.pending) return Promise.resolve(null);
    state.pending = true;

    return new Promise((resolve) => {
        const child = spawnChild();
        let stdout = '';
        let settled = false;
        let timedOut = false;
        let forceKillTimer = null;

        const finish = (value) => {
            if (settled) return;
            settled = true;
            state.pending = false;
            clearTimeout(timeout);
            if (forceKillTimer) clearTimeout(forceKillTimer);
            resolve(value);
        };

        const timeout = setTimeout(() => {
            timedOut = true;
            terminateChildProcess(child);
            forceKillTimer = setTimeout(() => terminateChildProcess(child, { force: true }), 1500);
        }, timeoutMs);

        child.stdout.on('data', (data) => {
            stdout += data;
        });

        child.on('close', (code) => {
            if (timedOut || code !== 0) {
                finish(null);
                return;
            }
            try {
                finish(parseResult(stdout));
            } catch (_) {
                finish(null);
            }
        });

        child.on('error', () => {
            finish(null);
        });
    });
}

const cpuTempProbeState = { pending: false };
const gpuStatsProbeState = { pending: false };

// GPU 后端模式：auto -> nvidia | amd_adl2 | rocm_smi | none
let gpuBackend = 'auto';
let gpuSmiBinary = 'nvidia-smi';
let amdMonitorProc = null;
let latestAmdGpus = null;
let amdRestartBackoffMs = 2000;

function startAmdAdl2Stream() {
    if (!isWindows || amdMonitorProc || !fs.existsSync(AMD_STATS_SCRIPT)) return;
    const pyCmd = resolvePythonForMonitor();
    let buffer = '';
    const proc = spawn(pyCmd, ['-u', AMD_STATS_SCRIPT, '--stream', '--interval', '1.0'], {
        windowsHide: true,
        stdio: ['ignore', 'pipe', 'pipe']
    });
    amdMonitorProc = proc;

    proc.stdout.on('data', (chunk) => {
        buffer += chunk.toString();
        const lines = buffer.split('\n');
        buffer = lines.pop();
        for (const line of lines) {
            const trimmed = line.trim();
            if (!trimmed) continue;
            try {
                const parsed = JSON.parse(trimmed);
                if (Array.isArray(parsed)) {
                    latestAmdGpus = parsed;
                    amdRestartBackoffMs = 2000;
                }
            } catch (_) { }
        }
    });

    proc.on('close', () => {
        if (amdMonitorProc === proc) {
            amdMonitorProc = null;
        }
        // 若仍在 AMD 监控模式下意外退出，做退避重启
        if (gpuBackend === 'amd_adl2') {
            setTimeout(() => {
                if (gpuBackend === 'amd_adl2' && !amdMonitorProc) {
                    startAmdAdl2Stream();
                }
            }, amdRestartBackoffMs);
            amdRestartBackoffMs = Math.min(amdRestartBackoffMs * 2, 15000);
        }
    });

    proc.on('error', () => {
        if (amdMonitorProc === proc) {
            amdMonitorProc = null;
        }
    });
}

function stopAmdAdl2Stream() {
    if (amdMonitorProc) {
        const p = amdMonitorProc;
        amdMonitorProc = null;
        terminateChildProcess(p, { force: true });
    }
}

for (const sig of ['exit', 'SIGINT', 'SIGTERM']) {
    process.on(sig, () => {
        stopAmdAdl2Stream();
    });
}

function probeGpuBackend() {
    const smiCandidate = isWSL ? 'nvidia-smi.exe' : 'nvidia-smi';
    const probe = spawn(smiCandidate, ['--query-gpu=index', '--format=csv,noheader'], { windowsHide: true });
    let stdout = '';
    let settled = false;
    const finishNvidia = (ok) => {
        if (settled) return;
        settled = true;
        clearTimeout(timeout);
        if (ok) {
            gpuSmiBinary = smiCandidate;
            gpuBackend = 'nvidia';
            console.log(`[hardware] GPU monitor backend: ${gpuSmiBinary}`);
            return;
        }
        // NVIDIA 不可用时，Windows 优先切换原生 AMD ADL2 常驻采集，Linux 尝试 rocm-smi
        if (isWindows && fs.existsSync(AMD_STATS_SCRIPT)) {
            gpuBackend = 'amd_adl2';
            console.log('[hardware] GPU monitor backend: AMD ADL2 (atiadlxx.dll)');
            startAmdAdl2Stream();
        } else if (!isWindows) {
            const rocmProbe = spawn('rocm-smi', ['--showproductname', '--json'], { windowsHide: true });
            rocmProbe.on('close', (rc) => {
                gpuBackend = rc === 0 ? 'rocm_smi' : 'none';
                console.log(`[hardware] GPU monitor backend: ${gpuBackend}`);
            });
            rocmProbe.on('error', () => {
                gpuBackend = 'none';
            });
        } else {
            gpuBackend = 'none';
        }
    };

    const timeout = setTimeout(() => {
        terminateChildProcess(probe, { force: true });
        finishNvidia(false);
    }, 3000);

    probe.stdout.on('data', (d) => { stdout += d; });
    probe.on('close', (code) => finishNvidia(code === 0 && stdout.trim().length > 0));
    probe.on('error', () => finishNvidia(false));
}

function getCpuTemp() {
    return runSingleFlightProbe(
        cpuTempProbeState,
        () => {
            if (isWindows) {
                return spawn('powershell', [
                    '-NoProfile', '-NonInteractive', '-Command',
                    'Get-WmiObject -Namespace root/wmi -Class MSAcpi_ThermalZoneTemperature | Select-Object -ExpandProperty CurrentTemperature'
                ], { windowsHide: true });
            }

            return spawn('bash', ['-c',
                'paste -sd+ /sys/class/thermal/thermal_zone*/temp 2>/dev/null | bc'
            ], { windowsHide: true });
        },
        4000,
        (stdout) => {
            if (!stdout.trim()) return null;

            if (isWindows) {
                const vals = stdout.trim().split('\n')
                    .map(l => parseFloat(l.trim()))
                    .filter(v => !isNaN(v) && v > 0);
                if (!vals.length) return null;
                return Math.round(vals.reduce((a, b) => a + b, 0) / vals.length / 10 - 273.15);
            }

            const val = parseFloat(stdout.trim());
            return isNaN(val) ? null : Math.round(val / 1000);
        }
    );
}

function getNvidiaGpuStats() {
    return runSingleFlightProbe(
        gpuStatsProbeState,
        () => spawn(gpuSmiBinary, [
            '--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit',
            '--format=csv,noheader,nounits'
        ], { windowsHide: true }),
        3000,
        (stdout) => {
            if (!stdout.trim()) return null;

            return stdout.trim().split('\n').map(line => {
                const parts = line.split(',').map(s => s.trim());
                return {
                    index: parseInt(parts[0]),
                    name: parts[1],
                    util: parseInt(parts[2]) || 0,
                    memUsed: parseInt(parts[3]) || 0,
                    memTotal: parseInt(parts[4]) || 0,
                    temp: parseInt(parts[5]) || 0,
                    powerDraw: Math.round(parseFloat(parts[6])) || 0,
                    powerLimit: Math.round(parseFloat(parts[7])) || 0
                };
            });
        }
    );
}

function getRocmSmiGpuStats() {
    return runSingleFlightProbe(
        gpuStatsProbeState,
        () => spawn('rocm-smi', ['--showuse', '--showmeminfo', 'vram', '--showtemp', '--showpower', '--showproductname', '--json'], { windowsHide: true }),
        3000,
        (stdout) => {
            const parsed = JSON.parse(stdout);
            return Object.keys(parsed).sort().map((key, idx) => {
                const card = parsed[key] || {};
                const totalBytes = parseInt(card['VRAM Total Memory (B)'] || 0);
                const usedBytes = parseInt(card['VRAM Total Used Memory (B)'] || 0);
                const tempRaw = parseFloat(card['Temperature (Sensor edge) (C)'] || card['Temperature (Sensor junction) (C)'] || 0);
                const powerRaw = parseFloat(card['Average Graphics Package Power (W)'] || card['Current Socket Graphics Package Power (W)'] || 0);
                return {
                    index: idx,
                    name: card['Card series'] || card['Card model'] || `AMD GPU ${idx}`,
                    util: parseInt(card['GPU use (%)'] || 0) || 0,
                    memUsed: Math.round(usedBytes / (1024 * 1024)),
                    memTotal: Math.round(totalBytes / (1024 * 1024)),
                    temp: Math.round(tempRaw) || 0,
                    powerDraw: Math.round(powerRaw) || 0,
                    powerLimit: 0
                };
            });
        }
    );
}

async function getGpuStats() {
    if (gpuBackend === 'nvidia') {
        return getNvidiaGpuStats();
    }
    if (gpuBackend === 'amd_adl2') {
        if (!amdMonitorProc) startAmdAdl2Stream();
        // 返回浅拷贝，避免外层附加 activity 字段污染缓存对象
        return Array.isArray(latestAmdGpus) ? latestAmdGpus.map(g => ({ ...g })) : [];
    }
    if (gpuBackend === 'rocm_smi') {
        return getRocmSmiGpuStats();
    }
    return [];
}

// wss       - WebSocket.Server instance
// getActiveGpus - () => { [gpuIndex]: 'training'|'sampling' }
function startHardwareMonitor(wss, getActiveGpus) {
    probeGpuBackend();
    setInterval(async () => {
        if (wss.clients.size === 0) return;

        const cpuPct = getCpuUsagePct();
        const totalMem = os.totalmem();
        const freeMem = os.freemem();
        const [rawGpus, cpuTemp] = await Promise.all([getGpuStats(), getCpuTemp()]);

        const gpus = Array.isArray(rawGpus) ? rawGpus : [];
        const activeGpus = getActiveGpus();
        gpus.forEach(gpu => {
            gpu.activity = activeGpus[String(gpu.index)] || null;
        });

        const payload = JSON.stringify({
            type: 'hw_stats',
            data: {
                cpu: cpuPct,
                cpuTemp,
                ram: { total: totalMem, used: totalMem - freeMem },
                gpus
            }
        });

        wss.clients.forEach(client => {
            if (client.readyState === WebSocket.OPEN) {
                client.send(payload);
            }
        });
    }, HW_MONITOR_INTERVAL_MS);
}

module.exports = { startHardwareMonitor };
