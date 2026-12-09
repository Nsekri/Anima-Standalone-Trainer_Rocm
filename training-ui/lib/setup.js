const { execFileSync, execSync } = require('child_process');
const fs = require('fs');
const path = require('path');
const TOML = require('@iarna/toml');

const ROOT_DIR = path.join(__dirname, '..', '..');
const GLOBAL_CONFIG_PATH = path.join(__dirname, '..', 'global_config.toml');

function execWindowsPowerShellSync(script, options = {}) {
    return execFileSync('powershell', ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command', script], {
        ...options,
        stdio: options.stdio ?? 'pipe',
        windowsHide: options.windowsHide ?? true
    });
}

// 从 global_config.toml 或默认目录解析 Python 路径，同时兼容标准 venv 与便携 Python 目录
function getPythonCmd() {
    let venvPath = path.join(ROOT_DIR, 'venv');
    if (fs.existsSync(GLOBAL_CONFIG_PATH)) {
        try {
            const cfg = TOML.parse(fs.readFileSync(GLOBAL_CONFIG_PATH, 'utf8'));
            if (cfg.venv_path && cfg.venv_path.trim()) {
                venvPath = cfg.venv_path.trim();
            }
        } catch (_) {
            // 配置解析失败时回退到默认 venv 路径
        }
    }
    if (process.platform === 'win32') {
        const venvPy = path.join(venvPath, 'Scripts', 'python.exe');
        if (fs.existsSync(venvPy)) return venvPy;
        const portablePy = path.join(venvPath, 'python.exe');
        if (fs.existsSync(portablePy)) return portablePy;
        return 'python';
    } else {
        const venvPy = path.join(venvPath, 'bin', 'python');
        if (fs.existsSync(venvPy)) return venvPy;
        const portablePy = path.join(venvPath, 'python');
        if (fs.existsSync(portablePy)) return portablePy;
        return 'python3';
    }
}

// 检测目标 Python 环境是否运行在 AMD ROCm 上，避免强装 NVIDIA 专属包
function isRocmPython(pythonCmd) {
    try {
        const snippet = "import torch, sys; sys.exit(0 if getattr(torch.version, 'hip', None) else 1)";
        if (process.platform === 'win32') {
            execFileSync(pythonCmd, ['-c', snippet], { stdio: 'pipe', windowsHide: true });
        } else {
            execFileSync(pythonCmd, ['-c', snippet], { stdio: 'pipe' });
        }
        return true;
    } catch {
        return false;
    }
}

function canImport(pythonCmd, moduleName) {
    try {
        if (process.platform === 'win32') {
            execWindowsPowerShellSync(`& "${pythonCmd}" -c 'import ${moduleName}'`, { stdio: 'pipe' });
        } else {
            execSync(`"${pythonCmd}" -c "import ${moduleName}"`, { stdio: 'pipe' });
        }
        return true;
    } catch {
        return false;
    }
}

function pipInstall(pythonCmd, pkgPath) {
    if (process.platform === 'win32') {
        execWindowsPowerShellSync(`& "${pythonCmd}" -m pip install --no-deps -e "${pkgPath}"`, { stdio: 'pipe' });
    } else {
        execSync(`"${pythonCmd}" -m pip install --no-deps -e '${pkgPath}'`, { stdio: 'pipe' });
    }
}

function ensurePackage(pkgPath, moduleName, { label, unavailableMsg, fixHint }) {
    if (!fs.existsSync(pkgPath)) return;
    const pythonCmd = getPythonCmd();
    if (canImport(pythonCmd, moduleName)) {
        console.log(`[setup] ${label} verified.`);
        return;
    }
    console.log(`[setup] Installing ${label}...`);
    try {
        pipInstall(pythonCmd, pkgPath);
        console.log(`[setup] ${label} installed.\n`);
    } catch {
        console.warn(`[setup] Could not install ${label}. ${unavailableMsg}`);
        if (fixHint) console.warn(`[setup] To fix manually, run: ${fixHint}\n`);
    }
}

function ensureCudaDirectBackend() {
    if (process.platform !== 'win32') return;
    const pythonCmd = getPythonCmd();
    // AMD ROCm 环境不使用 NVIDIA CUDA IPC 扩展，直接跳过
    if (isRocmPython(pythonCmd)) {
        console.log('[setup] AMD ROCm environment detected, skipping cuda_direct_backend.');
        return;
    }
    ensurePackage(
        path.join(ROOT_DIR, 'cuda_direct_pkg'),
        'cuda_direct_backend',
        {
            label: 'cuda_direct_backend',
            unavailableMsg: 'Multi-GPU cuda_direct will be unavailable.',
            fixHint: null,
        }
    );
}

function ensureWdParallel() {
    const pkgPath = path.join(ROOT_DIR, 'wd_parallel_pkg');
    ensurePackage(
        pkgPath,
        'wd_parallel',
        {
            label: 'wd_parallel',
            unavailableMsg: 'TP/SP training may be unavailable.',
            fixHint: `pip install -e "${pkgPath}"`,
        }
    );
}

function runSetup() {
    ensureCudaDirectBackend();
    ensureWdParallel();
}

module.exports = { runSetup };
