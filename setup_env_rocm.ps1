# Anima-Standalone-Trainer Windows ROCm 10.2 (gfx1201) 一键环境安装脚本
param(
    [switch]$NoPause,
    [string]$RocmArch = $(if ($env:ROCM_ARCH) { $env:ROCM_ARCH } else { "gfx1201" }),
    [string]$IndexUrl = $(if ($env:ROCM_INDEX_URL) { $env:ROCM_INDEX_URL } else { "https://stable.repo.amd.com/rocm/whl-next/" }),
    [string]$TorchVersion = $(if ($env:ROCM_TORCH_VERSION) { $env:ROCM_TORCH_VERSION } else { "2.15.0+rocm10.2.0" }),
    [string]$TorchVisionVersion = $(if ($env:ROCM_TORCHVISION_VERSION) { $env:ROCM_TORCHVISION_VERSION } else { "0.29.2+rocm10.2.0" }),
    [string]$PythonVersion = $(if ($env:ROCM_PYTHON_VERSION) { $env:ROCM_PYTHON_VERSION } else { "3.12" })
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RootDir

# 消除跨盘符硬链接告警，强制使用复制模式
$env:UV_LINK_MODE = "copy"
$env:UV_NATIVE_TLS = "true"

# 自动读取 Windows 系统代理并仅在当前安装进程内临时注入（不修改系统环境变量）
function Enable-SystemProxyForSession {
    $regPath = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Internet Settings"
    $reg = Get-ItemProperty -Path $regPath -ErrorAction SilentlyContinue
    if (-not $reg -or $reg.ProxyEnable -ne 1 -or [string]::IsNullOrWhiteSpace($reg.ProxyServer)) {
        return $null
    }

    $raw = $reg.ProxyServer.Trim()
    $httpProxy = $null
    $httpsProxy = $null

    if ($raw -match "=") {
        # 兼容分协议格式：http=127.0.0.1:10808;https=127.0.0.1:10808;socks=...
        foreach ($pair in ($raw -split ";")) {
            if ($pair -match "^\s*http=(.+)$") { $httpProxy = $Matches[1].Trim() }
            elseif ($pair -match "^\s*https=(.+)$") { $httpsProxy = $Matches[1].Trim() }
            elseif ($pair -match "^\s*socks=(.+)$" -and -not $httpProxy) {
                $socksVal = $Matches[1].Trim()
                if ($socksVal -notmatch "://") { $socksVal = "socks5h://$socksVal" }
                $httpProxy = $socksVal
                $httpsProxy = $socksVal
            }
        }
    } else {
        $httpProxy = $raw
        $httpsProxy = $raw
    }

    if ($httpProxy -and $httpProxy -notmatch "://") { $httpProxy = "http://$httpProxy" }
    if ($httpsProxy -and $httpsProxy -notmatch "://") { $httpsProxy = "http://$httpsProxy" }
    if (-not $httpsProxy) { $httpsProxy = $httpProxy }
    if (-not $httpProxy) { $httpProxy = $httpsProxy }

    if ($httpProxy) {
        $env:HTTP_PROXY = $httpProxy
        $env:http_proxy = $httpProxy
        $env:npm_config_proxy = $httpProxy
    }
    if ($httpsProxy) {
        $env:HTTPS_PROXY = $httpsProxy
        $env:https_proxy = $httpsProxy
        $env:npm_config_https_proxy = $httpsProxy
    }
    return $httpsProxy
}

$activeProxy = Enable-SystemProxyForSession

function Exit-WithPause([int]$Code) {
    if (-not $NoPause) {
        Write-Host ""
        Read-Host "按 Enter 键退出"
    }
    exit $Code
}

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "  Anima Standalone Trainer - Windows ROCm 10.2 ($RocmArch) 安装脚本" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "  目标 PyTorch     : torch[device-$RocmArch]==$TorchVersion"
Write-Host "  目标 TorchVision : torchvision[device-$RocmArch]==$TorchVisionVersion"
Write-Host "  目标 Python 版本 : $PythonVersion"
Write-Host "  ROCm Wheel 源    : $IndexUrl"
if ($activeProxy) {
    Write-Host "  临时系统代理     : $activeProxy" -ForegroundColor Yellow
}
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host ""

# 1. 检查 Node.js（Web UI 必需）
$nodeCmd = Get-Command node -ErrorAction SilentlyContinue
if (-not $nodeCmd) {
    Write-Host "[ERROR] 未检测到 Node.js，请先安装 Node.js: https://nodejs.org/" -ForegroundColor Red
    Exit-WithPause 1
}
$nodeVer = (& node -v 2>&1)
Write-Host "[INFO] 检测到 Node.js $nodeVer"

# 2. 检查 uv（优先使用 uv 创建 Python 3.12 独立虚拟环境并高速安装）
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
$useUv = ($null -ne $uvCmd)
if ($useUv) {
    $uvVer = (& uv --version 2>&1)
    Write-Host "[INFO] 检测到 $uvVer，将使用 uv 创建独立 Python $PythonVersion 虚拟环境"
} else {
    Write-Host "[INFO] 未检测到 uv，将回退至系统 python 创建虚拟环境" -ForegroundColor Yellow
    if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
        Write-Host "[ERROR] 未检测到 Python，请安装 Python 3.11-3.13 或 uv。" -ForegroundColor Red
        Exit-WithPause 1
    }
}

# 3. 创建独立虚拟环境 .\venv
$venvDir = Join-Path $RootDir "venv"
$venvPython = Join-Path $venvDir "Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host ""
    Write-Host "[1/4] 正在创建独立虚拟环境 .\venv (Python $PythonVersion)..." -ForegroundColor Green
    if ($useUv) {
        & uv venv --python $PythonVersion --seed "$venvDir"
    } else {
        & python -m venv "$venvDir"
    }
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $venvPython)) {
        Write-Host "[ERROR] 创建虚拟环境失败。" -ForegroundColor Red
        Exit-WithPause 1
    }
} else {
    Write-Host "[1/4] 检测到已存在虚拟环境 .\venv，跳过创建。" -ForegroundColor Green
}

# 4. 安装 AMD ROCm 10.2 原生 PyTorch 与 TorchVision
$torchSpec = "torch[device-$RocmArch]==$TorchVersion"
$tvSpec = "torchvision[device-$RocmArch]==$TorchVisionVersion"
Write-Host ""
Write-Host "[2/4] 正在从 AMD 官方源安装 ROCm 10.2 PyTorch 与 TorchVision ($RocmArch)..." -ForegroundColor Green
if ($useUv) {
    & uv pip install --python "$venvPython" --extra-index-url "$IndexUrl" --index-strategy unsafe-best-match $torchSpec $tvSpec
} else {
    & "$venvPython" -m pip install --upgrade pip
    & "$venvPython" -m pip install --extra-index-url "$IndexUrl" $torchSpec $tvSpec
}
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] ROCm 10.2 PyTorch 安装失败，请检查网络连接或源地址。" -ForegroundColor Red
    Exit-WithPause 1
}

# 5. 安装训练器其余依赖（同步锁定 ROCm PyTorch/TorchVision 防止被 PyPI 覆盖）
Write-Host ""
Write-Host "[3/4] 正在安装训练器依赖 (requirements_rocm.txt)..." -ForegroundColor Green
$reqFile = Join-Path $RootDir "requirements_rocm.txt"
if ($useUv) {
    & uv pip install --python "$venvPython" --no-upgrade --extra-index-url "$IndexUrl" --index-strategy unsafe-best-match $torchSpec $tvSpec -r "$reqFile"
} else {
    & "$venvPython" -m pip install --extra-index-url "$IndexUrl" $torchSpec $tvSpec -r "$reqFile"
}
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] requirements_rocm.txt 依赖安装失败。" -ForegroundColor Red
    Exit-WithPause 1
}

# 自检 ROCm 运行时、Triton 与显卡识别
Write-Host ""
Write-Host "[自检] 正在核验 ROCm 10.2 运行时与显卡识别..." -ForegroundColor Cyan
$verifyPy = @'
import torch, torchvision, triton
hip = getattr(torch.version, "hip", None)
assert hip, f"PyTorch 非 ROCm 版本: {torch.__version__}"
avail = torch.cuda.is_available()
print("  PyTorch    :", torch.__version__, "| HIP:", hip)
print("  TorchVision:", torchvision.__version__, "| Triton:", getattr(triton, "__version__", "ok"))
if avail:
    props = torch.cuda.get_device_properties(0)
    print("  GPU        :", props.name, "| Arch:", getattr(props, "gcnArchName", "unknown"), "| VRAM:", f"{props.total_memory / 1024**3:.2f} GB")
else:
    print("  GPU        : UNAVAILABLE")
'@
$verifyPy | & "$venvPython" -
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] ROCm PyTorch 自检未通过，请查看上方报错信息。" -ForegroundColor Red
    Exit-WithPause 1
}

# 6. 安装 Web UI 依赖
Write-Host ""
Write-Host "[4/4] 正在安装 Web UI 依赖 (training-ui / npm install)..." -ForegroundColor Green
Push-Location (Join-Path $RootDir "training-ui")
try {
    & npm install
    if ($LASTEXITCODE -ne 0) {
        throw "npm install exited with code $LASTEXITCODE"
    }
} catch {
    Pop-Location
    Write-Host "[ERROR] training-ui npm install 失败: $_" -ForegroundColor Red
    Exit-WithPause 1
}
Pop-Location

Write-Host ""
Write-Host "======================================================================" -ForegroundColor Green
Write-Host "  ROCm 10.2 ($RocmArch) 环境与 Web UI 安装完成！" -ForegroundColor Green
Write-Host "  启动 Web UI 请运行: training-ui\start_training_ui_anima.bat" -ForegroundColor Green
Write-Host "======================================================================" -ForegroundColor Green
Exit-WithPause 0
