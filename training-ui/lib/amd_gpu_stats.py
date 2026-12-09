# Windows AMD GPU 实时硬件监控采集脚本（基于系统原生 atiadlxx.dll / ADL2）
# 零 PyTorch 依赖、零显存占用，供 training-ui/lib/hardware.js 与 server.js 调用。

import argparse
import ctypes
from ctypes import CFUNCTYPE, POINTER, Structure, byref, c_char, c_int, c_longlong, c_void_p
import json
import sys
import time
from typing import Dict, List, Optional

# AMD 厂商 PCI Vendor ID（十进制 1002，注意 ADL2 中 iVendorID 固定返回 1002）
_AMD_VENDOR_IDS = {1002, 0x1002}

# ADL2 PMLog 传感器 ID（源自 AMD 官方 adl_defines.h 的 ADL_PMLOG_SENSORS 枚举，兼容 RDNA 2/3/4）
_PMLOG_TEMP_EDGE = 8           # ADL_PMLOG_TEMPERATURE_EDGE
_PMLOG_SOC_POWER = 17          # ADL_PMLOG_SOC_POWER
_PMLOG_ACTIVITY_GFX = 19       # ADL_PMLOG_INFO_ACTIVITY_GFX
_PMLOG_ASIC_POWER = 23         # ADL_PMLOG_ASIC_POWER
_PMLOG_TEMP_HOTSPOT = 27       # ADL_PMLOG_TEMPERATURE_HOTSPOT
_PMLOG_GFX_POWER = 30          # ADL_PMLOG_GFX_POWER
_PMLOG_BOARD_POWER = 73        # ADL_PMLOG_BOARD_POWER (TBP 整板功耗，单位 W)
_PMLOG_MAX_SENSORS = 256


class _AdapterInfo(Structure):
    _fields_ = [
        ("iSize", c_int),
        ("iAdapterIndex", c_int),
        ("strUDID", c_char * 256),
        ("iBusNumber", c_int),
        ("iDeviceNumber", c_int),
        ("iFunctionNumber", c_int),
        ("iVendorID", c_int),
        ("strAdapterName", c_char * 256),
        ("strDisplayName", c_char * 256),
        ("iPresent", c_int),
        ("iExist", c_int),
        ("strDriverPath", c_char * 256),
        ("strDriverPathExt", c_char * 256),
        ("strPNPString", c_char * 256),
        ("iOSDisplayIndex", c_int),
    ]


class _ADLMemoryInfoX4(Structure):
    _fields_ = [
        ("iMemorySize", c_longlong),
        ("strMemoryType", c_char * 256),
        ("iMemoryBandwidth", c_longlong),
        ("iHyperMemorySize", c_longlong),
        ("iInvisibleMemorySize", c_longlong),
        ("iVisibleMemorySize", c_longlong),
        ("iVramVendorRevId", c_longlong),
        ("iMemoryBandwidthX2", c_longlong),
        ("iMemoryBitRateX2", c_longlong),
    ]


class _ADLSingleSensorData(Structure):
    _fields_ = [("supported", c_int), ("value", c_int)]


class _ADLPMLogDataOutput(Structure):
    _fields_ = [("size", c_int), ("sensors", _ADLSingleSensorData * _PMLOG_MAX_SENSORS)]


class _ADLODNPowerLimitSetting(Structure):
    _fields_ = [
        ("iMode", c_int),
        ("iTDPLimit", c_int),
        ("iMaxOperatingTemperature", c_int),
    ]


_ALLOC_CB_TYPE = CFUNCTYPE(c_void_p, c_int)


class ADL2Monitor:
    """封装 Windows atiadlxx.dll (ADL2) 上下文，按物理 BDF 去重采集 AMD 显卡状态。"""

    def __init__(self) -> None:
        self._adl = ctypes.WinDLL("atiadlxx.dll")
        # 保存回调函数与分配缓冲区引用，防止被 Python GC 回收导致野指针
        self._alloc_buffers: List[ctypes.Array] = []

        def _py_malloc(size: int) -> int:
            buf = ctypes.create_string_buffer(max(1, int(size)))
            self._alloc_buffers.append(buf)
            return ctypes.addressof(buf)

        self._alloc_cb = _ALLOC_CB_TYPE(_py_malloc)
        self._ctx = c_void_p()

        self._adl.ADL2_Main_Control_Create.argtypes = [_ALLOC_CB_TYPE, c_int, POINTER(c_void_p)]
        self._adl.ADL2_Main_Control_Create.restype = c_int
        rc = self._adl.ADL2_Main_Control_Create(self._alloc_cb, 1, byref(self._ctx))
        if rc != 0:
            raise RuntimeError(f"ADL2_Main_Control_Create failed with rc={rc}")

        self._has_mem_x4 = hasattr(self._adl, "ADL2_Adapter_MemoryInfoX4_Get")
        self._has_vram_usage = hasattr(self._adl, "ADL2_Adapter_DedicatedVRAMUsage_Get")
        self._has_pmlog = hasattr(self._adl, "ADL2_New_QueryPMLogData_Get")
        self._has_odn_power = hasattr(self._adl, "ADL2_OverdriveN_PowerLimit_Get")

        if self._has_pmlog:
            self._adl.ADL2_New_QueryPMLogData_Get.argtypes = [c_void_p, c_int, POINTER(_ADLPMLogDataOutput)]
            self._adl.ADL2_New_QueryPMLogData_Get.restype = c_int

        self._adapters = self._discover_physical_adapters()

    def _discover_physical_adapters(self) -> List[Dict[str, object]]:
        num = c_int(0)
        rc = self._adl.ADL2_Adapter_NumberOfAdapters_Get(self._ctx, byref(num))
        if rc != 0 or num.value <= 0:
            return []

        infos = (_AdapterInfo * num.value)()
        rc = self._adl.ADL2_Adapter_AdapterInfo_Get(self._ctx, infos, ctypes.sizeof(infos))
        if rc != 0:
            return []

        physical: List[Dict[str, object]] = []
        seen_bdf = set()
        for i in range(num.value):
            inf = infos[i]
            if inf.iVendorID not in _AMD_VENDOR_IDS:
                continue
            bdf = (inf.iBusNumber, inf.iDeviceNumber, inf.iFunctionNumber)
            if bdf in seen_bdf:
                continue
            seen_bdf.add(bdf)

            name = inf.strAdapterName.decode("utf-8", errors="ignore").strip() or f"AMD GPU {len(physical)}"
            total_mb = 0
            if self._has_mem_x4:
                mem = _ADLMemoryInfoX4()
                if self._adl.ADL2_Adapter_MemoryInfoX4_Get(self._ctx, inf.iAdapterIndex, byref(mem)) == 0:
                    total_mb = max(0, int(mem.iMemorySize // (1024 * 1024)))

            physical.append(
                {
                    "gpu_index": len(physical),
                    "adapter_index": int(inf.iAdapterIndex),
                    "name": name,
                    "mem_total_mb": total_mb,
                }
            )
        return physical

    def poll(self) -> List[Dict[str, object]]:
        """采集所有物理 AMD GPU 的实时利用率、显存、温度与功耗。"""
        results: List[Dict[str, object]] = []
        for gpu in self._adapters:
            idx = int(gpu["adapter_index"])
            mem_used = 0
            if self._has_vram_usage:
                vram_val = c_int(0)
                if self._adl.ADL2_Adapter_DedicatedVRAMUsage_Get(self._ctx, idx, byref(vram_val)) == 0:
                    mem_used = max(0, int(vram_val.value))

            util = 0
            temp = 0
            power_draw = 0
            power_limit = 0

            if self._has_pmlog:
                out = _ADLPMLogDataOutput()
                out.size = ctypes.sizeof(out)
                if self._adl.ADL2_New_QueryPMLogData_Get(self._ctx, idx, byref(out)) == 0:
                    sensors = out.sensors
                    if sensors[_PMLOG_ACTIVITY_GFX].supported:
                        util = max(0, min(100, int(sensors[_PMLOG_ACTIVITY_GFX].value)))
                    # 温度优先读取 Edge 边缘温度，若不支持则回退 Hotspot 热点温度
                    if sensors[_PMLOG_TEMP_EDGE].supported:
                        temp = int(sensors[_PMLOG_TEMP_EDGE].value)
                    elif sensors[_PMLOG_TEMP_HOTSPOT].supported:
                        temp = int(sensors[_PMLOG_TEMP_HOTSPOT].value)
                    # 功耗按 RDNA4 / RDNA3 传感器优先级读取（单位 W）
                    for sid in (_PMLOG_BOARD_POWER, _PMLOG_ASIC_POWER, _PMLOG_GFX_POWER, _PMLOG_SOC_POWER):
                        if sensors[sid].supported and sensors[sid].value > 0:
                            power_draw = int(sensors[sid].value)
                            break

            results.append(
                {
                    "index": int(gpu["gpu_index"]),
                    "name": str(gpu["name"]),
                    "util": util,
                    "memUsed": mem_used,
                    "memTotal": int(gpu["mem_total_mb"]),
                    "temp": temp,
                    "powerDraw": power_draw,
                    "powerLimit": power_limit,
                }
            )
        return results

    def close(self) -> None:
        if getattr(self, "_ctx", None) and self._ctx.value:
            try:
                self._adl.ADL2_Main_Control_Destroy(self._ctx)
            except Exception:
                pass
            self._ctx = c_void_p()


def main() -> int:
    parser = argparse.ArgumentParser(description="Windows AMD GPU ADL2 实时监控工具")
    parser.add_argument("--once", action="store_true", help="采集一次并输出 JSON 后退出")
    parser.add_argument("--stream", action="store_true", help="按间隔持续输出 NDJSON 行")
    parser.add_argument("--interval", type=float, default=1.0, help="流式采集间隔秒数")
    args = parser.parse_args()

    monitor: Optional[ADL2Monitor] = None
    try:
        monitor = ADL2Monitor()
        if args.stream and not args.once:
            interval = max(0.25, float(args.interval))
            while True:
                data = monitor.poll()
                sys.stdout.write(json.dumps(data, ensure_ascii=False) + "\n")
                sys.stdout.flush()
                time.sleep(interval)
        else:
            data = monitor.poll()
            sys.stdout.write(json.dumps(data, ensure_ascii=False) + "\n")
            sys.stdout.flush()
        return 0
    except BrokenPipeError:
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        sys.stderr.write(f"AMD ADL2 monitor error: {exc}\n")
        return 1
    finally:
        if monitor is not None:
            monitor.close()


if __name__ == "__main__":
    raise SystemExit(main())
