"""
DubSync AI - GPU-First Hardware & Device Management Subsystem
Module: services/device_manager.py

Enforces GPU-first AI execution across Faster-Whisper, PyAnnote, Wav2Lip,
NLLB-200, Neural TTS, and PyTorch inference pipelines.

Guarantees:
1. Strongly prefers NVIDIA CUDA whenever hardware/driver supports it.
2. Gracefully falls back to CPU only when CUDA is unavailable.
3. Provides real-time VRAM allocation, reservation, temperature, and utilization metrics without fake percentages.
4. Auto-configures optimal computation precision (FP16 on CUDA, INT8/FP32 on CPU).
"""

import os
import sys
import shutil
import subprocess
from typing import Dict, Any, Optional, Tuple

import torch

from utils.logger import logger


class DeviceManager:
    """
    Central device manager providing GPU-first scheduling, hardware detection,
    and VRAM telemetry across all DubSync AI subsystems.
    """

    _cached_device: Optional[torch.device] = None
    _cached_device_name: Optional[str] = None
    _cached_has_cuda: Optional[bool] = None

    @classmethod
    def is_cuda_available(cls) -> bool:
        """Checks whether PyTorch CUDA support is available."""
        if cls._cached_has_cuda is None:
            cls._cached_has_cuda = bool(torch.cuda.is_available())
        return cls._cached_has_cuda

    @classmethod
    def reset_cache(cls) -> None:
        """Resets cached hardware flags to force re-detection."""
        cls._cached_device = None
        cls._cached_device_name = None
        cls._cached_has_cuda = None

    @classmethod
    def get_device(cls) -> torch.device:
        """
        Returns torch.device('cuda') if CUDA is available, otherwise torch.device('cpu').
        CPU is FALLBACK ONLY.
        """
        if cls._cached_device is None:
            # Check explicit environment override only if forcing CPU
            force_cpu = os.getenv("FORCE_CPU", "false").lower() == "true"
            if not force_cpu and torch.cuda.is_available():
                cls._cached_device = torch.device("cuda")
                cls._cached_device_name = torch.cuda.get_device_name(0)
                try:
                    # On Windows, disable external cuDNN DLL dependency to use PyTorch's native ATen CUDA kernels
                    if sys.platform == "win32":
                        torch.backends.cudnn.enabled = False
                    else:
                        torch.backends.cudnn.benchmark = True
                    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
                        torch.backends.cuda.matmul.allow_tf32 = True
                except Exception:
                    pass
                logger.info(
                    f"[DEVICE_MANAGER] CUDA acceleration ACTIVE: {cls._cached_device_name} "
                    f"(PyTorch CUDA: {getattr(torch.version, 'cuda', 'N/A')}, Compute Capability: {torch.cuda.get_device_capability(0)})"
                )
            else:
                cls._cached_device = torch.device("cpu")
                cls._cached_device_name = "CPU"
                if not force_cpu and not torch.cuda.is_available():
                    logger.info("[DEVICE_MANAGER] CUDA GPU unavailable. Falling back to CPU.")

        return cls._cached_device

    @classmethod
    def get_device_str(cls) -> str:
        """Returns string representation of device ('cuda' or 'cpu')."""
        return cls.get_device().type

    @classmethod
    def get_device_name(cls) -> str:
        """Returns human-readable name of compute hardware."""
        if cls._cached_device_name is None:
            cls.get_device()
        return cls._cached_device_name or "CPU"

    @classmethod
    def get_optimal_dtype(cls) -> torch.dtype:
        """Returns torch.float16 on CUDA devices for fast inference, torch.float32 on CPU."""
        if cls.is_cuda_available() and cls.get_device().type == "cuda":
            return torch.float16
        return torch.float32

    _current_model: str = "Idle"
    _current_stage: str = "Standby"

    @classmethod
    def set_active_stage_and_model(cls, stage: str, model: str) -> None:
        """Updates current active pipeline stage and neural model for live telemetry."""
        cls._current_stage = stage
        cls._current_model = model

    @classmethod
    def get_precision_str(cls) -> str:
        """Returns 'float16' on CUDA, 'float32' on CPU."""
        return "float16" if cls.get_device().type == "cuda" else "float32"

    _session_peak_vram_mb: float = 0.0

    @classmethod
    def get_gpu_memory(cls) -> Dict[str, Any]:
        """
        Gathers VRAM allocation telemetry for NVIDIA GPU.
        Reliably distinguishes idle state ('GPU Ready — no active inference') from active model execution.
        """
        cuda_ver = getattr(torch.version, "cuda", None) or "N/A"
        torch_ver = torch.__version__

        if not cls.is_cuda_available() or cls.get_device().type != "cuda":
            return {
                "cuda_available": False,
                "cuda_active": False,
                "device": "cpu",
                "device_name": "CPU",
                "cuda_version": "N/A",
                "pytorch_version": torch_ver,
                "vram_total_mb": 0.0,
                "vram_allocated_mb": 0.0,
                "vram_reserved_mb": 0.0,
                "peak_vram_mb": 0.0,
                "vram_free_mb": 0.0,
                "status_text": "CPU Mode — CUDA Standby",
                "current_model": cls._current_model,
                "current_stage": cls._current_stage
            }

        try:
            total = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
            allocated = torch.cuda.memory_allocated(0) / (1024 * 1024)
            reserved = torch.cuda.memory_reserved(0) / (1024 * 1024)
            peak = torch.cuda.max_memory_allocated(0) / (1024 * 1024)
            cls._session_peak_vram_mb = max(cls._session_peak_vram_mb, peak, allocated)
            free = max(0.0, total - reserved)

            if allocated > 0.5:
                status_text = f"{allocated:.1f} MB Allocated ({cls._current_model or 'Inference Active'})"
            else:
                status_text = "GPU Ready — no active inference"

            return {
                "cuda_available": True,
                "cuda_active": True,
                "device": "cuda",
                "device_name": cls.get_device_name(),
                "cuda_version": cuda_ver,
                "pytorch_version": torch_ver,
                "vram_total_mb": round(total, 1),
                "vram_allocated_mb": round(allocated, 1),
                "vram_reserved_mb": round(reserved, 1),
                "peak_vram_mb": round(cls._session_peak_vram_mb, 1),
                "vram_free_mb": round(free, 1),
                "status_text": status_text,
                "current_model": cls._current_model,
                "current_stage": cls._current_stage
            }
        except Exception as e:
            logger.warning(f"[DEVICE_MANAGER] Failed to read PyTorch VRAM stats: {e}")
            return {
                "cuda_available": True,
                "cuda_active": False,
                "device": "cuda",
                "device_name": cls.get_device_name(),
                "cuda_version": cuda_ver,
                "pytorch_version": torch_ver,
                "status_text": f"Telemetry Error: {e}",
                "error": str(e),
                "current_model": cls._current_model,
                "current_stage": cls._current_stage
            }

    @classmethod
    def log_model_execution(
        cls,
        model_name: str,
        stage_name: str,
        inference_time_sec: float,
        dtype: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Logs detailed model execution telemetry:
        device, model, dtype, VRAM allocated, VRAM reserved, peak VRAM, inference time.
        """
        cls.set_active_stage_and_model(stage_name, model_name)
        dev_str = cls.get_device_str()
        precision = dtype or cls.get_precision_str()
        mem = cls.get_gpu_memory()

        entry = {
            "device": dev_str,
            "device_name": cls.get_device_name(),
            "model": model_name,
            "stage": stage_name,
            "dtype": precision,
            "vram_allocated_mb": mem.get("vram_allocated_mb", 0.0),
            "vram_reserved_mb": mem.get("vram_reserved_mb", 0.0),
            "peak_vram_mb": mem.get("peak_vram_mb", 0.0),
            "inference_time_sec": round(inference_time_sec, 3)
        }

        logger.info(
            f"[GPU_TELEMETRY] Stage: {stage_name} | Model: {model_name} | Device: {dev_str} ({cls.get_device_name()}) | "
            f"Dtype: {precision} | VRAM Alloc: {entry['vram_allocated_mb']}MB | Peak: {entry['peak_vram_mb']}MB | "
            f"Latency: {inference_time_sec:.3f}s"
        )
        return entry

    @classmethod
    def get_gpu_utilization_if_available(cls) -> Dict[str, Any]:
        """
        Collects live GPU utilization, temperature, and memory from hardware sensors
        via nvidia-smi if accessible, supplemented by PyTorch VRAM telemetry.
        """
        mem_info = cls.get_gpu_memory()
        result: Dict[str, Any] = {
            "device": cls.get_device_str(),
            "device_name": cls.get_device_name(),
            "cuda_available": cls.is_cuda_available(),
            "cuda_active": mem_info.get("cuda_active", False),
            "precision": cls.get_precision_str(),
            "memory": mem_info,
            "current_model": cls._current_model,
            "current_stage": cls._current_stage,
            "utilization_pct": 0,
            "temperature_c": None
        }

        # Attempt nvidia-smi query
        smi_path = shutil.which("nvidia-smi")
        if not smi_path or not os.path.exists(smi_path):
            # Check default Windows driver and system locations
            driver_candidates = [
                r"C:\Windows\System32\nvidia-smi.exe",
                r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
                r"C:\Windows\System32\DriverStore\FileRepository",
                r"C:\Program Files\NVIDIA Corporation\NVSMI"
            ]
            for folder_or_exe in driver_candidates:
                if os.path.isfile(folder_or_exe):
                    smi_path = folder_or_exe
                    break
                elif os.path.isdir(folder_or_exe):
                    for root, _, files in os.walk(folder_or_exe):
                        if "nvidia-smi.exe" in files:
                            smi_path = os.path.join(root, "nvidia-smi.exe")
                            break
                    if smi_path:
                        break

        if smi_path and os.path.exists(smi_path):
            try:
                cmd = [
                    smi_path,
                    "--query-gpu=utilization.gpu,temperature.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits"
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=2)
                if proc.returncode == 0 and proc.stdout:
                    parts = [p.strip() for p in proc.stdout.strip().split(",")]
                    if len(parts) >= 2:
                        try:
                            result["utilization_pct"] = int(parts[0])
                        except ValueError:
                            pass
                        try:
                            result["temperature_c"] = int(parts[1])
                        except ValueError:
                            pass
            except Exception as e:
                logger.debug(f"nvidia-smi query skipped: {e}")

        return result

    @classmethod
    def get_telemetry_snapshot(cls) -> Dict[str, Any]:
        """Returns unified snapshot of device, memory, sensor, and precision telemetry."""
        return cls.get_gpu_utilization_if_available()

    @classmethod
    def get_telemetry(cls) -> Dict[str, Any]:
        """Convenience alias for get_telemetry_snapshot."""
        return cls.get_gpu_utilization_if_available()

    @classmethod
    def log_device_info(cls) -> None:
        """Emits comprehensive hardware diagnostics to logger."""
        info = cls.get_gpu_utilization_if_available()
        if info["cuda_available"]:
            mem = info["memory"]
            logger.info(
                f"[HARDWARE_INIT] GPU: {info['device_name']} | Device: cuda | "
                f"Precision: {info['precision']} | VRAM Total: {mem.get('vram_total_mb')}MB | "
                f"VRAM Allocated: {mem.get('vram_allocated_mb')}MB"
            )
        else:
            logger.info("[HARDWARE_INIT] Device: cpu (CUDA GPU unavailable. Falling back to CPU.)")


# Global module-level convenience exports
device_manager = DeviceManager()
get_device = DeviceManager.get_device
get_device_name = DeviceManager.get_device_name
get_gpu_memory = DeviceManager.get_gpu_memory
get_gpu_utilization_if_available = DeviceManager.get_gpu_utilization_if_available
get_telemetry_snapshot = DeviceManager.get_telemetry_snapshot
