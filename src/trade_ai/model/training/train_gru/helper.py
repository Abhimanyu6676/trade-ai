"""Runtime capability helpers shared by the active GRU trainer."""

import torch


def _select_cpu_amp_dtype() -> torch.dtype | None:
    """Return bfloat16 only when CPU hardware support is detected."""
    # CUDA training uses its own autocast policy rather than the CPU capability.
    if torch.cuda.is_available():
        return None

    # Prefer PyTorch's native capability check when the installed version exposes it.
    is_amx_bf16 = getattr(
        getattr(torch._C, "_cpu", None), "_is_amx_bf16_supported", None
    )
    if callable(is_amx_bf16) and is_amx_bf16():
        return torch.bfloat16

    # Fall back to Linux CPU flags for builds without the native capability helper.
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as cpuinfo:
            flags = cpuinfo.read()
        if "amx_bf16" in flags or "avx512_bf16" in flags:
            return torch.bfloat16
    except OSError:
        pass

    return None


CPU_AMP_DTYPE = _select_cpu_amp_dtype()
