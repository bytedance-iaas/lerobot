#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
from contextlib import nullcontext

import torch


def _npu_available() -> bool:
    """True when torch_npu is installed and an Ascend device is visible.

    torch has no `npu` attribute until `torch_npu` is imported — it is an out-of-tree backend
    that registers itself on import. Importing it here rather than at module top keeps this file
    usable on machines without Ascend, where the import raises.
    """
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return torch.npu.is_available()


def auto_select_torch_device() -> torch.device:
    """Tries to select automatically a torch device."""
    if torch.cuda.is_available():
        logging.info("Cuda backend detected, using cuda.")
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        logging.info("Metal backend detected, using mps.")
        return torch.device("mps")
    elif torch.xpu.is_available():
        logging.info("Intel XPU backend detected, using xpu.")
        return torch.device("xpu")
    elif _npu_available():
        logging.info("Ascend NPU backend detected, using npu.")
        return torch.device("npu")
    else:
        logging.warning("No accelerated backend detected. Using default cpu, this will be slow.")
        return torch.device("cpu")


# TODO(Steven): Remove log. log shouldn't be an argument, this should be handled by the logger level
def get_safe_torch_device(try_device: str, log: bool = False) -> torch.device:
    """Given a string, return a torch.device with checks on whether the device is available.

    Raises:
        ValueError: If the requested device family is known but not available on
            this machine (``AssertionError`` was previously used and is easy to
            mistake for a programmer bug under ``python -O`` where asserts vanish).
    """
    try_device = str(try_device)
    if try_device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise ValueError(f"Requested device {try_device!r} but CUDA is not available.")
        device = torch.device(try_device)
    elif try_device == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("Requested device 'mps' but MPS is not available.")
        device = torch.device("mps")
    elif try_device == "xpu":
        if not torch.xpu.is_available():
            raise ValueError("Requested device 'xpu' but XPU is not available.")
        device = torch.device("xpu")
    elif try_device == "cpu":
        device = torch.device("cpu")
        if log:
            logging.warning("Using CPU, this will be slow.")
    else:
        device = torch.device(try_device)
        if log:
            logging.warning(f"Using custom {try_device} device.")
    return device


def resolve_safetensors_device(map_location: str | torch.device) -> str:
    """Resolve a device string for a safetensors load, working around a device-mapping quirk.

    safetensors' load maps a bare device string to index 0 regardless of the current device
    (unlike torch's .to("cuda"), which honors torch.cuda.current_device()). Under a multi-device
    accelerate/FSDP run every rank would then load its weights onto device 0, OOMing it before
    sharding. Resolve the bare string to the concrete current-device index so each rank loads
    onto its own device.

    This holds for any accelerator, not just CUDA: measured on 16 Ascend NPUs, every rank loaded
    G0.5's trunk onto npu:0 and the card filled at `7.42 GiB already allocated; 14.70 MiB free`
    out of 123 GiB -- sixteen ranks' worth on one card, reported against "NPU 0" from every rank.
    A string that already carries an index is returned untouched, and so is a device whose module
    torch does not expose, cannot reach, or gives no current index for (CPU, and MPS, which has
    one device and no `current_device`).
    """
    map_location = str(map_location)
    if ":" in map_location:
        return map_location
    module = accelerator_module(map_location)
    is_available = getattr(module, "is_available", None)
    current_device = getattr(module, "current_device", None)
    if is_available is None or current_device is None or not is_available():
        return map_location
    return f"{map_location}:{current_device()}"


def get_safe_dtype(dtype: torch.dtype, device: str | torch.device):
    """
    mps is currently not compatible with float64
    """
    if isinstance(device, torch.device):
        device = device.type
    if device == "mps" and dtype == torch.float64:
        return torch.float32
    if device == "xpu" and dtype == torch.float64:
        if hasattr(torch.xpu, "get_device_capability"):
            device_capability = torch.xpu.get_device_capability()
            # NOTE: Some Intel XPU devices do not support double precision (FP64).
            # The `has_fp64` flag is returned by `torch.xpu.get_device_capability()`
            # when available; if False, we fall back to float32 for compatibility.
            if not device_capability.get("has_fp64", False):
                logging.warning(f"Device {device} does not support float64, using float32 instead.")
                return torch.float32
        else:
            logging.warning(
                f"Device {device} capability check failed. Assuming no support for float64, using float32 instead."
            )
            return torch.float32
        return dtype
    else:
        return dtype


def is_torch_device_available(try_device: str) -> bool:
    try_device = str(try_device)  # Ensure try_device is a string
    if try_device.startswith("cuda"):
        return torch.cuda.is_available()
    elif try_device == "mps":
        return torch.backends.mps.is_available()
    elif try_device == "xpu":
        return torch.xpu.is_available()
    elif try_device.startswith("npu"):
        return _npu_available()
    elif try_device == "cpu":
        return True
    else:
        raise ValueError(
            f"Unknown device {try_device}. Supported devices are: cuda, mps, xpu, npu or cpu."
        )


def is_amp_available(device: str):
    if device.startswith("npu"):
        return _npu_available()
    if device in ["cuda", "xpu", "cpu"]:
        return True
    elif device == "mps":
        return False
    else:
        raise ValueError(f"Unknown device '{device}.")


def get_autocast_context(device_type: str, dtype: torch.dtype = torch.bfloat16):
    """Return a device-safe autocast context manager.

    A hardcoded `torch.autocast(dtype=torch.bfloat16)` breaks on backends without AMP (MPS) and
    misbehaves on pre-Ampere CUDA. Instead:
      - no AMP support (e.g. mps): `nullcontext()`, i.e. the tensors' native dtype
      - CPU with a dtype its autocast does not implement (notably float32): `nullcontext()`, since
        `torch.autocast` would accept it and then warn-and-disable on every call
      - CUDA asking for bf16 on compute capability < 8.0: fall back to fp16
      - otherwise: `torch.autocast(device_type, dtype)`
    """
    if not is_amp_available(device_type):
        return nullcontext()
    if device_type == "cpu" and dtype not in (torch.bfloat16, torch.float16):
        return nullcontext()
    if (
        device_type == "cuda"
        and dtype == torch.bfloat16
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] < 8
    ):
        dtype = torch.float16
    return torch.autocast(device_type=device_type, dtype=dtype)
def vision_preprocess_device(device: str | torch.device) -> torch.device:
    """Where to run Hugging Face image preprocessing for a model living on ``device``.

    The Qwen2/3-VL image processors patchify with a ten-dimensional view → permute → reshape.
    CANN caps tensors at eight dimensions ("The self tensor cannot be larger than 8
    dimensions"), and the reshape of a permuted view materialises a copy, so on NPU that
    surfaces as ``aclnnInplaceCopy failed, error code is 161002`` -- an error that names the
    copy rather than the rank that caused it. Keeping the vision preprocessing on the host
    sidesteps it; the processor's outputs are moved to the device by the pipeline's device
    step anyway.

    Every other backend keeps preprocessing on-device, which is the point of the
    torchvision-backed fast processors: it avoids a device→host→device roundtrip per step.
    """
    dev = device if isinstance(device, torch.device) else torch.device(device)
    return torch.device("cpu") if dev.type == "npu" else dev


def accelerator_module(device: str | torch.device):
    """The ``torch.<backend>`` module for ``device`` (``torch.cuda``, ``torch.npu``, ...).

    Returns None on CPU, and for any backend torch does not expose a module for. Code that
    reaches for ``torch.cuda.empty_cache`` / ``Event`` / ``mem_get_info`` can go through this
    instead of hardcoding CUDA -- the NPU equivalents live under ``torch.npu`` with the same
    names, but only exist once torch_npu has been imported, so this looks the module up by
    name rather than importing anything.
    """
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type == "cpu":
        return None
    return getattr(torch, dev.type, None)


def rope_dtypes(device: str | torch.device) -> tuple[torch.dtype, torch.dtype]:
    """Real/complex dtypes for a complex-valued rotary embedding on ``device``.

    CANN implements polar/cat/mul for DT_FLOAT only ("not implemented for DT_COMPLEX128"),
    so NPU runs the rotation in single precision; every other backend keeps float64/complex128.
    Measured on the Wan rotary embedding: max relative error 1.0e-07 against the float64 path,
    just under float32's eps of 1.2e-07. It is that small because the angles are still computed
    in float64 at construction time and only the resulting unit-modulus values are rounded, the
    activations arrive as float32 anyway, and these rope_apply functions return float32. Much
    longer sequences would stress the angle computation instead, which this does not touch.
    """
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type == "npu":
        return torch.float32, torch.complex64
    return torch.float64, torch.complex128
