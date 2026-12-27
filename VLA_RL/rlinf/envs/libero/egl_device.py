# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pin MuJoCo's EGL renderer to the GPU selected by CUDA_VISIBLE_DEVICES.

The scheduler sets ``MUJOCO_EGL_DEVICE_ID`` to the *CUDA* index of the first visible GPU, but
mujoco/robosuite interpret that variable as an index into the *EGL* device list, and the NVIDIA
driver enumerates EGL devices in an order that need not match CUDA order (on this machine EGL
device 6 is CUDA GPU 3). Rendering would then silently land on a different GPU.

Each EGL device exposes its CUDA index through the ``EGL_CUDA_DEVICE_NV`` attribute; under
``CUDA_VISIBLE_DEVICES`` only visible GPUs answer and they report their *remapped* index. So the
EGL device that reports CUDA index 0 is the first entry of ``CUDA_VISIBLE_DEVICES``.

Because robosuite additionally asserts at import time that ``MUJOCO_EGL_DEVICE_ID`` is one of
the entries of ``CUDA_VISIBLE_DEVICES``, ``robosuite_import_guard`` hides that variable only while
robosuite is imported (rlinf/envs/libero/venv.py). Call ``pin_mujoco_egl_device`` in the env
worker before anything imports mujoco/robosuite; spawned env subprocesses inherit the env vars.
"""

import ctypes
import logging
import os

_EGL_CUDA_DEVICE_NV = 0x323A
_MAX_DEVICES = 64
_DONE_FLAG = "RLINF_MUJOCO_EGL_PINNED"

_log = logging.getLogger(__name__)


def egl_device_index_for_visible_cuda(position: int = 0):
    """Return the EGL device index of the ``position``-th GPU in CUDA_VISIBLE_DEVICES.

    Returns None when the mapping cannot be determined.
    """
    try:
        egl = ctypes.CDLL("libEGL.so.1")
        egl.eglGetProcAddress.restype = ctypes.c_void_p
        query_devices = ctypes.CFUNCTYPE(
            ctypes.c_uint,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
        )(egl.eglGetProcAddress(b"eglQueryDevicesEXT"))
        query_attrib = ctypes.CFUNCTYPE(
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_long),
        )(egl.eglGetProcAddress(b"eglQueryDeviceAttribEXT"))
    except (OSError, TypeError, ValueError) as e:  # no EGL / missing extension
        _log.warning("EGL device query unavailable: %s", e)
        return None

    devices = (ctypes.c_void_p * _MAX_DEVICES)()
    num = ctypes.c_int(0)
    if not query_devices(_MAX_DEVICES, devices, ctypes.byref(num)):
        return None
    for i in range(num.value):
        value = ctypes.c_long(-1)
        if query_attrib(devices[i], _EGL_CUDA_DEVICE_NV, ctypes.byref(value)):
            if value.value == position:
                return i
    return None


def pin_mujoco_egl_device() -> None:
    """Make MUJOCO_EGL_DEVICE_ID point at the first GPU of CUDA_VISIBLE_DEVICES.

    No-op unless MUJOCO_GL is "egl" and CUDA_VISIBLE_DEVICES names at least one GPU.
    CUDA_VISIBLE_DEVICES itself is left untouched; see `robosuite_import_guard` for the
    robosuite assertion.
    """
    if os.environ.get(_DONE_FLAG):
        return
    if os.environ.get("MUJOCO_GL", "egl").lower() != "egl":
        return
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    visible_ids = [v for v in visible.split(",") if v.strip() != ""]
    if not visible_ids:
        return

    egl_index = egl_device_index_for_visible_cuda(0)
    if egl_index is None:
        _log.warning(
            "Could not map CUDA GPU %s to an EGL device; leaving MUJOCO_EGL_DEVICE_ID=%s",
            visible_ids[0],
            os.environ.get("MUJOCO_EGL_DEVICE_ID"),
        )
        return

    previous = os.environ.get("MUJOCO_EGL_DEVICE_ID")
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_index)
    os.environ[_DONE_FLAG] = "1"
    _log.info(
        "Pinned MuJoCo EGL renderer to EGL device %d (CUDA GPU %s); MUJOCO_EGL_DEVICE_ID was %s",
        egl_index,
        visible_ids[0],
        previous,
    )


class robosuite_import_guard:
    """Context manager: hide CUDA_VISIBLE_DEVICES while robosuite is imported.

    robosuite.utils.binding_utils asserts at import time that MUJOCO_EGL_DEVICE_ID is one of the
    CUDA_VISIBLE_DEVICES entries, which is false once the variable holds the (correct) EGL index.
    Only active after `pin_mujoco_egl_device` ran (flag inherited by spawned env subprocesses);
    CUDA_VISIBLE_DEVICES is restored on exit so CUDA use in the process stays on the assigned GPU.
    """

    def __enter__(self):
        self._saved = None
        if os.environ.get(_DONE_FLAG) and "CUDA_VISIBLE_DEVICES" in os.environ:
            self._saved = os.environ.pop("CUDA_VISIBLE_DEVICES")
        return self

    def __exit__(self, *exc):
        if self._saved is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = self._saved
        return False
