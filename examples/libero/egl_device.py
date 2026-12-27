"""Pin MuJoCo's EGL renderer to the GPU selected by CUDA_VISIBLE_DEVICES.

CUDA_VISIBLE_DEVICES only filters CUDA contexts; NVIDIA's EGL driver enumerates all GPUs on its
own, so MuJoCo's headless renderer can land on an arbitrary GPU unless MUJOCO_EGL_DEVICE_ID is
set. Each NVIDIA EGL device exposes its CUDA index through the EGL_CUDA_DEVICE_NV attribute,
which lets us translate the CUDA index into the matching EGL device index even when the two
enumeration orders differ.

mujoco creates its EGL display when the module is first imported, so call
sync_egl_device_with_cuda() before importing anything that pulls in mujoco/robosuite/libero.

Only use this in render-only client processes (the LIBERO eval clients): on success it removes
CUDA_VISIBLE_DEVICES from the process environment, because robosuite misinterprets its entries
as EGL device indices and rejects any MUJOCO_EGL_DEVICE_ID outside that list.
"""

import ctypes
import logging
import os

_EGL_CUDA_DEVICE_NV = 0x323A
_MAX_DEVICES = 64

# Named logger on purpose: calling the root-level logging.info()/warning() here would install a
# default WARNING handler before the entry script's logging.basicConfig(level=INFO) runs, turning
# that call into a no-op and silencing all INFO logs (per-episode results included).
_log = logging.getLogger(__name__)


def sync_egl_device_with_cuda() -> None:
    """Set MUJOCO_EGL_DEVICE_ID to match the first GPU in CUDA_VISIBLE_DEVICES.

    The NVIDIA EGL driver honors CUDA_VISIBLE_DEVICES for the EGL_CUDA_DEVICE_NV attribute: only
    visible GPUs answer the query, and they report their *remapped* CUDA index. So the first GPU
    in CUDA_VISIBLE_DEVICES is the (unique, if the list has one entry) EGL device that reports
    CUDA index 0.

    No-op if MUJOCO_GL is not "egl", if MUJOCO_EGL_DEVICE_ID is already set (explicit choice
    wins), or if CUDA_VISIBLE_DEVICES is unset/empty. Failures only log a warning: MuJoCo then
    falls back to its own device selection, as before.
    """
    if os.environ.get("MUJOCO_GL") != "egl" or "MUJOCO_EGL_DEVICE_ID" in os.environ:
        return
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not visible:
        return
    cuda_index = 0  # remapped index of the first visible GPU
    try:
        egl = ctypes.CDLL("libEGL.so.1")
        egl.eglGetProcAddress.restype = ctypes.c_void_p
        egl.eglGetProcAddress.argtypes = [ctypes.c_char_p]

        def _proc(name, restype, argtypes):
            addr = egl.eglGetProcAddress(name)
            if not addr:
                raise OSError(f"EGL extension function {name.decode()} unavailable")
            return ctypes.CFUNCTYPE(restype, *argtypes)(addr)

        query_devices = _proc(
            b"eglQueryDevicesEXT",
            ctypes.c_uint,
            [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int)],
        )
        query_attrib = _proc(
            b"eglQueryDeviceAttribEXT",
            ctypes.c_uint,
            [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_ssize_t)],
        )

        devices = (ctypes.c_void_p * _MAX_DEVICES)()
        num_devices = ctypes.c_int()
        if not query_devices(_MAX_DEVICES, devices, ctypes.byref(num_devices)):
            raise OSError("eglQueryDevicesEXT failed")

        for egl_index in range(num_devices.value):
            value = ctypes.c_ssize_t(-1)
            ok = query_attrib(devices[egl_index], _EGL_CUDA_DEVICE_NV, ctypes.byref(value))
            if ok and value.value == cuda_index:
                os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_index)
                # robosuite treats CUDA_VISIBLE_DEVICES entries as EGL indices (that is how the
                # renderer ended up on the wrong GPU in the first place) and asserts that
                # MUJOCO_EGL_DEVICE_ID is one of them. The EGL device is pinned now and this
                # process runs no CUDA of its own (policy inference happens in the server), so
                # drop the variable for this process.
                del os.environ["CUDA_VISIBLE_DEVICES"]
                _log.info(
                    "MuJoCo EGL renderer pinned to EGL device %d (CUDA_VISIBLE_DEVICES=%s)",
                    egl_index,
                    visible,
                )
                return
        _log.warning(
            "No EGL device matches CUDA_VISIBLE_DEVICES=%s; MuJoCo will pick its own GPU", visible
        )
    except Exception as exc:
        _log.warning("Could not pin EGL renderer (CUDA_VISIBLE_DEVICES=%s): %s", visible, exc)
