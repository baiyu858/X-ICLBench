"""Read physical NVIDIA capacity directly when nvidia-smi children are interrupted."""
from ctypes import CDLL, POINTER, Structure, byref, c_uint, c_ulonglong, c_void_p
from functools import lru_cache


class DeviceMemory(Structure):
    _fields_ = [('total', c_ulonglong), ('free', c_ulonglong), ('used', c_ulonglong)]


@lru_cache(maxsize=1)
def nvml():
    handle = CDLL('libnvidia-ml.so.1')
    handle.nvmlDeviceGetCount_final.argtypes = [POINTER(c_uint)]
    handle.nvmlDeviceGetHandleByIndex_final.argtypes = [c_uint, POINTER(c_void_p)]
    handle.nvmlDeviceGetMemoryInfo.argtypes = [c_void_p, POINTER(DeviceMemory)]
    status = handle.nvmlInit_final()
    if status:
        raise OSError(f'NVML initialization returned {status}')
    return handle


def gpu_memory_mib(physical_index=None):
    device_lib = nvml()
    count = c_uint()
    if device_lib.nvmlDeviceGetCount_final(byref(count)):
        raise OSError('NVML could not enumerate NVIDIA GPUs')
    indices = range(count.value) if physical_index is None else (physical_index,)
    free = {}
    for index in indices:
        device, memory = c_void_p(), DeviceMemory()
        if device_lib.nvmlDeviceGetHandleByIndex_final(index, byref(device)):
            continue
        if device_lib.nvmlDeviceGetMemoryInfo(device, byref(memory)):
            continue
        free[index] = memory.free // 1024**2
    if not free:
        raise OSError('NVML returned no accessible GPU memory information')
    return free


if __name__ == '__main__':
    import sys
    index = int(sys.argv[1])
    print(gpu_memory_mib(index)[index])
