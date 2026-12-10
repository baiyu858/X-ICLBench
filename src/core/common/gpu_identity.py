"""Resolve a user-supplied nvidia-smi index to stable CUDA/renderer identities."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import ctypes as C
import subprocess
import uuid
import os

def vulkan_device_index(device_uuid):

    class Application(C.Structure):
        _fields_ = [('sType', C.c_uint32), ('pNext', C.c_void_p), ('name', C.c_char_p), ('version', C.c_uint32), ('engine', C.c_char_p), ('engineVersion', C.c_uint32), ('apiVersion', C.c_uint32)]

    class InstanceInfo(C.Structure):
        _fields_ = [('sType', C.c_uint32), ('pNext', C.c_void_p), ('flags', C.c_uint32), ('application', C.POINTER(Application)), ('layerCount', C.c_uint32), ('layers', C.c_void_p), ('extensionCount', C.c_uint32), ('extensions', C.c_void_p)]

    class Identity(C.Structure):
        _fields_ = [('sType', C.c_uint32), ('pNext', C.c_void_p), ('deviceUUID', C.c_ubyte * 16), ('driverUUID', C.c_ubyte * 16), ('luid', C.c_ubyte * 8), ('nodeMask', C.c_uint32), ('luidValid', C.c_uint32)]

    class Properties(C.Structure):
        _fields_ = [('sType', C.c_uint32), ('pNext', C.c_void_p), ('data', C.c_ubyte * 1024)]
    lib = C.CDLL('libvulkan.so.1')
    lib.vkCreateInstance.argtypes = [C.POINTER(InstanceInfo), C.c_void_p, C.POINTER(C.c_void_p)]
    lib.vkEnumeratePhysicalDevices.argtypes = [C.c_void_p, C.POINTER(C.c_uint32), C.POINTER(C.c_void_p)]
    lib.vkGetPhysicalDeviceProperties2.argtypes = [C.c_void_p, C.POINTER(Properties)]
    lib.vkDestroyInstance.argtypes = [C.c_void_p, C.c_void_p]
    app = Application(sType=0, name=b'RoboDojo GPU identity', apiVersion=1 << 22 | 1 << 12)
    info = InstanceInfo(sType=1, application=C.pointer(app))
    instance = C.c_void_p()
    status = lib.vkCreateInstance(C.byref(info), None, C.byref(instance))
    if status != 0:
        raise RuntimeError(f'Vulkan identity discovery failed: vkCreateInstance={status}')
    try:
        count = C.c_uint32()
        status = lib.vkEnumeratePhysicalDevices(instance, C.byref(count), None)
        if status != 0:
            raise RuntimeError(f'Vulkan device count failed: {status}')
        devices = (C.c_void_p * count.value)()
        status = lib.vkEnumeratePhysicalDevices(instance, C.byref(count), devices)
        if status != 0:
            raise RuntimeError(f'Vulkan device enumeration failed: {status}')
        nvidia_index = 0
        for device in devices[:count.value]:
            identity = Identity(sType=1000071004)
            properties = Properties(sType=1000059001, pNext=C.addressof(identity))
            lib.vkGetPhysicalDeviceProperties2(device, C.byref(properties))
            vendor = int.from_bytes(bytes(properties.data[8:12]), 'little')
            if vendor != 4318:
                continue
            if 'GPU-' + str(uuid.UUID(bytes=bytes(identity.deviceUUID))) == device_uuid:
                return nvidia_index
            nvidia_index += 1
        raise RuntimeError(f'Requested GPU {device_uuid} is not available to Vulkan')
    finally:
        lib.vkDestroyInstance(instance, None)

def kit_pci_device_index(device_uuid):
    """Kit's PCI-ordered adapter table differs from standalone Vulkan here.

    Keep this an explicit mode: existing callers using Vulkan ordering retain
    their behavior. The PCI mode is verified against this host's Kit adapter
    UUID table, including GPU4 (Vulkan ordinal 3, Kit ordinal 4).
    """
    result = subprocess.run(['nvidia-smi', '--query-gpu=uuid,pci.bus_id', '--format=csv,noheader,nounits'], check=True, capture_output=True, text=True, timeout=30)
    devices = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        (identity, bdf) = [part.strip() for part in line.split(',', 1)]
        (domain, bus, device) = bdf.split(':')
        (slot, function) = device.split('.')
        devices.append(((int(domain, 16), int(bus, 16), int(slot, 16), int(function, 16)), identity))
    ordered = [identity for (_, identity) in sorted(devices)]
    if ordered.count(device_uuid) != 1:
        raise RuntimeError(f'Requested CUDA UUID is missing or duplicated in Kit PCI inventory: {device_uuid}')
    return ordered.index(device_uuid)

def resolve_gpu_selection(physical_gpu, *, graphics_order='vulkan'):
    if graphics_order not in ('vulkan', 'kit_pci'):
        raise ValueError('graphics_order must be vulkan or kit_pci')
    if not isinstance(physical_gpu, int) or physical_gpu < 0:
        raise ValueError('Expected a nonnegative nvidia-smi GPU index')
    query = ['--query-gpu=uuid,pci.bus_id', '--format=csv,noheader,nounits']
    try:
        result = subprocess.run(['nvidia-smi', '-i', str(physical_gpu), *query], check=True, capture_output=True, text=True, timeout=30)
        line = result.stdout.strip()
    except subprocess.CalledProcessError:
        result = subprocess.run(['nvidia-smi', *query], check=True, capture_output=True, text=True, timeout=30)
        lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if physical_gpu >= len(lines):
            raise RuntimeError(f'GPU index {physical_gpu} unavailable in nvidia-smi output')
        line = lines[physical_gpu]
    (device_uuid, pci_bus_id) = [value.strip() for value in line.split(',', 1)]
    uuid.UUID(device_uuid.removeprefix('GPU-'))
    graphics_gpu = kit_pci_device_index(device_uuid) if graphics_order == 'kit_pci' else vulkan_device_index(device_uuid)
    override = os.environ.get('ROBODOJO_GRAPHICS_GPU')
    if override is not None:
        if not override.isdecimal():
            raise ValueError('ROBODOJO_GRAPHICS_GPU must be a nonnegative Kit GPU index')
        graphics_gpu = int(override)
    return {'physical_gpu': physical_gpu, 'cuda_gpu': 0, 'graphics_gpu': graphics_gpu, 'isolated_cuda': True, 'cuda_visible_devices': device_uuid, 'gpu_uuid': device_uuid, 'pci_bus_id': pci_bus_id, 'graphics_index_source': 'override' if override is not None else graphics_order}
