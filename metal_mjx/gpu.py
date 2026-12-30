"""Thin wrapper over Metal compute (via PyObjC): shared buffers as numpy arrays,
runtime-compiled kernels, one dispatch per call.

Apple silicon has unified memory, so a ``MTLResourceStorageModeShared`` buffer
is the same memory on the CPU and the GPU: the numpy views returned here are
live, with no copies in either direction.
"""

from __future__ import annotations

import time

import Metal
import numpy as np


class MetalError(RuntimeError):
    pass


class Buffer:
    """A Metal buffer plus a numpy view of its contents."""

    def __init__(self, device, shape, dtype=np.float32):
        self.shape = tuple(int(s) for s in (shape if isinstance(shape, (tuple, list)) else (shape,)))
        self.dtype = np.dtype(dtype)
        nbytes = max(int(np.prod(self.shape)) * self.dtype.itemsize, 16)
        self.mtl = device.newBufferWithLength_options_(nbytes, Metal.MTLResourceStorageModeShared)
        if self.mtl is None:
            raise MetalError(f"could not allocate a {nbytes}-byte Metal buffer")
        mem = self.mtl.contents().as_buffer(nbytes)
        self.np = np.frombuffer(mem, dtype=self.dtype, count=int(np.prod(self.shape))).reshape(self.shape)
        self.np[...] = 0


class Kernel:
    def __init__(self, gpu: "GPU", source: str, function: str, fast_math: bool = True):
        opts = Metal.MTLCompileOptions.alloc().init()
        opts.setFastMathEnabled_(fast_math)
        t0 = time.time()
        lib, err = gpu.device.newLibraryWithSource_options_error_(source, opts, None)
        if lib is None:
            raise MetalError(f"Metal compile failed:\n{err}")
        fn = lib.newFunctionWithName_(function)
        if fn is None:
            raise MetalError(f"kernel function {function!r} not found")
        self.pipeline, err = gpu.device.newComputePipelineStateWithFunction_error_(fn, None)
        if self.pipeline is None:
            raise MetalError(f"pipeline creation failed:\n{err}")
        self.compile_seconds = time.time() - t0
        self.gpu = gpu
        self.max_threads_per_group = int(self.pipeline.maxTotalThreadsPerThreadgroup())
        self.thread_width = int(self.pipeline.threadExecutionWidth())

    def run(self, buffers: list[Buffer], n: int, group: int | None = None, wait: bool = True):
        """Dispatch ``n`` threads (a 1-D grid) with ``buffers`` bound in order."""
        cb = self.gpu.queue.commandBuffer()
        enc = cb.computeCommandEncoder()
        enc.setComputePipelineState_(self.pipeline)
        for i, b in enumerate(buffers):
            enc.setBuffer_offset_atIndex_(b.mtl, 0, i)
        group = group or self.thread_width
        enc.dispatchThreads_threadsPerThreadgroup_(Metal.MTLSizeMake(n, 1, 1), Metal.MTLSizeMake(group, 1, 1))
        enc.endEncoding()
        cb.commit()
        if wait:
            cb.waitUntilCompleted()
            if cb.error() is not None:
                raise MetalError(f"kernel failed: {cb.error()}")
        return cb


class GPU:
    def __init__(self):
        self.device = Metal.MTLCreateSystemDefaultDevice()
        if self.device is None:
            raise MetalError("no Metal device available")
        self.queue = self.device.newCommandQueue()
        self.name = str(self.device.name())

    def buffer(self, shape, dtype=np.float32) -> Buffer:
        return Buffer(self.device, shape, dtype)

    def kernel(self, source: str, function: str, fast_math: bool = True) -> Kernel:
        return Kernel(self, source, function, fast_math)
