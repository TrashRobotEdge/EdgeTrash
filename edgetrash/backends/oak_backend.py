"""OAK-D Pro (Myriad X VPU) through DepthAI v3. For the L1 benchmark we replay frames,
so every frame is sent host -> VPU over USB (that transfer is in infer_ms, Benchmarking
p.6 "transfer time"). The .blob takes uint8 planar RGB; scaling to [0, 1] is compiled in.
telemetry() gives the camera's own temperature, load and memory: the host monitor can't see them."""

import depthai as dai
import numpy as np

from edgetrash.backends.oak_telemetry import snapshot


class Backend:
    layout, dtype = "nchw", "uint8"

    def __init__(self, path, shaves: int = 6):
        self.pipeline = dai.Pipeline()
        nn = self.pipeline.create(dai.node.NeuralNetwork)
        nn.setBlobPath(str(path))
        self.in_q = nn.input.createInputQueue()
        self.out_q = nn.out.createOutputQueue()
        self.pipeline.start()
        self.shaves = shaves  # fixed when the blob is compiled (models/compile_oak.py); only kept here for meta.json

    def infer(self, x):
        frame = dai.ImgFrame()
        frame.setType(dai.ImgFrame.Type.RGB888p)
        frame.setWidth(x.shape[3])
        frame.setHeight(x.shape[2])
        frame.setData(x.reshape(-1))
        self.in_q.send(frame)
        out = self.out_q.get()
        return [np.asarray(out.getTensor(name, dequantize=True), dtype=np.float32) for name in out.getAllLayerNames()]

    def info(self):
        device = self.pipeline.getDefaultDevice()
        return {
            "runtime": "depthai",
            "version": dai.__version__,
            "shaves": self.shaves,
            "device_id": device.getDeviceInfo().getDeviceId(),
            "usb": device.getUsbSpeed().name,  # SUPER = USB 3 (protocol: the OAK must be on USB 3)
        }

    def telemetry(self) -> dict:
        """The camera's own temperature, LEON load and memory, prefixed oak_ (bench/monitor.py adds them
        to system.csv). Called from the monitor thread while infer() runs: if a reading fails, the monitor
        keeps the row without these columns (oak_error)."""
        return {f"oak_{k}": v for k, v in snapshot(self.pipeline.getDefaultDevice()).items()}

    def close(self):
        """Stop the pipeline and release the camera: a second backend in the same process (smoke.py runs every
        variant in one) can't open a device that is still held, DepthAI then reports X_LINK_INSUFFICIENT_PERMISSIONS."""
        if getattr(self, "pipeline", None) is None:
            return
        device = self.pipeline.getDefaultDevice()
        self.pipeline.stop()
        if device is not None and not device.isClosed():
            device.close()
        self.pipeline = None

    def __del__(self):
        self.close()
