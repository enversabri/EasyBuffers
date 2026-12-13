# easy_buffers

`easy_buffers` is a shared-memory IPC library written in Rust with PyO3 and NumPy bindings, backed by `/dev/shm` and `memmap2`. It is designed for low-latency data exchange between processes in robotics, computer vision, and sensor pipelines without GIL contention.

## Architecture Overview

| Feature | `SpmcBuffer` | `SeqlockBuffer` |
| --- | --- | --- |
| **Pattern** | Single-producer, multi-consumer slot ring | Sequence-lock in-place buffer |
| **Best For** | Large payloads (frames, tensors) | Small, frequently updated state (telemetry, IMU, detections) |
| **Read Path** | Zero-copy view via `SpmcViewGuard` | Copies into a pre-allocated NumPy array |
| **Writer Behavior** | Claims an unreferenced slot; returns `False` if none is available | Overwrites in place and increments sequence counter |
| **Reader Safety** | Reference count (`READER_INC`) prevents writer reuse while locked | Retries on odd/changed sequence numbers to avoid torn reads |
| **Memory Footprint** | `header + slot_count * slot_stride` | `header + payload_bytes` |

## Installation

Build and install into the active Python environment with [Maturin](https://github.com/PyO3/maturin):

```bash
maturin develop --release

```

To build a release wheel:

```bash
maturin build --release --out dist

```

## Usage

### `SpmcBuffer` (Zero-Copy Multi-Slot Buffer)

**Producer**

```python
import time
import numpy as np
import easy_buffers as eb

writer = eb.SpmcBuffer(
    "camera_stream",
    shape=(1080, 1920, 3),
    dtype_num=np.dtype(np.uint8).num,
    slot_count=3,
    create=True,
)

try:
    while True:
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        if not writer.write(frame):
            # All non-current slots are currently held by readers
            pass
        time.sleep(0.03)
finally:
    writer.unlink()

```

**Consumer**

```python
import numpy as np
import easy_buffers as eb

reader = eb.SpmcBuffer("camera_stream", create=False)

while True:
    with reader.get_view() as view:
        frame = np.frombuffer(view, dtype=np.uint8).reshape((1080, 1920, 3))
        _ = view.frame_id, view.generation, view.timestamp

```

### `SeqlockBuffer` (In-Place Low-Latency Buffer)

**Producer**

```python
import time
import numpy as np
import easy_buffers as eb

writer = eb.SeqlockBuffer(
    "drone_telemetry",
    shape=(4,),
    dtype_num=np.dtype(np.float32).num,
    create=True,
)

try:
    while True:
        state = np.array([0.1, -0.2, 1.5, 120.5], dtype=np.float32)
        writer.write(state)
        time.sleep(0.01)
finally:
    writer.close()
    writer.unlink()

```

**Consumer**

```python
import numpy as np
import easy_buffers as eb

reader = eb.SeqlockBuffer("drone_telemetry", create=False)
out = np.zeros((4,), dtype=np.float32)

while True:
    if reader.read(out, timeout_ms=10.0):
        _ = out

```

## Requirements & Notes

* **Platform:** Linux (`/dev/shm` and POSIX `clock_gettime`).
* **Toolchain:** Rust (`cargo`), Python 3.8+, NumPy, and `maturin` (for Python bindings).
* **Type Stubs:** Keep `easy_buffers.pyi` in the repository so editors and type checkers pick up class signatures and properties.