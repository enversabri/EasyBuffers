# easy_buffers

`easy_buffers` is a shared-memory IPC library written in Rust with PyO3 and NumPy bindings, backed by `/dev/shm` and `memmap2`. It is designed for low-latency data exchange between processes in robotics, computer vision, and sensor pipelines without GIL contention.

## Architecture Overview

| Feature | `SpmcBuffer` | `SeqlockBuffer` |
| --- | --- | --- |
| **Pattern** | Single-producer, multi-consumer slot ring | Sequence-lock in-place buffer |
| **Best For** | Large payloads (frames, tensors) | Small, frequently updated state (telemetry, IMU, detections) |
| **Read Path** | Zero-copy view via `SpmcViewGuard` (`get_view` / `try_get_view`) | Copies into a pre-allocated NumPy array (`read` / `try_read`) |
| **Consumer Isolation** | Writable mmap required for atomic slot refcounting (`SlotHeader.state`) | Read-only `O_RDONLY` / `Mmap` mapping on `create=False` |
| **Writer Behavior** | Claims an unreferenced slot (or reclaims stale dead-writer slots); returns `False` if none is available | Overwrites in place, tracks `writer_pid`, and increments sequence counter |
| **Reader Safety** | Reference count (`READER_INC`) + Python buffer-export tracking (`__getbuffer__`/`__releasebuffer__`) | Retries on odd/changed sequence numbers; detects dead writers via `kill(pid, 0)` |
| **Timestamps** | `CLOCK_MONOTONIC` (seconds) | `CLOCK_MONOTONIC` (seconds) |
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
    writer.close()
    writer.unlink()
```

**Consumer**

```python
import numpy as np
import easy_buffers as eb

reader = eb.SpmcBuffer(
    "camera_stream",
    shape=(1080, 1920, 3),
    dtype_num=np.dtype(np.uint8).num,
    create=False,
)

try:
    while True:
        view = reader.try_get_view(timeout_ms=10.0)
        if view is None:
            # No frame written yet or timeout elapsed
            continue
        with view:
            frame = np.frombuffer(view, dtype=np.uint8).reshape((1080, 1920, 3))
            _ = view.frame_id, view.generation, view.timestamp
finally:
    reader.close()
```

> **Note:** `SpmcViewGuard` tracks active Python buffer exports (`__getbuffer__` / `__releasebuffer__`). If a NumPy view or `memoryview` outlives the `with` block, the slot remains locked until the last exported buffer is released.

### `SeqlockBuffer` (In-Place Low-Latency Buffer)

**Producer**

```python
import time
import numpy as np
import easy_buffers as eb

writer = eb.SeqlockBuffer(
    "drone_telemetry",
    shape=(1, 4, 1),
    dtype_num=np.dtype(np.float32).num,
    create=True,
)

try:
    while True:
        state = np.array([[[0.1], [-0.2], [1.5], [120.5]]], dtype=np.float32)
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

reader = eb.SeqlockBuffer(
    "drone_telemetry",
    shape=(1, 4, 1),
    dtype_num=np.dtype(np.float32).num,
    create=False,
)
out = np.zeros((1, 4, 1), dtype=np.float32)

try:
    while True:
        # Completely non-blocking, sleep-free read:
        if reader.try_read(out):
            _ = out
        # Or wait up to timeout_ms with progressive backoff:
        # if reader.read(out, timeout_ms=10.0):
        #     _ = out
finally:
    reader.close()
```

## Safety & Crash Recovery

* **SHM Name Sanitization:** Names must be single path components under `/dev/shm` (an optional single leading `/` is stripped; empty names, `.`, `..`, `/`, `\`, and `\0` are rejected with `ValueError`).
* **Header Validation:** Both buffers validate `dtype`, `shape` (when provided on open), `slot_count` (`2..=256` for SPMC), and use checked arithmetic on all size calculations to prevent panics or integer overflows on corrupted headers.
* **Dead-Writer Detection & Recovery:** Both buffers store the writer PID in the shared header. If a writer is terminated (`SIGKILL`) while holding a lock/odd sequence, readers fail fast with `RuntimeError` instead of hanging indefinitely, and a subsequent writer can recover the stuck state.
* **Read-Only Consumers (`SeqlockBuffer`):** Consumers opened with `create=False` map SHM strictly read-only (`O_RDONLY` + `Mmap`). Calling `write()` on a consumer raises `PermissionError`.

## Requirements & Notes

* **Platform:** Linux (`/dev/shm` and POSIX `clock_gettime` with `CLOCK_MONOTONIC`).
* **Toolchain:** Rust (`cargo`), Python 3.8+, NumPy, and `maturin` (for Python bindings).
* **Type Stubs:** Keep `easy_buffers.pyi` in the repository so editors and type checkers pick up class signatures and properties.
