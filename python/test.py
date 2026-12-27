import numpy as np
import easy_buffers as eb

# 1. Seqlock testi
w_seq = eb.SeqlockBuffer("py_test_seq", shape=(64, 64, 3), dtype_num=np.dtype(np.uint8).num, create=True)
r_seq = eb.SeqlockBuffer("py_test_seq", create=False)

src = np.full((64, 64, 3), 77, dtype=np.uint8)
dst = np.zeros((64, 64, 3), dtype=np.uint8)

w_seq.write(src)
assert r_seq.read(dst) and np.array_equal(src, dst)
w_seq.close()
w_seq.unlink()

# 2. SPMC zero-copy testi
w_spmc = eb.SpmcBuffer("py_test_spmc", shape=(64, 64, 3), dtype_num=np.dtype(np.uint8).num, slot_count=4, create=True)
r_spmc = eb.SpmcBuffer("py_test_spmc", create=False)

assert w_spmc.write(src)
with r_spmc.get_view() as view:
    arr = np.frombuffer(view, dtype=np.uint8).reshape((64, 64, 3))
    assert np.array_equal(src, arr)
    print(f"SPMC OK -> frame_id={view.frame_id}, gen={view.generation}")
r_spmc.close()
w_spmc.close()
w_spmc.unlink()