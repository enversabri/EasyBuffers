import time
import numpy as np
import pytest
import easy_buffers as eb


def _cleanup_shm(name: str) -> None:
    clean = name.lstrip("/")
    try:
        eb.SeqlockBuffer(clean, create=False).unlink()
    except FileNotFoundError:
        pass


def test_seqlock_errors_and_roundtrip():
    name = "pytest_seq_rt"
    _cleanup_shm(name)

    # Olmayan SHM -> FileNotFoundError
    with pytest.raises(FileNotFoundError):
        eb.SeqlockBuffer(name, create=False)

    w = eb.SeqlockBuffer(name, shape=(16, 16, 3), dtype_num=np.dtype(np.uint8).num, create=True)
    r = eb.SeqlockBuffer(name, create=False)

    # Yanlış boyut -> ValueError
    with pytest.raises(ValueError):
        w.write(np.zeros((8, 8, 3), dtype=np.uint8))

    out_wrong = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        r.read(out_wrong, timeout_ms=50.0)

    # C-contiguous olmayan dizi -> ValueError
    non_contig = np.zeros((16, 32, 3), dtype=np.uint8)[:, ::2, :]
    assert not non_contig.flags["C_CONTIGUOUS"]
    with pytest.raises(ValueError):
        w.write(non_contig)

    src = np.full((16, 16, 3), 123, dtype=np.uint8)
    out = np.zeros((16, 16, 3), dtype=np.uint8)
    # Salt-okunur okuyucu yazamamalı
    with pytest.raises(PermissionError):
        r.write(src)

    # Salt-okunur hedef NumPy dizisi -> ValueError
    ro_out = np.zeros((16, 16, 3), dtype=np.uint8)
    ro_out.setflags(write=False)
    with pytest.raises(ValueError):
        r.try_read(ro_out)
    with pytest.raises(ValueError):
        r.read(ro_out, timeout_ms=10.0)

    # Geçersiz timeout_ms -> ValueError
    with pytest.raises(ValueError):
        r.read(out, timeout_ms=-1.0)
    with pytest.raises(ValueError):
        r.read(out, timeout_ms=float("inf"))

    w.write(src)
    assert r.try_read(out)
    assert np.array_equal(src, out)
    out.fill(0)
    assert r.read(out, timeout_ms=100.0)
    assert np.array_equal(src, out)
    assert w.is_alive(2.0)

    r.close()
    w.close()

    # Kapatılmış buffer'a erişim -> RuntimeError
    with pytest.raises(RuntimeError):
        w.write(src)

    w.unlink()
    with pytest.raises(FileNotFoundError):
        eb.SeqlockBuffer(name, create=False)


def test_spmc_guard_release_and_slot_reuse():
    name = "pytest_spmc_guard"
    _cleanup_shm(name)

    with pytest.raises(FileNotFoundError):
        eb.SpmcBuffer(name, create=False)

    # 2 slotlu SPMC: 1 slot "newest", 1 slot kilitlenince yeni yazma için boş slot kalmaz
    w = eb.SpmcBuffer(name, shape=(8, 8, 1), dtype_num=np.dtype(np.uint8).num, slot_count=2, create=True)
    r = eb.SpmcBuffer(name, slot_count=2, create=False)

    f1 = np.full((8, 8, 1), 10, dtype=np.uint8)
    f2 = np.full((8, 8, 1), 20, dtype=np.uint8)
    f3 = np.full((8, 8, 1), 30, dtype=np.uint8)

    # İlk write() yapılmadan try_get_view None dönmeli
    assert r.try_get_view(timeout_ms=5.0) is None

    assert w.write(f1)
    with r.get_view() as v1:
        arr1 = np.frombuffer(v1, dtype=np.uint8).reshape((8, 8, 1))
        assert np.array_equal(arr1, f1)

        # f2 yazılınca v1 eski slotu kilitli tutuyor, f2 en güncel oluyor
        assert w.write(f2)
        # Artık boş slot kalmadığı için f3 drop edilmeli (False)
        assert not w.write(f3)

    # arr1 hala yaşadığı için slot serbest bırakılmamalı!
    assert not w.write(f3)
    del arr1

    # Buffer referansı silindikten sonra kilit kalkmalı ve yeni yazma başarılı olmalı
    time.sleep(0.001)
    assert w.write(f3)

    with r.get_view() as v3:
        arr3 = np.frombuffer(v3, dtype=np.uint8).reshape((8, 8, 1))
        assert np.array_equal(arr3, f3)

    r.close()
    w.close()
    w.unlink()