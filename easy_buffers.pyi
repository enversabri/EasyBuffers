from typing import Any, Optional, Tuple
import numpy as np

class SpmcViewGuard:
    """
    SPMC tamponundan kopyalama yapmadan (zero-copy) veri okumak için context manager.
    Buffer protokolünü destekler; doğrudan memoryview veya np.frombuffer(view, ...) ile kullanılabilir.
    """
    @property
    def data_bytes(self) -> int:
        """Görünümdeki (view) toplam bayt sayısı."""
        ...

    @property
    def generation(self) -> int:
        """Bu slotun jenerasyon (yazılma sırası) numarası."""
        ...

    @property
    def timestamp(self) -> float:
        """Verinin yazıldığı anki CLOCK_MONOTONIC zaman damgası (saniye)."""
        ...

    @property
    def frame_id(self) -> int:
        """Bu veriye ait ardışık kare (frame) kimliği."""
        ...

    def __enter__(self) -> "SpmcViewGuard": ...
    def __exit__(
        self,
        exc_type: Optional[Any] = None,
        exc_val: Optional[Any] = None,
        exc_tb: Optional[Any] = None,
    ) -> bool: ...

class SpmcBuffer:
    """
    SPMC (Single Producer Multiple Consumer) mimarisiyle çalışan çoklu slotlu paylaşımlı bellek tamponu.
    Büyük veriler (görüntü, tensör vb.) için zero-copy okuma sağlar.
    """
    @property
    def name(self) -> str:
        """/dev/shm altında açılan paylaşımlı belleğin ismi."""
        ...

    @property
    def bytes(self) -> int:
        """Payload'ın toplam bayt boyutu."""
        ...

    def __init__(
        self,
        name: str,
        shape: Optional[Tuple[int, int, int]] = None,
        dtype_num: Optional[int] = None,
        slot_count: int = 5,
        create: bool = False,
    ) -> None:
        """
        Yeni bir SPMC çoklu-tamponu (multi-buffer) oluşturur veya var olana bağlanır.
        """
        ...

    def write(self, array: np.ndarray) -> bool:
        """
        Yeni bir C-contiguous (ardışık) NumPy dizisini boş bir slota yazar.
        Uygun (boş) slot bulunamazsa yazmaz ve False döner (frame drop).
        """
        ...

    def try_get_view(self, timeout_ms: float = 0.0) -> Optional[SpmcViewGuard]:
        """
        Belirtilen süre içinde güncel tamponun kilitli görünümünü döndürür.
        Henüz veri yazılmadıysa veya timeout dolarsa None döner.
        """
        ...

    def get_view(self) -> SpmcViewGuard:
        """
        Tamamen kopyalamasız (zero-copy) işlem yapmak için güncel tamponun kilitli görünümünü döndürür.
        Henüz veri yazılmadıysa veya yazıcı çökmüşse/timeout dolarsa hata fırlatır.
        """
        ...

    def close(self) -> None:
        """Bellek eşlemesini (mmap) kapatır ve kaynakları serbest bırakır."""
        ...

    def unlink(self) -> None:
        """Bağlı olan /dev/shm altındaki paylaşımlı bellek dosyasını sistemden siler."""
        ...
    

class SeqlockBuffer:
    """
    Sıralı Kilit (Sequence Lock) mantığıyla çalışan paylaşımlı bellek tamponu.
    Sensör verileri ve küçük state bilgileri gibi hızlı değişen küçük veriler için in-place yazma sağlar.
    """
    @property
    def name(self) -> str:
        """/dev/shm altında açılan paylaşımlı belleğin ismi."""
        ...

    @property
    def shape(self) -> Tuple[int, int, int]:
        """Bellekteki verinin (Genişlik, Yükseklik, Kanal) boyut bilgisi."""
        ...

    @property
    def width(self) -> int:
        """Verinin genişliği (width)."""
        ...

    @property
    def height(self) -> int:
        """Verinin yüksekliği (height)."""
        ...

    @property
    def channels(self) -> int:
        """Verinin kanal sayısı (channels)."""
        ...

    @property
    def bytes(self) -> int:
        """Payload'ın toplam bayt boyutu."""
        ...

    def __init__(
        self,
        name: str,
        shape: Optional[Tuple[int, int, int]] = None,
        dtype_num: Optional[int] = None,
        create: bool = False,
    ) -> None:
        """
        Yeni bir SeqLock paylaşımlı bellek tamponu oluşturur veya var olana bağlanır.
        """
        ...

    def timestamp(self) -> float:
        """Paylaşılan en son verinin zaman damgasını döndürür."""
        ...

    def sequence(self) -> int:
        """Şu anki SeqLock ardışıklık numarasını döndürür (tek sayılar yazım işlemini belirtir)."""
        ...

    def is_alive(self, max_delay_secs: float) -> bool:
        """Verinin güncel olup olmadığını belirtilen gecikme süresine göre kontrol eder."""
        ...

    def close(self) -> None:
        """Bellek eşlemesini (mmap) kapatır ve kaynakları serbest bırakır."""
        ...

    def unlink(self) -> None:
        """Bağlı olan /dev/shm altındaki paylaşımlı bellek dosyasını sistemden siler."""
        ...

    def try_read(self, out_array: np.ndarray) -> bool:
        """
        Uyumasız, non-blocking ve saat maliyetsiz tek seferlik okuma denemesi yapar.
        Yazım sürüyorsa veya okuma sırasında değişirse False döner.
        """
        ...

    def read(self, out_array: np.ndarray, timeout_ms: float = 1000.0) -> bool:
        """
        Paylaşımlı bellekten veriyi güvenli bir şekilde (torn-read olmadan) okur.
        Hedef NumPy dizisinin (out_array) önceden bellekte ayrılmış olması gerekir.
        """
        ...

    def write(self, array: np.ndarray) -> None:
        """
        C-contiguous bir NumPy dizisini paylaşımlı belleğe in-place yazar.
        """
        ...