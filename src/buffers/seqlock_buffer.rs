use memmap2::{Mmap, MmapMut};
use std::fs::OpenOptions;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence};
use std::time::{Duration, Instant};

use crate::dtype::DType;
use crate::error::BufferError;
use crate::header::{CommonHeader, is_process_alive, shm_path};

#[repr(C, align(64))]
pub struct SeqlockHeader {
    pub common: CommonHeader,
    pub sequence: AtomicU64,
    pub writer_pid: AtomicU32,
}

enum SeqlockMapping {
    ReadWrite(MmapMut),
    ReadOnly(Mmap),
}

impl SeqlockMapping {
    fn as_ptr(&self) -> *const u8 {
        match self {
            Self::ReadWrite(m) => m.as_ptr(),
            Self::ReadOnly(m) => m.as_ptr(),
        }
    }

    fn as_mut_ptr(&mut self) -> Result<*mut u8, BufferError> {
        match self {
            Self::ReadWrite(m) => Ok(m.as_mut_ptr()),
            Self::ReadOnly(_) => Err(BufferError::ReadOnly),
        }
    }
}

struct SeqWriteGuard<'a> {
    seq: &'a AtomicU64,
    writer_pid: &'a AtomicU32,
}

impl<'a> SeqWriteGuard<'a> {
    fn new(seq: &'a AtomicU64, writer_pid: &'a AtomicU32) -> Self {
        writer_pid.store(std::process::id(), Ordering::Release);
        seq.fetch_add(1, Ordering::AcqRel);
        Self { seq, writer_pid }
    }
}

impl<'a> Drop for SeqWriteGuard<'a> {
    fn drop(&mut self) {
        self.seq.fetch_add(1, Ordering::Release);
        self.writer_pid.store(0, Ordering::Release);
    }
}

pub struct SeqlockBuffer {
    name: String,
    mmap: Option<SeqlockMapping>,
}

impl SeqlockBuffer {
    pub fn new(
        name: String,
        shape: Option<(u32, u32, u16)>,
        dtype: Option<DType>,
        create: bool,
    ) -> Result<Self, BufferError> {
        let path = shm_path(&name)?;
        let header_size = size_of::<SeqlockHeader>() as u64;

        if create {
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(&path)
                .map_err(|e| BufferError::Io(format!("SHM '{}' açılamadı: {}", path, e)))?;

            let (w, h, c) = shape.ok_or_else(|| {
                BufferError::InvalidArgument("Yaratılırken shape zorunludur!".to_string())
            })?;
            let dtype = dtype.ok_or_else(|| {
                BufferError::InvalidArgument("Yaratılırken dtype zorunludur!".to_string())
            })?;

            let bytes_u64 = (w as u64)
                .checked_mul(h as u64)
                .and_then(|x| x.checked_mul(c as u64))
                .and_then(|x| x.checked_mul(dtype.item_size() as u64))
                .ok_or_else(|| {
                    BufferError::InvalidArgument("Shape çarpımı taşmaya neden oldu!".to_string())
                })?;

            let total_len = header_size.checked_add(bytes_u64).ok_or_else(|| {
                BufferError::InvalidArgument("SHM boyutu taşmaya neden oldu!".to_string())
            })?;

            file.set_len(total_len)
                .map_err(|e| BufferError::Io(format!("SHM boyutu ayarlanamadı: {}", e)))?;

            let mut mmap = unsafe {
                MmapMut::map_mut(&file)
                    .map_err(|e| BufferError::Io(format!("mmap başarısız: {}", e)))?
            };
            let hdr_ptr = mmap.as_mut_ptr() as *mut SeqlockHeader;

            unsafe {
                (*hdr_ptr).sequence.store(0, Ordering::Relaxed);
                (*hdr_ptr).writer_pid.store(0, Ordering::Relaxed);
                (*hdr_ptr).common.timestamp.store(0, Ordering::Relaxed);
                (*hdr_ptr).common.frame_id.store(0, Ordering::Relaxed);
                (*hdr_ptr).common.width = w;
                (*hdr_ptr).common.height = h;
                (*hdr_ptr).common.channels = c;
                (*hdr_ptr).common.dtype = dtype as u16;
            }

            Ok(Self {
                name,
                mmap: Some(SeqlockMapping::ReadWrite(mmap)),
            })
        } else {
            // Salt-okunur tüketici izolasyonu: yazma izni istemeden aç ve Mmap ile eşle
            let file = OpenOptions::new().read(true).open(&path).map_err(|e| {
                if e.kind() == std::io::ErrorKind::NotFound {
                    BufferError::NotFound(format!("SHM '{}' bulunamadı: {}", path, e))
                } else {
                    BufferError::Io(format!("SHM '{}' açılamadı: {}", path, e))
                }
            })?;

            let actual_size = file
                .metadata()
                .map_err(|e| BufferError::Io(format!("SHM metadata okunamadı: {}", e)))?
                .len();

            if actual_size < header_size {
                return Err(BufferError::InvalidArgument(
                    "SHM dosyası header boyutundan küçük!".to_string(),
                ));
            }

            let mmap = unsafe {
                Mmap::map(&file).map_err(|e| BufferError::Io(format!("mmap başarısız: {}", e)))?
            };
            let header = unsafe { &*(mmap.as_ptr() as *const SeqlockHeader) };
            let (w, h, c) = header.common.shape();
            let shm_dtype = header.common.dtype()?;

            if let Some((ew, eh, ec)) = shape
                && (w, h, c) != (ew as usize, eh as usize, ec as usize)
            {
                return Err(BufferError::InvalidArgument(format!(
                    "Shape uyuşmazlığı. Beklenen: {:?}, SHM: {:?}",
                    (ew, eh, ec),
                    (w, h, c)
                )));
            }

            if let Some(expected_dtype) = dtype
                && shm_dtype != expected_dtype
            {
                return Err(BufferError::InvalidArgument(format!(
                    "DType uyuşmazlığı. Beklenen: {:?}, SHM: {:?}",
                    expected_dtype, shm_dtype
                )));
            }

            let data_bytes = header.common.data_bytes()? as u64;
            let expected_size = header_size.checked_add(data_bytes).ok_or_else(|| {
                BufferError::InvalidArgument("Header boyutu taşmaya neden oldu!".to_string())
            })?;

            if actual_size < expected_size {
                return Err(BufferError::InvalidArgument(format!(
                    "SHM dosya boyutu çok küçük! Beklenen: {}, Mevcut: {}",
                    expected_size, actual_size
                )));
            }

            Ok(Self {
                name,
                mmap: Some(SeqlockMapping::ReadOnly(mmap)),
            })
        }
    }

    pub fn write(&mut self, data: &[u8]) -> Result<(), BufferError> {
        let base_ptr = self
            .mmap
            .as_mut()
            .ok_or(BufferError::Closed)?
            .as_mut_ptr()?;
        // Shared reference to header avoids &mut aliasing with raw payload pointer and atomics.
        let header = unsafe { &*(base_ptr as *const SeqlockHeader) };

        let expected_bytes = header.common.data_bytes()?;
        if data.len() != expected_bytes {
            return Err(BufferError::InvalidArgument(format!(
                "Boyut uyuşmazlığı! Beklenen: {} bayt, Gelen: {} bayt",
                expected_bytes,
                data.len()
            )));
        }

        // Recover if a previous writer died holding an odd sequence number.
        let cur_seq = header.sequence.load(Ordering::Acquire);
        if cur_seq & 1 != 0 {
            let pid = header.writer_pid.load(Ordering::Acquire);
            if pid != 0 && is_process_alive(pid) && pid != std::process::id() {
                return Err(BufferError::Io(format!(
                    "Başka bir yazıcı (PID {pid}) şu anda aktif!"
                )));
            }
            if header
                .sequence
                .compare_exchange(
                    cur_seq,
                    cur_seq.wrapping_add(1),
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                header.writer_pid.store(0, Ordering::Release);
            }
        }

        let dest_ptr = unsafe { base_ptr.add(size_of::<SeqlockHeader>()) };

        let _guard = SeqWriteGuard::new(&header.sequence, &header.writer_pid);
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), dest_ptr, expected_bytes);
        }
        header.common.update_timestamp();
        header.common.next_frame();

        Ok(())
    }

    /// Tamamen non-blocking, uyumasız ve saat maliyetsiz tek seferlik okuma denemesi.
    pub fn try_read(&self, out: &mut [u8]) -> Result<bool, BufferError> {
        let header = self.header()?;
        let data_bytes = header.common.data_bytes()?;

        if out.len() != data_bytes {
            return Err(BufferError::InvalidArgument(format!(
                "Çıktı boyutu uyuşmuyor! Beklenen: {} bayt, Gelen: {} bayt",
                data_bytes,
                out.len()
            )));
        }

        let mmap = self.mmap.as_ref().ok_or(BufferError::Closed)?;
        let src_ptr = unsafe { mmap.as_ptr().add(size_of::<SeqlockHeader>()) };

        let seq1 = header.sequence.load(Ordering::Acquire);
        if seq1 & 1 != 0 {
            let pid = header.writer_pid.load(Ordering::Acquire);
            if pid != 0 && !is_process_alive(pid) {
                return Err(BufferError::WriterDead(format!(
                    "Seqlock yazıcısı (PID {pid}) yazım sırasında çöktü!"
                )));
            }
            return Ok(false);
        }

        unsafe {
            std::ptr::copy_nonoverlapping(src_ptr, out.as_mut_ptr(), data_bytes);
        }
        fence(Ordering::Acquire);
        let seq2 = header.sequence.load(Ordering::Relaxed);

        Ok(seq1 == seq2)
    }

    pub fn read(&self, out: &mut [u8], timeout: Duration) -> Result<bool, BufferError> {
        let header = self.header()?;
        let data_bytes = header.common.data_bytes()?;

        if out.len() != data_bytes {
            return Err(BufferError::InvalidArgument(format!(
                "Çıktı boyutu uyuşmuyor! Beklenen: {} bayt, Gelen: {} bayt",
                data_bytes,
                out.len()
            )));
        }

        let mmap = self.mmap.as_ref().ok_or(BufferError::Closed)?;
        let src_ptr = unsafe { mmap.as_ptr().add(size_of::<SeqlockHeader>()) };
        let seq_ptr = &header.sequence;

        // Instant::now() is initialized lazily only if contention occurs.
        let mut start_time: Option<Instant> = None;
        let mut spins = 0u32;

        loop {
            let seq1 = seq_ptr.load(Ordering::Acquire);
            if seq1 & 1 != 0 {
                if spins.is_multiple_of(32) {
                    let pid = header.writer_pid.load(Ordering::Acquire);
                    if pid != 0 && !is_process_alive(pid) {
                        return Err(BufferError::WriterDead(format!(
                            "Seqlock yazıcısı (PID {pid}) yazım sırasında çöktü!"
                        )));
                    }
                }
                let started = start_time.get_or_insert_with(Instant::now);
                if started.elapsed() > timeout {
                    return Ok(false);
                }
                if spins < 32 {
                    std::hint::spin_loop();
                } else if spins < 64 {
                    std::thread::yield_now();
                } else {
                    std::thread::sleep(Duration::from_micros(20));
                }
                spins += 1;
                continue;
            }

            unsafe {
                std::ptr::copy_nonoverlapping(src_ptr, out.as_mut_ptr(), data_bytes);
            }
            fence(Ordering::Acquire);
            let seq2 = seq_ptr.load(Ordering::Relaxed);

            if seq1 == seq2 {
                return Ok(true);
            }
            let started = start_time.get_or_insert_with(Instant::now);
            if started.elapsed() > timeout {
                return Ok(false);
            }
            spins += 1;
        }
    }

    pub fn header(&self) -> Result<&SeqlockHeader, BufferError> {
        let mmap = self.mmap.as_ref().ok_or(BufferError::Closed)?;
        Ok(unsafe { &*(mmap.as_ptr() as *const SeqlockHeader) })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn shape(&self) -> Result<(u32, u32, u16), BufferError> {
        let h = self.header()?;
        Ok((h.common.width, h.common.height, h.common.channels))
    }

    pub fn width(&self) -> Result<u32, BufferError> {
        Ok(self.header()?.common.width)
    }

    pub fn height(&self) -> Result<u32, BufferError> {
        Ok(self.header()?.common.height)
    }

    pub fn channels(&self) -> Result<u16, BufferError> {
        Ok(self.header()?.common.channels)
    }

    pub fn bytes(&self) -> Result<usize, BufferError> {
        self.header()?.common.data_bytes()
    }

    pub fn timestamp(&self) -> Result<f64, BufferError> {
        Ok(self.header()?.common.timestamp())
    }

    pub fn sequence(&self) -> Result<u64, BufferError> {
        Ok(self.header()?.sequence.load(Ordering::Acquire))
    }

    pub fn is_alive(&self, max_delay_secs: f64) -> Result<bool, BufferError> {
        Ok(self.header()?.common.is_alive(max_delay_secs))
    }

    pub fn close(&mut self) {
        self.mmap.take();
    }

    pub fn unlink(&self) -> Result<(), BufferError> {
        let path = shm_path(&self.name)?;
        std::fs::remove_file(&path)
            .map_err(|e| BufferError::Io(format!("SHM silinemedi '{}': {}", path, e)))
    }
}
