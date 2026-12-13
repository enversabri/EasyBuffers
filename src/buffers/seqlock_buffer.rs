use memmap2::MmapMut;
use std::fs::OpenOptions;
use std::sync::atomic::{AtomicU64, Ordering, fence};
use std::time::{Duration, Instant};

use crate::dtype::DType;
use crate::error::BufferError;
use crate::header::CommonHeader;

#[repr(C, align(64))]
pub struct SeqlockHeader {
    pub common: CommonHeader,
    pub sequence: AtomicU64,
}

struct SeqWriteGuard<'a> {
    seq_ptr: *mut AtomicU64,
    _marker: std::marker::PhantomData<&'a mut ()>,
}

impl<'a> SeqWriteGuard<'a> {
    fn new(seq_ptr: *mut AtomicU64) -> Self {
        unsafe {
            (*seq_ptr).fetch_add(1, Ordering::AcqRel);
        }
        Self {
            seq_ptr,
            _marker: std::marker::PhantomData,
        }
    }
}

impl<'a> Drop for SeqWriteGuard<'a> {
    fn drop(&mut self) {
        unsafe {
            (*self.seq_ptr).fetch_add(1, Ordering::AcqRel);
        }
    }
}

pub struct SeqlockBuffer {
    name: String,
    mmap: Option<MmapMut>,
}

impl SeqlockBuffer {
    pub fn new(
        name: String,
        shape: Option<(u32, u32, u16)>,
        dtype: Option<DType>,
        create: bool,
    ) -> Result<Self, BufferError> {
        let path = format!("/dev/shm/{}", name.trim_start_matches('/'));
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(create)
            .open(&path)
            .map_err(|e| {
                if !create && e.kind() == std::io::ErrorKind::NotFound {
                    BufferError::NotFound(format!("SHM '{}' bulunamadı: {}", path, e))
                } else {
                    BufferError::Io(format!("SHM '{}' açılamadı: {}", path, e))
                }
            })?;

        let header_size = size_of::<SeqlockHeader>() as u64;

        if create {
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

            file.set_len(header_size + bytes_u64)
                .map_err(|e| BufferError::Io(format!("SHM boyutu ayarlanamadı: {}", e)))?;

            let mut mmap = unsafe {
                MmapMut::map_mut(&file)
                    .map_err(|e| BufferError::Io(format!("mmap başarısız: {}", e)))?
            };
            let hdr_ptr = mmap.as_mut_ptr() as *mut SeqlockHeader;

            unsafe {
                (*hdr_ptr).sequence.store(0, Ordering::Relaxed);
                (*hdr_ptr).common.timestamp.store(0, Ordering::Relaxed);
                (*hdr_ptr).common.frame_id.store(0, Ordering::Relaxed);
                (*hdr_ptr).common.width = w;
                (*hdr_ptr).common.height = h;
                (*hdr_ptr).common.channels = c;
                (*hdr_ptr).common.dtype = dtype as u16;
            }

            Ok(Self {
                name,
                mmap: Some(mmap),
            })
        } else {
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
                MmapMut::map_mut(&file)
                    .map_err(|e| BufferError::Io(format!("mmap başarısız: {}", e)))?
            };
            let hdr_ptr = mmap.as_ptr() as *const SeqlockHeader;
            let (w, h, c) = unsafe { (*hdr_ptr).common.shape() };

            if let Some((ew, eh, ec)) = shape {
                if (w, h, c) != (ew as usize, eh as usize, ec as usize) {
                    return Err(BufferError::InvalidArgument(format!(
                        "Shape uyuşmazlığı. Beklenen: {:?}, SHM: {:?}",
                        (ew, eh, ec),
                        (w, h, c)
                    )));
                }
            }

            let data_bytes = unsafe { (*hdr_ptr).common.data_bytes() } as u64;
            let expected_size = header_size + data_bytes;

            if actual_size < expected_size {
                return Err(BufferError::InvalidArgument(format!(
                    "SHM dosya boyutu çok küçük! Beklenen: {}, Mevcut: {}",
                    expected_size, actual_size
                )));
            }

            Ok(Self {
                name,
                mmap: Some(mmap),
            })
        }
    }

    pub fn write(&mut self, data: &[u8]) -> Result<(), BufferError> {
        let mmap = self.mmap.as_mut().ok_or(BufferError::Closed)?;

        let base_ptr = mmap.as_mut_ptr();
        let hdr_ptr = base_ptr as *mut SeqlockHeader;
        let header = unsafe { &mut *hdr_ptr };

        let expected_bytes = header.common.data_bytes();
        if data.len() != expected_bytes {
            return Err(BufferError::InvalidArgument(format!(
                "Boyut uyuşmazlığı! Beklenen: {} bayt, Gelen: {} bayt",
                expected_bytes,
                data.len()
            )));
        }

        let seq_ptr = &mut header.sequence as *mut AtomicU64;
        let dest_ptr = unsafe { base_ptr.add(size_of::<SeqlockHeader>()) };

        let _guard = SeqWriteGuard::new(seq_ptr);
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), dest_ptr, expected_bytes);
        }
        header.common.update_timestamp();
        header.common.next_frame();

        Ok(())
    }

    pub fn read(&self, out: &mut [u8], timeout: Duration) -> Result<bool, BufferError> {
        let header = self.header()?;
        let data_bytes = header.common.data_bytes();

        if out.len() != data_bytes {
            return Err(BufferError::InvalidArgument(format!(
                "Çıktı boyutu uyuşmuyor! Beklenen: {} bayt, Gelen: {} bayt",
                data_bytes,
                out.len()
            )));
        }

        let mmap = self.mmap.as_ref().ok_or(BufferError::Closed)?;
        let base_ptr = mmap.as_ptr();
        let seq_ptr = &header.sequence;
        let src_ptr = unsafe { base_ptr.add(size_of::<SeqlockHeader>()) };

        let start_time = Instant::now();
        let mut spins = 0u32;

        loop {
            let seq1 = seq_ptr.load(Ordering::Acquire);
            if seq1 & 1 != 0 {
                if start_time.elapsed() > timeout {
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
            if start_time.elapsed() > timeout {
                return Ok(false);
            }
            spins += 1;
        }
    }

    pub fn header(&self) -> Result<&SeqlockHeader, BufferError> {
        let mmap = self.mmap.as_ref().ok_or(BufferError::Closed)?;
        Ok(unsafe { &*(mmap.as_ptr() as *const SeqlockHeader) })
    }

    pub fn header_mut(&mut self) -> Result<&mut SeqlockHeader, BufferError> {
        let mmap = self.mmap.as_mut().ok_or(BufferError::Closed)?;
        Ok(unsafe { &mut *(mmap.as_mut_ptr() as *mut SeqlockHeader) })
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
        Ok(self.header()?.common.data_bytes())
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
        let path = format!("/dev/shm/{}", self.name.trim_start_matches('/'));
        std::fs::remove_file(&path)
            .map_err(|e| BufferError::Io(format!("SHM silinemedi '{}': {}", path, e)))
    }
}
