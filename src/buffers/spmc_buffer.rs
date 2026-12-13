use memmap2::MmapMut;
use std::fs::OpenOptions;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::dtype::DType;
use crate::error::BufferError;
use crate::header::CommonHeader;

const WRITER_BIT: u32 = 1;
const READER_INC: u32 = 2;

#[repr(C, align(64))]
pub struct GlobalHeader {
    pub common: CommonHeader,
    pub newest_tagged: AtomicU64,
    pub global_frame_id: AtomicU64,
    pub slot_count: u32,
}

#[repr(C, align(64))]
pub struct SlotHeader {
    pub generation: u64,
    pub timestamp: f64,
    pub frame_id: u64,
    pub state: AtomicU32,
}

pub struct SpmcViewGuard {
    _mmap_arc: Arc<MmapMut>,
    slot_header_ptr: *mut SlotHeader,
    data_ptr: *const u8,
    released: bool,
    pub data_bytes: usize,
    pub generation: u64,
    pub timestamp: f64,
    pub frame_id: u64,
}

unsafe impl Send for SpmcViewGuard {}

impl SpmcViewGuard {
    pub fn as_slice(&self) -> &[u8] {
        assert!(!self.released, "SpmcViewGuard already released");
        unsafe { std::slice::from_raw_parts(self.data_ptr, self.data_bytes) }
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.data_ptr
    }

    pub fn is_released(&self) -> bool {
        self.released
    }

    pub fn release(&mut self) {
        if !self.released {
            unsafe {
                (*self.slot_header_ptr)
                    .state
                    .fetch_sub(READER_INC, Ordering::Release);
            }
            self.released = true;
        }
    }
}

impl Drop for SpmcViewGuard {
    fn drop(&mut self) {
        self.release();
    }
}

pub struct SpmcBuffer {
    name: String,
    mmap: Arc<MmapMut>,
    data_bytes: usize,
    slot_stride: usize,
    max_slot_count: usize,
}

impl SpmcBuffer {
    fn get_slot_ptr(&self, slot_idx: usize) -> (*mut SlotHeader, *mut u8) {
        Self::slot_ptr_from_base(self.mmap.as_ptr() as usize, self.slot_stride, slot_idx)
    }

    fn global_header(&self) -> *mut GlobalHeader {
        self.mmap.as_ptr() as *mut GlobalHeader
    }

    fn slot_ptr_from_base(
        base_addr: usize,
        slot_stride: usize,
        slot_idx: usize,
    ) -> (*mut SlotHeader, *mut u8) {
        let base_ptr = base_addr as *mut u8;
        let global_offset = size_of::<GlobalHeader>();
        let slot_base = unsafe { base_ptr.add(global_offset + (slot_idx * slot_stride)) };
        let header_ptr = slot_base as *mut SlotHeader;
        let data_ptr = unsafe { slot_base.add(size_of::<SlotHeader>()) };
        (header_ptr, data_ptr)
    }

    pub fn new(
        name: String,
        shape: Option<(u32, u32, u16)>,
        dtype: Option<DType>,
        slot_count: usize,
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

        let global_hdr_size = size_of::<GlobalHeader>();

        if create {
            if !(2..=256).contains(&slot_count) {
                return Err(BufferError::InvalidArgument(
                    "slot_count 2 ile 256 arasında olmalıdır!".to_string(),
                ));
            }

            let (w, h, c) = shape.ok_or_else(|| {
                BufferError::InvalidArgument("Yaratılırken shape zorunludur!".to_string())
            })?;
            let dtype = dtype.ok_or_else(|| {
                BufferError::InvalidArgument("Yaratılırken dtype zorunludur!".to_string())
            })?;

            let data_bytes = (w as usize)
                .checked_mul(h as usize)
                .and_then(|x| x.checked_mul(c as usize))
                .and_then(|x| x.checked_mul(dtype.item_size()))
                .ok_or_else(|| {
                    BufferError::InvalidArgument("Shape çarpımı taşmaya neden oldu!".to_string())
                })?;

            let raw_slot_size = size_of::<SlotHeader>() + data_bytes;
            let slot_stride = (raw_slot_size + 63) & !63;
            let total_size = global_hdr_size + (slot_count * slot_stride);

            file.set_len(total_size as u64)
                .map_err(|e| BufferError::Io(format!("SHM boyutu ayarlanamadı: {}", e)))?;

            let mut mmap = unsafe {
                MmapMut::map_mut(&file)
                    .map_err(|e| BufferError::Io(format!("mmap başarısız: {}", e)))?
            };
            let global_hdr = mmap.as_mut_ptr() as *mut GlobalHeader;

            unsafe {
                (*global_hdr).newest_tagged.store(0, Ordering::Release);
                (*global_hdr).global_frame_id.store(0, Ordering::Release);
                (*global_hdr).slot_count = slot_count as u32;
                (*global_hdr).common.timestamp.store(0, Ordering::Relaxed);
                (*global_hdr).common.frame_id.store(0, Ordering::Relaxed);
                (*global_hdr).common.width = w;
                (*global_hdr).common.height = h;
                (*global_hdr).common.channels = c;
                (*global_hdr).common.dtype = dtype as u16;

                for i in 0..slot_count {
                    let (hdr, _) = Self::slot_ptr_from_base(mmap.as_ptr() as usize, slot_stride, i);
                    (*hdr).state.store(0, Ordering::Release);
                    (*hdr).generation = 0;
                    (*hdr).timestamp = 0.0;
                    (*hdr).frame_id = 0;
                }
            }

            Ok(Self {
                name,
                mmap: Arc::new(mmap),
                data_bytes,
                slot_stride,
                max_slot_count: slot_count,
            })
        } else {
            let actual_size = file
                .metadata()
                .map_err(|e| BufferError::Io(format!("SHM metadata okunamadı: {}", e)))?
                .len() as usize;

            if actual_size < global_hdr_size {
                return Err(BufferError::InvalidArgument(
                    "SHM dosyası header boyutundan küçük!".to_string(),
                ));
            }

            let mmap = unsafe {
                MmapMut::map_mut(&file)
                    .map_err(|e| BufferError::Io(format!("mmap başarısız: {}", e)))?
            };
            let global_hdr = mmap.as_ptr() as *const GlobalHeader;

            let data_bytes = unsafe { (*global_hdr).common.data_bytes() };
            let header_slot_count = unsafe { (*global_hdr).slot_count as usize };
            let raw_slot_size = size_of::<SlotHeader>() + data_bytes;
            let slot_stride = (raw_slot_size + 63) & !63;
            let expected_size = global_hdr_size + (header_slot_count * slot_stride);

            if actual_size < expected_size {
                return Err(BufferError::InvalidArgument(format!(
                    "SHM dosya boyutu çok küçük! Beklenen: {}, Mevcut: {}",
                    expected_size, actual_size
                )));
            }

            Ok(Self {
                name,
                mmap: Arc::new(mmap),
                data_bytes,
                slot_stride,
                max_slot_count: header_slot_count,
            })
        }
    }

    pub fn write(&mut self, data: &[u8]) -> Result<bool, BufferError> {
        if data.len() != self.data_bytes {
            return Err(BufferError::InvalidArgument(format!(
                "Boyut uyuşmazlığı! Beklenen: {} bayt, Gelen: {} bayt",
                self.data_bytes,
                data.len()
            )));
        }

        let global_hdr = self.global_header();
        let mut retry_count = 0;
        let max_retries = 3;

        let (slot_idx, valid_current_tagged) = loop {
            let current_tagged = unsafe { (*global_hdr).newest_tagged.load(Ordering::Acquire) };
            let newest_slot = (current_tagged & 0xFF) as usize;

            let mut target_slot = None;
            let mut oldest_gen = u64::MAX;

            for i in 0..self.max_slot_count {
                if i == newest_slot {
                    continue;
                }

                let (slot_hdr, _) = self.get_slot_ptr(i);

                if unsafe { (*slot_hdr).state.load(Ordering::Acquire) } == 0 {
                    let current_gen = unsafe { (*slot_hdr).generation };
                    if current_gen < oldest_gen {
                        oldest_gen = current_gen;
                        target_slot = Some(i);
                    }
                }
            }

            match target_slot {
                Some(idx) => {
                    let (slot_hdr, _) = self.get_slot_ptr(idx);
                    let cas_result = unsafe {
                        (*slot_hdr).state.compare_exchange(
                            0,
                            WRITER_BIT,
                            Ordering::AcqRel,
                            Ordering::Relaxed,
                        )
                    };

                    if cas_result.is_ok() {
                        break (idx, current_tagged);
                    } else {
                        retry_count += 1;
                        if retry_count >= max_retries {
                            return Ok(false);
                        }
                        std::hint::spin_loop();
                    }
                }
                None => return Ok(false),
            }
        };

        let (slot_hdr, dest_ptr) = self.get_slot_ptr(slot_idx);
        let next_frame = unsafe {
            (*global_hdr)
                .global_frame_id
                .fetch_add(1, Ordering::Relaxed)
        } + 1;
        let next_gen = (valid_current_tagged >> 8) + 1;

        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), dest_ptr, self.data_bytes);
            (*slot_hdr).timestamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs_f64();
            (*slot_hdr).frame_id = next_frame;
            (*slot_hdr).generation = next_gen;
        }

        let new_tagged = (next_gen << 8) | (slot_idx as u64);
        unsafe {
            (*global_hdr)
                .newest_tagged
                .store(new_tagged, Ordering::Release);
            (*slot_hdr).state.fetch_and(!WRITER_BIT, Ordering::Release);
        }

        Ok(true)
    }

    pub fn get_view(&self) -> SpmcViewGuard {
        let base_addr = self.mmap.as_ptr() as usize;
        let slot_stride = self.slot_stride;
        let global_hdr = base_addr as *mut GlobalHeader;

        let slot_idx = loop {
            let tagged = unsafe { (*global_hdr).newest_tagged.load(Ordering::Acquire) };
            let idx = (tagged & 0xFF) as usize;
            let (slot_hdr, _) = Self::slot_ptr_from_base(base_addr, slot_stride, idx);

            let state_prev = unsafe { (*slot_hdr).state.fetch_add(READER_INC, Ordering::AcqRel) };

            if (state_prev & WRITER_BIT) != 0 {
                unsafe { (*slot_hdr).state.fetch_sub(READER_INC, Ordering::Release) };
                std::hint::spin_loop();
                continue;
            }

            let check_tagged = unsafe { (*global_hdr).newest_tagged.load(Ordering::Acquire) };
            if tagged == check_tagged {
                break idx;
            } else {
                unsafe { (*slot_hdr).state.fetch_sub(READER_INC, Ordering::Release) };
                std::hint::spin_loop();
            }
        };

        let (slot_hdr, data_ptr) = self.get_slot_ptr(slot_idx);

        SpmcViewGuard {
            _mmap_arc: Arc::clone(&self.mmap),
            slot_header_ptr: slot_hdr,
            data_ptr,
            data_bytes: self.data_bytes,
            generation: unsafe { (*slot_hdr).generation },
            timestamp: unsafe { (*slot_hdr).timestamp },
            frame_id: unsafe { (*slot_hdr).frame_id },
            released: false,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn data_bytes(&self) -> usize {
        self.data_bytes
    }

    pub fn unlink(&self) -> Result<(), BufferError> {
        let path = format!("/dev/shm/{}", self.name.trim_start_matches('/'));
        std::fs::remove_file(&path)
            .map_err(|e| BufferError::Io(format!("SHM silinemedi '{}': {}", path, e)))
    }
}
