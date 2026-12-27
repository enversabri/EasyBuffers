use memmap2::MmapMut;
use std::fs::OpenOptions;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::dtype::DType;
use crate::error::BufferError;
use crate::header::{CommonHeader, is_process_alive, shm_path};

const WRITER_BIT: u32 = 1;
const READER_INC: u32 = 2;

#[repr(C, align(64))]
pub struct GlobalHeader {
    pub common: CommonHeader,
    pub newest_tagged: AtomicU64,
    pub global_frame_id: AtomicU64,
    pub writer_pid: AtomicU32,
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
    // Readers must update SlotHeader.state atomically for zero-copy refcounting, so
    // the shared mapping remains writable for slot headers.
    mmap: Option<Arc<MmapMut>>,
    data_bytes: usize,
    slot_stride: usize,
    max_slot_count: usize,
}

impl SpmcBuffer {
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

    fn compute_layout(data_bytes: usize, slot_count: usize) -> Result<(usize, usize), BufferError> {
        let raw_slot_size = size_of::<SlotHeader>()
            .checked_add(data_bytes)
            .ok_or_else(|| {
                BufferError::InvalidArgument("Slot boyutu taşmaya neden oldu!".to_string())
            })?;
        let slot_stride = raw_slot_size
            .checked_add(63)
            .map(|v| v & !63)
            .ok_or_else(|| {
                BufferError::InvalidArgument("Slot stride taşmaya neden oldu!".to_string())
            })?;
        let total_slots_bytes = slot_count.checked_mul(slot_stride).ok_or_else(|| {
            BufferError::InvalidArgument("Toplam slot boyutu taşmaya neden oldu!".to_string())
        })?;
        let total_size = size_of::<GlobalHeader>()
            .checked_add(total_slots_bytes)
            .ok_or_else(|| {
                BufferError::InvalidArgument("Toplam SHM boyutu taşmaya neden oldu!".to_string())
            })?;
        Ok((slot_stride, total_size))
    }

    pub fn new(
        name: String,
        shape: Option<(u32, u32, u16)>,
        dtype: Option<DType>,
        slot_count: usize,
        create: bool,
    ) -> Result<Self, BufferError> {
        let path = shm_path(&name)?;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(create)
            .truncate(false)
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

            let (slot_stride, total_size) = Self::compute_layout(data_bytes, slot_count)?;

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
                (*global_hdr)
                    .writer_pid
                    .store(std::process::id(), Ordering::Release);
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
                mmap: Some(Arc::new(mmap)),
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
            let global_hdr = unsafe { &*(mmap.as_ptr() as *const GlobalHeader) };

            let (w, h, c) = global_hdr.common.shape();
            let shm_dtype = global_hdr.common.dtype()?;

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

            let data_bytes = global_hdr.common.data_bytes()?;
            let header_slot_count = global_hdr.slot_count as usize;
            if !(2..=256).contains(&header_slot_count) {
                return Err(BufferError::InvalidArgument(format!(
                    "SHM header'ında geçersiz slot_count: {header_slot_count}"
                )));
            }

            let (slot_stride, expected_size) = Self::compute_layout(data_bytes, header_slot_count)?;

            if actual_size < expected_size {
                return Err(BufferError::InvalidArgument(format!(
                    "SHM dosya boyutu çok küçük! Beklenen: {}, Mevcut: {}",
                    expected_size, actual_size
                )));
            }

            Ok(Self {
                name,
                mmap: Some(Arc::new(mmap)),
                data_bytes,
                slot_stride,
                max_slot_count: header_slot_count,
            })
        }
    }

    pub fn write(&mut self, data: &[u8]) -> Result<bool, BufferError> {
        let mmap = self.mmap.as_ref().ok_or(BufferError::Closed)?;
        if data.len() != self.data_bytes {
            return Err(BufferError::InvalidArgument(format!(
                "Boyut uyuşmazlığı! Beklenen: {} bayt, Gelen: {} bayt",
                self.data_bytes,
                data.len()
            )));
        }

        let base_addr = mmap.as_ptr() as usize;
        let global_hdr = unsafe { &*(base_addr as *const GlobalHeader) };
        let my_pid = std::process::id();
        let prev_writer_pid = global_hdr.writer_pid.load(Ordering::Acquire);
        if prev_writer_pid != my_pid {
            if prev_writer_pid != 0 && is_process_alive(prev_writer_pid) {
                return Err(BufferError::Io(format!(
                    "Başka bir SPMC yazıcısı (PID {prev_writer_pid}) şu anda aktif!"
                )));
            }
            // Clear any WRITER_BIT left behind by the dead writer across all slots
            // (including newest_slot, whose data was committed before newest_tagged updated).
            for i in 0..self.max_slot_count {
                let (slot_hdr, _) = Self::slot_ptr_from_base(base_addr, self.slot_stride, i);
                let state = unsafe { (*slot_hdr).state.load(Ordering::Acquire) };
                if (state & WRITER_BIT) != 0 {
                    unsafe {
                        (*slot_hdr).state.fetch_and(!WRITER_BIT, Ordering::AcqRel);
                    }
                }
            }
            global_hdr.writer_pid.store(my_pid, Ordering::Release);
        }

        let mut retry_count = 0;
        let max_retries = 3;

        let (slot_idx, valid_current_tagged) = loop {
            let current_tagged = global_hdr.newest_tagged.load(Ordering::Acquire);
            let newest_slot = (current_tagged & 0xFF) as usize;

            let mut target_slot = None;
            let mut oldest_gen = u64::MAX;

            for i in 0..self.max_slot_count {
                if i == newest_slot {
                    continue;
                }

                let (slot_hdr, _) = Self::slot_ptr_from_base(base_addr, self.slot_stride, i);
                let state = unsafe { (*slot_hdr).state.load(Ordering::Acquire) };

                if state == 0 {
                    let current_gen = unsafe { (*slot_hdr).generation };
                    if current_gen < oldest_gen {
                        oldest_gen = current_gen;
                        target_slot = Some(i);
                    }
                }
            }

            match target_slot {
                Some(idx) => {
                    let (slot_hdr, _) = Self::slot_ptr_from_base(base_addr, self.slot_stride, idx);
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

        let (slot_hdr, dest_ptr) = Self::slot_ptr_from_base(base_addr, self.slot_stride, slot_idx);
        let next_frame = global_hdr.global_frame_id.fetch_add(1, Ordering::Relaxed) + 1;
        let next_gen = (valid_current_tagged >> 8) + 1;
        let ts = CommonHeader::get_monotonic_time();

        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), dest_ptr, self.data_bytes);
            (*slot_hdr).timestamp = ts;
            (*slot_hdr).frame_id = next_frame;
            (*slot_hdr).generation = next_gen;
        }
        global_hdr.common.set_timestamp(ts);

        let new_tagged = (next_gen << 8) | (slot_idx as u64);
        global_hdr
            .newest_tagged
            .store(new_tagged, Ordering::Release);
        unsafe {
            (*slot_hdr).state.fetch_and(!WRITER_BIT, Ordering::Release);
        }

        Ok(true)
    }

    /// Belirtilen süre içinde en güncel slotun zero-copy görünümünü alır.
    /// Henüz hiç veri yazılmadıysa (generation == 0) veya timeout dolarsa `Ok(None)` döner.
    pub fn try_get_view(&self, timeout: Duration) -> Result<Option<SpmcViewGuard>, BufferError> {
        let mmap = self.mmap.as_ref().ok_or(BufferError::Closed)?;
        let base_addr = mmap.as_ptr() as usize;
        let slot_stride = self.slot_stride;
        let global_hdr = unsafe { &*(base_addr as *const GlobalHeader) };

        let mut start_time: Option<Instant> = None;
        let mut spins = 0u32;

        let slot_idx = loop {
            let tagged = global_hdr.newest_tagged.load(Ordering::Acquire);
            let generation = tagged >> 8;
            if generation == 0 {
                return Ok(None);
            }

            let idx = (tagged & 0xFF) as usize;
            if idx >= self.max_slot_count {
                return Err(BufferError::InvalidArgument(format!(
                    "SHM header'ında geçersiz slot indeksi: {idx}"
                )));
            }

            let (slot_hdr, _) = Self::slot_ptr_from_base(base_addr, slot_stride, idx);
            let state_prev = unsafe { (*slot_hdr).state.fetch_add(READER_INC, Ordering::AcqRel) };

            if (state_prev & WRITER_BIT) != 0 {
                unsafe { (*slot_hdr).state.fetch_sub(READER_INC, Ordering::Release) };
                if spins.is_multiple_of(32) {
                    let pid = global_hdr.writer_pid.load(Ordering::Acquire);
                    if pid != 0 && !is_process_alive(pid) {
                        return Err(BufferError::WriterDead(format!(
                            "SPMC yazıcısı (PID {pid}) slot {idx} yazılırken çöktü!"
                        )));
                    }
                }
                if timeout.is_zero() {
                    return Ok(None);
                }
                let started = start_time.get_or_insert_with(Instant::now);
                if started.elapsed() > timeout {
                    return Ok(None);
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

            let check_tagged = global_hdr.newest_tagged.load(Ordering::Acquire);
            if tagged == check_tagged {
                break idx;
            } else {
                unsafe { (*slot_hdr).state.fetch_sub(READER_INC, Ordering::Release) };
                if timeout.is_zero() {
                    return Ok(None);
                }
                let started = start_time.get_or_insert_with(Instant::now);
                if started.elapsed() > timeout {
                    return Ok(None);
                }
                spins += 1;
                std::hint::spin_loop();
            }
        };

        let (slot_hdr, data_ptr) = Self::slot_ptr_from_base(base_addr, slot_stride, slot_idx);

        Ok(Some(SpmcViewGuard {
            _mmap_arc: Arc::clone(mmap),
            slot_header_ptr: slot_hdr,
            data_ptr,
            data_bytes: self.data_bytes,
            generation: unsafe { (*slot_hdr).generation },
            timestamp: unsafe { (*slot_hdr).timestamp },
            frame_id: unsafe { (*slot_hdr).frame_id },
            released: false,
        }))
    }

    pub fn get_view(&self) -> Result<SpmcViewGuard, BufferError> {
        match self.try_get_view(Duration::from_secs(1))? {
            Some(view) => Ok(view),
            None => {
                let mmap = self.mmap.as_ref().ok_or(BufferError::Closed)?;
                let global_hdr = unsafe { &*(mmap.as_ptr() as *const GlobalHeader) };
                if (global_hdr.newest_tagged.load(Ordering::Acquire) >> 8) == 0 {
                    Err(BufferError::InvalidArgument(
                        "SPMC tamponuna henüz hiç veri yazılmadı!".to_string(),
                    ))
                } else {
                    Err(BufferError::Io(
                        "SPMC get_view zaman aşımına uğradı!".to_string(),
                    ))
                }
            }
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn data_bytes(&self) -> usize {
        self.data_bytes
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
