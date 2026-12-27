use super::dtype::DType;
use super::error::BufferError;
use std::sync::atomic::{AtomicU64, Ordering};

pub fn shm_path(name: &str) -> Result<String, BufferError> {
    let trimmed = name.strip_prefix('/').unwrap_or(name);
    if trimmed.is_empty()
        || trimmed == "."
        || trimmed == ".."
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains('\0')
    {
        return Err(BufferError::InvalidArgument(format!(
            "Geçersiz SHM ismi: '{name}'"
        )));
    }
    Ok(format!("/dev/shm/{trimmed}"))
}

pub fn is_process_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    let Ok(pid_i32) = i32::try_from(pid) else {
        return false;
    };
    if pid_i32 <= 0 {
        return false;
    }
    let rc = unsafe { libc::kill(pid_i32, 0) };
    if rc == 0 {
        true
    } else {
        std::io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH)
    }
}

#[repr(C, align(64))]
pub struct CommonHeader {
    pub timestamp: AtomicU64,
    pub frame_id: AtomicU64,
    pub width: u32,
    pub height: u32,
    pub channels: u16,
    pub dtype: u16,
}

impl CommonHeader {
    pub fn timestamp(&self) -> f64 {
        f64::from_bits(self.timestamp.load(Ordering::Acquire))
    }
    pub fn set_timestamp(&self, ts: f64) {
        self.timestamp.store(ts.to_bits(), Ordering::Release);
    }
    pub fn update_timestamp(&self) {
        self.set_timestamp(Self::get_monotonic_time());
    }
    pub fn shape(&self) -> (usize, usize, usize) {
        (
            self.width as usize,
            self.height as usize,
            self.channels as usize,
        )
    }
    pub fn dtype(&self) -> Result<DType, BufferError> {
        DType::try_from(self.dtype).map_err(|raw| {
            BufferError::InvalidArgument(format!("SHM header'ında geçersiz dtype: {raw}"))
        })
    }
    pub fn item_size(&self) -> Result<usize, BufferError> {
        Ok(self.dtype()?.item_size())
    }

    pub fn data_bytes(&self) -> Result<usize, BufferError> {
        let (w, h, c) = self.shape();
        let item_size = self.item_size()?;
        w.checked_mul(h)
            .and_then(|v| v.checked_mul(c))
            .and_then(|v| v.checked_mul(item_size))
            .ok_or_else(|| {
                BufferError::InvalidArgument("Header shape çarpımı taşmaya neden oldu!".to_string())
            })
    }
    pub fn is_alive(&self, timeout: f64) -> bool {
        (Self::get_monotonic_time() - self.timestamp()) <= timeout
    }
    pub fn frame_id(&self) -> u64 {
        self.frame_id.load(Ordering::Acquire)
    }
    pub fn set_frame_id(&self, id: u64) {
        self.frame_id.store(id, Ordering::Release)
    }
    pub fn next_frame(&self) -> u64 {
        self.frame_id.fetch_add(1, Ordering::AcqRel) + 1
    }
    pub fn get_monotonic_time() -> f64 {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        unsafe {
            libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts);
        }
        (ts.tv_sec as f64) + (ts.tv_nsec as f64 / 1_000_000_000.0)
    }
}
