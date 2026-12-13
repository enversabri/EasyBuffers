use super::dtype::DType;
use std::sync::atomic::{AtomicU64, Ordering};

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
    pub fn item_size(&self) -> usize {
        DType::try_from(self.dtype)
            .expect("Unsupported dtype in SHM header")
            .item_size()
    }

    pub fn data_bytes(&self) -> usize {
        let (w, h, c) = self.shape();
        w * h * c * self.item_size()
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
    fn get_monotonic_time() -> f64 {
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
