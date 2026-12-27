use easy_buffers::buffers::seqlock_buffer::SeqlockBuffer;
use easy_buffers::buffers::spmc_buffer::SpmcBuffer;
use easy_buffers::dtype::DType;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

const W: u32 = 1920;
const H: u32 = 1080;
const C: u16 = 3;
const DATA_BYTES: usize = (W as usize) * (H as usize) * (C as usize); // ~6.22 MB
const FRAMES: u64 = 500;
const READERS: usize = 4;

#[test]
fn bench_seqlock_1080p_multi_reader() {
    let name = "bench_seqlock_1080p".to_string();
    let mut writer = SeqlockBuffer::new(name.clone(), Some((W, H, C)), Some(DType::UInt8), true)
        .expect("Seqlock writer açılamadı");

    let running = Arc::new(AtomicBool::new(true));
    let total_reads = Arc::new(AtomicU64::new(0));
    let mut handles = Vec::new();

    for _ in 0..READERS {
        let r_name = name.clone();
        let r_flag = Arc::clone(&running);
        let r_count = Arc::clone(&total_reads);

        handles.push(thread::spawn(move || {
            let reader = SeqlockBuffer::new(r_name, Some((W, H, C)), None, false)
                .expect("Seqlock reader bağlanamadı");
            let mut out = vec![0u8; DATA_BYTES];
            let mut local_reads = 0u64;

            while r_flag.load(Ordering::Relaxed) {
                if reader.read(&mut out, Duration::from_millis(50)).unwrap() {
                    let b0 = out[0];
                    let b_mid = out[DATA_BYTES / 2];
                    let b_end = out[DATA_BYTES - 1];
                    assert!(
                        b0 == b_mid && b0 == b_end,
                        "Seqlock torn read! {} != {} != {}",
                        b0,
                        b_mid,
                        b_end
                    );
                    local_reads += 1;
                }
            }
            r_count.fetch_add(local_reads, Ordering::Relaxed);
        }));
    }

    let mut payload = vec![0u8; DATA_BYTES];
    let start = Instant::now();

    for i in 1..=FRAMES {
        let val = (i % 251) as u8;
        payload[0] = val;
        payload[DATA_BYTES / 2] = val;
        payload[DATA_BYTES - 1] = val;
        writer.write(&payload).unwrap();
    }

    let write_elapsed = start.elapsed();
    running.store(false, Ordering::Relaxed);

    for h in handles {
        h.join().unwrap();
    }

    let reads = total_reads.load(Ordering::Relaxed);
    let write_us = write_elapsed.as_secs_f64() * 1_000_000.0 / FRAMES as f64;
    let throughput_gb_s = (FRAMES as f64 * DATA_BYTES as f64) / write_elapsed.as_secs_f64() / 1e9;

    println!("\n=== SEQLOCK (1080p RGB, 1W + {}R) ===", READERS);
    println!(
        "Yazma ortalaması : {:.1} µs/frame ({:.2} GB/s)",
        write_us, throughput_gb_s
    );
    println!("Toplam okuma     : {} başarılı okuma", reads);

    writer.close();
    let _ = writer.unlink();
}

#[test]
fn bench_spmc_1080p_multi_reader() {
    let name = "bench_spmc_1080p".to_string();
    let slot_count = READERS + 2; // 4 okuyucu + 1 en güncel + 1 boş slot
    let mut writer = SpmcBuffer::new(
        name.clone(),
        Some((W, H, C)),
        Some(DType::UInt8),
        slot_count,
        true,
    )
    .expect("SPMC writer açılamadı");

    // Okuyucular başlamadan ilk kareyi yaz
    let mut payload = vec![1u8; DATA_BYTES];
    assert!(writer.write(&payload).unwrap());

    let running = Arc::new(AtomicBool::new(true));
    let total_reads = Arc::new(AtomicU64::new(0));
    let mut handles = Vec::new();

    for _ in 0..READERS {
        let r_name = name.clone();
        let r_flag = Arc::clone(&running);
        let r_count = Arc::clone(&total_reads);

        handles.push(thread::spawn(move || {
            let reader = SpmcBuffer::new(r_name, None, None, slot_count, false)
                .expect("SPMC reader bağlanamadı");
            let mut local_reads = 0u64;

            while r_flag.load(Ordering::Relaxed) {
                let view = reader.get_view().expect("SPMC view alınamadı");
                let s = view.as_slice();
                let b0 = s[0];
                let b_mid = s[DATA_BYTES / 2];
                let b_end = s[DATA_BYTES - 1];
                assert!(
                    b0 == b_mid && b0 == b_end,
                    "SPMC veri bozulması! {} != {} != {}",
                    b0,
                    b_mid,
                    b_end
                );
                local_reads += 1;
            }
            r_count.fetch_add(local_reads, Ordering::Relaxed);
        }));
    }

    let mut dropped = 0u64;
    let start = Instant::now();

    for i in 2..=FRAMES {
        let val = (i % 251) as u8;
        payload[0] = val;
        payload[DATA_BYTES / 2] = val;
        payload[DATA_BYTES - 1] = val;
        if !writer.write(&payload).unwrap() {
            dropped += 1;
        }
    }

    let write_elapsed = start.elapsed();
    running.store(false, Ordering::Relaxed);

    for h in handles {
        h.join().unwrap();
    }

    let reads = total_reads.load(Ordering::Relaxed);
    let write_us = write_elapsed.as_secs_f64() * 1_000_000.0 / FRAMES as f64;
    let throughput_gb_s = (FRAMES as f64 * DATA_BYTES as f64) / write_elapsed.as_secs_f64() / 1e9;

    println!(
        "\n=== SPMC ZERO-COPY (1080p RGB, 1W + {}R, {} Slot) ===",
        READERS, slot_count
    );
    println!(
        "Yazma ortalaması : {:.1} µs/frame ({:.2} GB/s)",
        write_us, throughput_gb_s
    );
    println!("Toplam okuma     : {} zero-copy view", reads);
    println!("Drop edilen kare : {}", dropped);

    let _ = std::fs::remove_file(format!("/dev/shm/{}", name));
}

#[test]
fn test_safety_and_recovery_fixes() {
    use easy_buffers::error::BufferError;
    use std::sync::atomic::Ordering;

    // 1. SHM isim sanitasyonu
    assert!(matches!(
        SeqlockBuffer::new(
            "../escape".to_string(),
            Some((1, 1, 1)),
            Some(DType::UInt8),
            true
        ),
        Err(BufferError::InvalidArgument(_))
    ));
    assert!(matches!(
        SpmcBuffer::new(
            "a/b".to_string(),
            Some((1, 1, 1)),
            Some(DType::UInt8),
            2,
            true
        ),
        Err(BufferError::InvalidArgument(_))
    ));
    assert!(matches!(
        SeqlockBuffer::new("".to_string(), Some((1, 1, 1)), Some(DType::UInt8), true),
        Err(BufferError::InvalidArgument(_))
    ));

    // 2. Seqlock salt-okunur tüketici, dtype doğrulaması, try_read ve SIGKILL kurtarma
    let seq_name = "test_seq_safety".to_string();
    let mut seq_w = SeqlockBuffer::new(seq_name.clone(), Some((4, 4, 1)), Some(DType::UInt8), true)
        .expect("seq writer");
    let mut seq_r =
        SeqlockBuffer::new(seq_name.clone(), Some((4, 4, 1)), Some(DType::UInt8), false)
            .expect("seq reader");

    // Yanlış dtype -> InvalidArgument
    assert!(matches!(
        SeqlockBuffer::new(
            seq_name.clone(),
            Some((4, 4, 1)),
            Some(DType::Float32),
            false
        ),
        Err(BufferError::InvalidArgument(_))
    ));

    // Okuyucu yazmaya çalışırsa ReadOnly
    let data = vec![42u8; 16];
    assert_eq!(seq_r.write(&data), Err(BufferError::ReadOnly));

    seq_w.write(&data).unwrap();
    let mut out = vec![0u8; 16];
    assert!(seq_r.try_read(&mut out).unwrap());
    assert_eq!(out, data);

    // Ölü yazıcı simülasyonu (tek sequence + var olmayan PID)
    {
        let h = seq_w.header().unwrap();
        h.writer_pid.store(999_999, Ordering::Release);
        h.sequence.fetch_add(1, Ordering::AcqRel);
    }
    assert!(matches!(
        seq_r.try_read(&mut out),
        Err(BufferError::WriterDead(_))
    ));
    assert!(matches!(
        seq_r.read(&mut out, Duration::from_millis(20)),
        Err(BufferError::WriterDead(_))
    ));
    // Yeni yazım ölü kilidi kurtarmalı
    seq_w.write(&data).unwrap();
    assert!(seq_r.try_read(&mut out).unwrap());
    seq_r.close();
    seq_w.close();
    let _ = seq_w.unlink();

    // 3. SPMC ilk okuma (generation == 0), shape/dtype doğrulaması, close()
    let spmc_name = "test_spmc_safety".to_string();
    let mut spmc_w = SpmcBuffer::new(
        spmc_name.clone(),
        Some((4, 4, 1)),
        Some(DType::UInt8),
        3,
        true,
    )
    .expect("spmc writer");
    let mut spmc_r = SpmcBuffer::new(
        spmc_name.clone(),
        Some((4, 4, 1)),
        Some(DType::UInt8),
        3,
        false,
    )
    .expect("spmc reader");

    assert!(matches!(
        SpmcBuffer::new(
            spmc_name.clone(),
            Some((2, 2, 1)),
            Some(DType::UInt8),
            3,
            false
        ),
        Err(BufferError::InvalidArgument(_))
    ));
    assert!(matches!(
        SpmcBuffer::new(
            spmc_name.clone(),
            Some((4, 4, 1)),
            Some(DType::Float32),
            3,
            false
        ),
        Err(BufferError::InvalidArgument(_))
    ));

    // İlk write() öncesi try_get_view None, get_view hata dönmeli
    assert!(
        spmc_r
            .try_get_view(Duration::from_millis(5))
            .unwrap()
            .is_none()
    );
    assert!(spmc_r.get_view().is_err());

    assert!(spmc_w.write(&data).unwrap());
    {
        let view = spmc_r
            .try_get_view(Duration::from_millis(5))
            .unwrap()
            .expect("view");
        assert_eq!(view.as_slice(), data.as_slice());
        assert!(view.timestamp > 0.0);
    }

    spmc_r.close();
    assert!(matches!(spmc_r.get_view(), Err(BufferError::Closed)));
    spmc_w.close();
    let _ = spmc_w.unlink();
}
