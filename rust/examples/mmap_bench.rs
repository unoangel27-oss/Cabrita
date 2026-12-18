//! Mide el coste de leer pesos desde mmap (con y sin MADV_DONTNEED) frente a
//! una copia en heap. Uso:
//! cargo run --release --example mmap_bench -- <file> <offset> <rows> <cols> <iters> [Q4K|MXFP4|Q8_0|Q5_0]

use std::time::Instant;

use memmap2::Mmap;

use cabrita::quant::{self, QuantType};

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("file");
    let offset: usize = args.next().expect("offset").parse().unwrap();
    let rows: usize = args.next().expect("rows").parse().unwrap();
    let cols: usize = args.next().expect("cols").parse().unwrap();
    let iters: usize = args.next().unwrap_or_else(|| "20".into()).parse().unwrap();
    let qt = match args.next().unwrap_or_else(|| "Q4K".into()).as_str() {
        "Q4K" => QuantType::Q4K,
        "MXFP4" => QuantType::MXFP4,
        "Q8_0" => QuantType::Q8_0,
        "Q5_0" => QuantType::Q5_0,
        other => panic!("tipo desconocido: {other}"),
    };

    let file = std::fs::File::open(&path).unwrap();
    let mmap = unsafe { Mmap::map(&file).unwrap() };
    let rb = qt.row_bytes(cols).unwrap();
    let len = rows * rb;
    assert!(offset + len <= mmap.len());

    let x: Vec<f32> = (0..cols).map(|i| ((i % 17) as f32 - 8.0) / 16.0).collect();
    let mut out = vec![0.0f32; rows];

    // Copia en heap (referencia sin page faults).
    let heap = mmap[offset..offset + len].to_vec();
    quant::matvec(qt, &heap, rows, cols, &x, &mut out).unwrap();
    let t = Instant::now();
    for _ in 0..iters {
        quant::matvec(qt, &heap, rows, cols, &x, &mut out).unwrap();
    }
    let heap_s = t.elapsed().as_secs_f64() / iters as f64;

    // mmap sin soltar páginas: tras el primer fault quedan residentes.
    quant::matvec(qt, &mmap[offset..offset + len], rows, cols, &x, &mut out).unwrap();
    let t = Instant::now();
    for _ in 0..iters {
        quant::matvec(qt, &mmap[offset..offset + len], rows, cols, &x, &mut out).unwrap();
    }
    let warm_s = t.elapsed().as_secs_f64() / iters as f64;

    let gb = len as f64 / 1e9;
    print!(
        "heap {:.2} ms ({:.1} GB/s) · mmap caliente {:.2} ms ({:.1} GB/s)",
        heap_s * 1000.0,
        gb / heap_s,
        warm_s * 1000.0,
        gb / warm_s
    );
    #[cfg(unix)]
    {
        // mmap soltando las páginas antes de cada pasada.
        let t = Instant::now();
        for _ in 0..iters {
            unsafe {
                let ptr = mmap.as_ptr().add(offset) as *mut libc::c_void;
                libc::madvise(ptr, len, libc::MADV_DONTNEED);
            }
            quant::matvec(qt, &mmap[offset..offset + len], rows, cols, &x, &mut out).unwrap();
        }
        let drop_s = t.elapsed().as_secs_f64() / iters as f64;
        println!(
            " · mmap DONTNEED {:.2} ms ({:.1} GB/s)",
            drop_s * 1000.0,
            gb / drop_s
        );
    }
    #[cfg(not(unix))]
    {
        // Windows no expone madvise/MADV_DONTNEED: se omite esa variante en
        // lugar de inventar una cifra.
        println!(" · mmap DONTNEED no disponible en esta plataforma");
    }
}
