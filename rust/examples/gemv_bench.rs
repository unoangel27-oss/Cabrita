//! Microbenchmark del GEMV cuantizado (no forma parte del binario).
//!
//! `cargo run --release --example gemv_bench -- Q4K 2880 2880 20`

use std::time::Instant;

use cabrita::quant::{self, QuantType};

fn main() {
    let mut args = std::env::args().skip(1);
    let qt = match args.next().unwrap_or_else(|| "Q4K".into()).as_str() {
        "Q4K" => QuantType::Q4K,
        "Q5_0" => QuantType::Q5_0,
        "Q5_1" => QuantType::Q5_1,
        "Q8_0" => QuantType::Q8_0,
        "MXFP4" => QuantType::MXFP4,
        "F32" => QuantType::F32,
        other => panic!("tipo desconocido: {other}"),
    };
    let rows: usize = args
        .next()
        .unwrap_or_else(|| "2880".into())
        .parse()
        .unwrap();
    let cols: usize = args
        .next()
        .unwrap_or_else(|| "2880".into())
        .parse()
        .unwrap();
    let iters: usize = args.next().unwrap_or_else(|| "20".into()).parse().unwrap();

    let rb = qt.row_bytes(cols).unwrap();
    let mut bytes = vec![0u8; rows * rb];
    // Escalas válidas y distintas de cero para que el trabajo sea realista.
    for block in bytes.chunks_mut(qt.block_bytes()) {
        block.fill(0x11);
        if block.len() >= 2 {
            block[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        }
    }
    let x: Vec<f32> = (0..cols).map(|i| ((i % 17) as f32 - 8.0) / 16.0).collect();
    let mut out = vec![0.0f32; rows];

    quant::matvec(qt, &bytes, rows, cols, &x, &mut out).unwrap();
    let start = Instant::now();
    for _ in 0..iters {
        quant::matvec(qt, &bytes, rows, cols, &x, &mut out).unwrap();
    }
    let per = start.elapsed().as_secs_f64() / iters as f64;
    let params = (rows * cols) as f64;
    println!(
        "{:?} {rows}x{cols}: {:.2} ms/matvec · {:.1} Gparam/s · {:.1} GB/s · {} hilos",
        qt,
        per * 1000.0,
        params / per / 1e9,
        (rows * rb) as f64 / per / 1e9,
        rayon::current_num_threads()
    );
}
