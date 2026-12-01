//! Replica el patrón de expertos de gpt-oss: `slabs` losas distintas de
//! `rows x cols` leídas una vez por pasada (sin reutilizar caché).
//!
//! ```text
//! cargo run --release --example slab_bench -- MXFP4 2880 2880 96 4
//! cargo run --release --example slab_bench -- MXFP4 2880 2880 96 4 --file out/x.ukj 1181904984
//! ```

use std::time::Instant;

use cabrita::quant::{self, QuantType};

enum Backing {
    Owned(Vec<u8>),
    Mapped(memmap2::Mmap),
}

fn main() {
    let mut args = std::env::args().skip(1);
    let qt = match args.next().unwrap_or_else(|| "MXFP4".into()).as_str() {
        "Q4K" => QuantType::Q4K,
        "Q5_0" => QuantType::Q5_0,
        "Q5_1" => QuantType::Q5_1,
        "Q8_0" => QuantType::Q8_0,
        "MXFP4" => QuantType::MXFP4,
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
    let slabs: usize = args.next().unwrap_or_else(|| "96".into()).parse().unwrap();
    let passes: usize = args.next().unwrap_or_else(|| "4".into()).parse().unwrap();
    let file_mode = args.next().as_deref() == Some("--file");
    let path = args.next();
    let offset: usize = args.next().unwrap_or_else(|| "0".into()).parse().unwrap();

    let rb = qt.row_bytes(cols).unwrap();
    let per = rows * rb;
    let backing = if file_mode {
        let file = std::fs::File::open(path.as_deref().expect("ruta")).unwrap();
        Backing::Mapped(unsafe { memmap2::Mmap::map(&file).unwrap() })
    } else {
        let mut v = vec![0u8; per * slabs];
        for (i, block) in v.chunks_mut(qt.block_bytes()).enumerate() {
            block.fill((i % 251) as u8);
            if block.len() >= 2 {
                block[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
            }
        }
        Backing::Owned(v)
    };
    let bytes: &[u8] = match &backing {
        Backing::Owned(v) => &v[..],
        Backing::Mapped(m) => &m[..],
    };
    assert!(
        offset + per * slabs <= bytes.len(),
        "rango fuera del archivo ({}+{} > {})",
        offset,
        per * slabs,
        bytes.len()
    );
    let bytes = &bytes[offset..offset + per * slabs];

    let x: Vec<f32> = (0..cols).map(|i| ((i % 17) as f32 - 8.0) / 16.0).collect();
    let mut out = vec![0.0f32; rows];

    // Primera pasada: toca todas las páginas.
    for s in 0..slabs {
        quant::matvec(qt, &bytes[s * per..(s + 1) * per], rows, cols, &x, &mut out).unwrap();
    }
    let start = Instant::now();
    for _ in 0..passes {
        for s in 0..slabs {
            quant::matvec(qt, &bytes[s * per..(s + 1) * per], rows, cols, &x, &mut out).unwrap();
        }
    }
    let total = start.elapsed().as_secs_f64();
    let gb = (per * slabs * passes) as f64 / 1e9;
    println!(
        "{:?} {slabs} losas de {rows}x{cols} ({} · {:.1} GB de trabajo): {:.1} GB/s · {:.1} Gparam/s · {} hilos",
        qt,
        if file_mode { "mmap" } else { "anónima" },
        gb,
        gb / total,
        (rows * cols * slabs * passes) as f64 / total / 1e9,
        rayon::current_num_threads()
    );
}
