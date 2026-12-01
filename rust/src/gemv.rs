//! GEMV cuantizado con AVX2+FMA.
//!
//! Cada fila se decuantiza y se multiplica por el vector de entrada en la
//! misma pasada: no se materializa ningún bloque f32 intermedio. El reparto
//! por filas lo hace quien llama (`rayon`), de modo que aquí no hay
//! paralelismo interno.
//!
//! Los tipos soportados son los mismos que usa gpt-oss-20b: Q4_K, Q5_0, Q5_1,
//! Q8_0, MXFP4, F16 y F32. En máquinas sin AVX2/FMA/F16C se usa la ruta
//! escalar de `quant.rs`.

use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::quant::{self, QuantType};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// `true` si la CPU puede ejecutar la ruta AVX2+FMA.
#[cfg(target_arch = "x86_64")]
pub fn available() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
    })
}

#[cfg(not(target_arch = "x86_64"))]
pub fn available() -> bool {
    false
}

/// `out[row] = dot(row_weights, x)` con la ruta AVX2.
#[cfg(target_arch = "x86_64")]
pub fn matvec_avx2(
    qt: QuantType,
    weights: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let row_bytes = qt.row_bytes(cols)?;
    if weights.len() != rows * row_bytes {
        return Err(Error::new("gemv: tamaño de pesos inesperado"));
    }
    if x.len() != cols || out.len() != rows {
        return Err(Error::new("gemv: dimensiones de entrada/salida inválidas"));
    }
    // Sumas de x por bloque de 32: Q4_K y Q5_1 restan/suman un término
    // constante por bloque y así evitan un FMA por elemento.
    let xsum: Vec<f32> = match qt {
        QuantType::Q4K | QuantType::Q5_1 => {
            let mut v = Vec::with_capacity(cols.div_ceil(32));
            for chunk in x.chunks(32) {
                v.push(chunk.iter().sum());
            }
            v
        }
        _ => Vec::new(),
    };
    out.par_iter_mut().enumerate().for_each(|(r, value)| {
        let row = &weights[r * row_bytes..(r + 1) * row_bytes];
        // SAFETY: `available()` comprobó AVX2+FMA+F16C y las longitudes se
        // validaron arriba; cada carga va dentro de los límites de la fila.
        *value = unsafe { dot_row(qt, row, x, cols, &xsum) };
    });
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn hsum(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
    _mm_cvtss_f32(s)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_row(qt: QuantType, row: &[u8], x: &[f32], cols: usize, xsum: &[f32]) -> f32 {
    match qt {
        QuantType::F32 => dot_f32(row, x, cols),
        QuantType::F16 => dot_f16(row, x, cols),
        QuantType::Q8_0 => dot_q8_0(row, x, cols),
        QuantType::Q5_0 => dot_q5(row, x, cols, 22, xsum),
        QuantType::Q5_1 => dot_q5(row, x, cols, 24, xsum),
        QuantType::Q4K => dot_q4k(row, x, cols, xsum),
        QuantType::MXFP4 => dot_mxfp4(row, x, cols),
        _ => {
            // Q2_K/Q3_K/Q6_K siguen en la ruta escalar.
            quant::dequant_and_dot(qt, row, x, cols).expect("fila cuantizada válida")
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f32(row: &[u8], x: &[f32], cols: usize) -> f32 {
    let w = row.as_ptr() as *const f32;
    let xp = x.as_ptr();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= cols {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(w.add(i)), _mm256_loadu_ps(xp.add(i)), acc);
        i += 8;
    }
    let mut s = hsum(acc);
    while i < cols {
        s += *w.add(i) * *xp.add(i);
        i += 1;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f16(row: &[u8], x: &[f32], cols: usize) -> f32 {
    let w = row.as_ptr() as *const u16;
    let xp = x.as_ptr();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= cols {
        let h = _mm_loadu_si128(w.add(i) as *const __m128i);
        let f = _mm256_cvtph_ps(h);
        acc = _mm256_fmadd_ps(f, _mm256_loadu_ps(xp.add(i)), acc);
        i += 8;
    }
    let mut s = hsum(acc);
    while i < cols {
        s += quant::f16_at_slice(row, i * 2) * *xp.add(i);
        i += 1;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q8_0(row: &[u8], x: &[f32], cols: usize) -> f32 {
    let b = row.as_ptr();
    let xp = x.as_ptr();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    let mut off = 0usize;
    while i + 32 <= cols {
        let blk = b.add(off);
        let d = quant::f16_at_slice(row, off);
        let mut a = _mm256_setzero_ps();
        let mut j = 0;
        while j < 32 {
            let q8 = _mm_loadl_epi64(blk.add(2 + j) as *const __m128i);
            let q = _mm256_cvtepi8_epi32(q8);
            a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), _mm256_loadu_ps(xp.add(i + j)), a);
            j += 8;
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), a, acc);
        i += 32;
        off += 34;
    }
    let mut s = hsum(acc);
    while i < cols {
        let base = (i / 32) * 34;
        let d = quant::f16_at_slice(row, base);
        let q = *row.get_unchecked(base + 2 + (i % 32)) as i8;
        s += d * q as f32 * *xp.add(i);
        i += 1;
    }
    s
}

/// Q5_0 y Q5_1 comparten el empaquetado de 5 bits. `add_m` indica que cada
/// valor lleva el desplazamiento `+ m` (Q5_1) en vez de `- 16` (Q5_0).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q5(row: &[u8], x: &[f32], cols: usize, block_bytes: usize, xsum: &[f32]) -> f32 {
    let b = row.as_ptr();
    let xp = x.as_ptr();
    let add_m = block_bytes == 24;
    let mut acc = 0.0f32;
    let mut i = 0;
    let mut off = 0usize;
    while i + 32 <= cols {
        let blk = b.add(off);
        let d = quant::f16_at_slice(row, off);
        let m = if add_m {
            quant::f16_at_slice(row, off + 2)
        } else {
            0.0
        };
        let qh_off = off + if add_m { 4 } else { 2 };
        let qh = u32::from_le_bytes([
            *row.get_unchecked(qh_off),
            *row.get_unchecked(qh_off + 1),
            *row.get_unchecked(qh_off + 2),
            *row.get_unchecked(qh_off + 3),
        ]);
        let qs_off = qh_off + 4;
        let mut a = _mm256_setzero_ps();
        let mut j = 0;
        while j < 16 {
            let bytes = _mm_loadl_epi64(b.add(qs_off + j) as *const __m128i);
            let lo = _mm256_cvtepu8_epi32(_mm_and_si128(bytes, _mm_set1_epi8(0x0f)));
            let hi =
                _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(bytes, 4), _mm_set1_epi8(0x0f)));
            let shifts_lo = _mm256_setr_epi32(
                j as i32,
                j as i32 + 1,
                j as i32 + 2,
                j as i32 + 3,
                j as i32 + 4,
                j as i32 + 5,
                j as i32 + 6,
                j as i32 + 7,
            );
            let shifts_hi = _mm256_setr_epi32(
                (j + 16) as i32,
                (j + 17) as i32,
                (j + 18) as i32,
                (j + 19) as i32,
                (j + 20) as i32,
                (j + 21) as i32,
                (j + 22) as i32,
                (j + 23) as i32,
            );
            let qhv = _mm256_set1_epi32(qh as i32);
            let hb_lo = _mm256_slli_epi32(
                _mm256_and_si256(_mm256_srlv_epi32(qhv, shifts_lo), _mm256_set1_epi32(1)),
                4,
            );
            let hb_hi = _mm256_slli_epi32(
                _mm256_and_si256(_mm256_srlv_epi32(qhv, shifts_hi), _mm256_set1_epi32(1)),
                4,
            );
            let (q_lo, q_hi) = if add_m {
                (_mm256_or_si256(lo, hb_lo), _mm256_or_si256(hi, hb_hi))
            } else {
                (
                    _mm256_sub_epi32(_mm256_or_si256(lo, hb_lo), _mm256_set1_epi32(16)),
                    _mm256_sub_epi32(_mm256_or_si256(hi, hb_hi), _mm256_set1_epi32(16)),
                )
            };
            a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q_lo), _mm256_loadu_ps(xp.add(i + j)), a);
            a = _mm256_fmadd_ps(
                _mm256_cvtepi32_ps(q_hi),
                _mm256_loadu_ps(xp.add(i + 16 + j)),
                a,
            );
            j += 8;
        }
        let sx = if add_m { xsum[i / 32] } else { 0.0 };
        acc += d * hsum(a) + m * sx;
        i += 32;
        off += block_bytes;
    }
    // Cola escalar (columnas que no llenan un bloque de 32).
    while i < cols {
        let block = off / block_bytes;
        let base = block * block_bytes;
        let within = i - block * 32;
        let d = quant::f16_at_slice(row, base);
        let m = if add_m {
            quant::f16_at_slice(row, base + 2)
        } else {
            0.0
        };
        let qh_off = base + if add_m { 4 } else { 2 };
        let qh = u32::from_le_bytes([
            *row.get_unchecked(qh_off),
            *row.get_unchecked(qh_off + 1),
            *row.get_unchecked(qh_off + 2),
            *row.get_unchecked(qh_off + 3),
        ]);
        let qs_off = qh_off + 4;
        let half = within / 16;
        let idx = within % 16;
        let byte = *row.get_unchecked(qs_off + idx);
        let q = if half == 0 {
            ((byte & 0x0f) as u32) | (((qh >> idx) & 1) << 4)
        } else {
            (((byte >> 4) as u32) | (((qh >> (idx + 16)) & 1) << 4))
        };
        let value = if add_m {
            d * q as f32 + m
        } else {
            d * (q as i32 - 16) as f32
        };
        acc += value * *xp.add(i);
        i += 1;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q4k(row: &[u8], x: &[f32], cols: usize, xsum: &[f32]) -> f32 {
    let b = row.as_ptr();
    let xp = x.as_ptr();
    let mut acc = 0.0f32;
    let mut block = 0usize;
    let mut off = 0usize;
    while block * 256 < cols {
        let blk = b.add(off);
        let d = quant::f16_at_slice(row, off);
        let dmin = quant::f16_at_slice(row, off + 2);
        let scales = blk.add(4);
        let qs = blk.add(16);
        let mut sc = [0u8; 8];
        let mut mn = [0u8; 8];
        for i in 0..4 {
            sc[i] = *scales.add(i) & 63;
            mn[i] = *scales.add(i + 4) & 63;
        }
        for i in 0..4 {
            sc[i + 4] = (*scales.add(i + 8) & 0x0f) | ((*scales.add(i) >> 6) << 4);
            mn[i + 4] = (*scales.add(i + 8) >> 4) | ((*scales.add(i + 4) >> 6) << 4);
        }
        for sb in 0..8 {
            let start = block * 256 + sb * 32;
            if start >= cols {
                break;
            }
            let n = (cols - start).min(32);
            let qptr = qs.add((sb / 2) * 32);
            let high = sb % 2 == 1;
            let xp_sb = xp.add(start);
            let scv = d * sc[sb] as f32;
            let mv = dmin * mn[sb] as f32;
            if n == 32 {
                let mut a = _mm256_setzero_ps();
                let mut j = 0;
                while j < 32 {
                    let bytes = _mm_loadl_epi64(qptr.add(j) as *const __m128i);
                    let nib = if high {
                        _mm_and_si128(_mm_srli_epi16(bytes, 4), _mm_set1_epi8(0x0f))
                    } else {
                        _mm_and_si128(bytes, _mm_set1_epi8(0x0f))
                    };
                    let q = _mm256_cvtepu8_epi32(nib);
                    a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), _mm256_loadu_ps(xp_sb.add(j)), a);
                    j += 8;
                }
                acc += scv * hsum(a) - mv * xsum[block * 8 + sb];
            } else {
                let mut qx = 0.0f32;
                for j in 0..n {
                    let byte = *qptr.add(j % 32);
                    let q = if high {
                        (byte >> 4) as f32
                    } else {
                        (byte & 0x0f) as f32
                    };
                    qx += q * *xp_sb.add(j);
                }
                acc += scv * qx - mv * xsum[block * 8 + sb];
            }
        }
        block += 1;
        off += 144;
    }
    acc
}

/// Magnitud E2M1 para los 8 valores positivos del nibble (0..7). El bit 3
/// del nibble es el signo y se aplica con XOR sobre el bit 31 del f32.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn mxfp4_values(nib: __m256i) -> __m256 {
    let table = _mm256_setr_ps(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0);
    let mag = _mm256_and_si256(nib, _mm256_set1_epi32(7));
    let v = _mm256_permutevar8x32_ps(table, mag);
    let sign = _mm256_slli_epi32(_mm256_and_si256(nib, _mm256_set1_epi32(8)), 28);
    _mm256_xor_ps(v, _mm256_castsi256_ps(sign))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_mxfp4(row: &[u8], x: &[f32], cols: usize) -> f32 {
    let b = row.as_ptr();
    let xp = x.as_ptr();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    let mut off = 0usize;
    while i + 32 <= cols {
        let blk = b.add(off);
        let d = quant::e8m0_to_f32(*blk);
        let qs = blk.add(1);
        let mut a = _mm256_setzero_ps();
        let mut j = 0;
        while j < 16 {
            let bytes = _mm_loadl_epi64(qs.add(j) as *const __m128i);
            let lo = _mm256_cvtepu8_epi32(_mm_and_si128(bytes, _mm_set1_epi8(0x0f)));
            let hi =
                _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(bytes, 4), _mm_set1_epi8(0x0f)));
            a = _mm256_fmadd_ps(mxfp4_values(lo), _mm256_loadu_ps(xp.add(i + j)), a);
            a = _mm256_fmadd_ps(mxfp4_values(hi), _mm256_loadu_ps(xp.add(i + 16 + j)), a);
            j += 8;
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), a, acc);
        i += 32;
        off += 17;
    }
    let mut s = hsum(acc);
    while i < cols {
        let base = (i / 32) * 17;
        let within = i % 32;
        let byte = *row.get_unchecked(base + 1 + within % 16);
        let nib = if within < 16 { byte & 0x0f } else { byte >> 4 };
        s += quant::e8m0_to_f32(*row.get_unchecked(base))
            * quant::E2M1_FP4[nib as usize]
            * *xp.add(i);
        i += 1;
    }
    s
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 33) as u32
    }

    /// Bytes válidos (escalas finitas) para un bloque del tipo dado.
    fn block_bytes(qt: QuantType, state: &mut u64) -> Vec<u8> {
        let n = qt.block_bytes();
        let mut b: Vec<u8> = (0..n).map(|_| lcg(state) as u8).collect();
        match qt {
            QuantType::Q4K => {
                b[0..2].copy_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
                b[2..4].copy_from_slice(&0x3400u16.to_le_bytes()); // dmin = 0.25
            }
            QuantType::Q5_0 => b[0..2].copy_from_slice(&0x3800u16.to_le_bytes()),
            QuantType::Q5_1 => {
                b[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
                b[2..4].copy_from_slice(&0x3000u16.to_le_bytes());
            }
            QuantType::Q8_0 => b[0..2].copy_from_slice(&0x3800u16.to_le_bytes()),
            QuantType::MXFP4 => b[0] = 127, // escala 2^0
            _ => {}
        }
        b
    }

    fn build_rows(qt: QuantType, rows: usize, cols: usize, state: &mut u64) -> Vec<u8> {
        let nb = cols.div_ceil(qt.block_size());
        let mut out = Vec::new();
        for _ in 0..rows * nb {
            out.extend(block_bytes(qt, state));
        }
        out
    }

    #[test]
    fn avx2_matches_scalar_dequant() {
        if !available() {
            return;
        }
        let mut state = 0x1234_5678_9abc_def0u64;
        for qt in [
            QuantType::Q4K,
            QuantType::Q5_0,
            QuantType::Q5_1,
            QuantType::Q8_0,
            QuantType::MXFP4,
        ] {
            for cols in [32usize, 64, 128, 2880] {
                let rows = 3;
                let weights = build_rows(qt, rows, cols, &mut state);
                let x: Vec<f32> = (0..cols)
                    .map(|i| ((lcg(&mut state) % 200) as f32 - 100.0) / 100.0 + (i as f32) * 1e-3)
                    .collect();
                let mut simd = vec![0.0f32; rows];
                matvec_avx2(qt, &weights, rows, cols, &x, &mut simd).unwrap();
                let rb = qt.row_bytes(cols).unwrap();
                for r in 0..rows {
                    let scalar =
                        quant::dequant_and_dot(qt, &weights[r * rb..(r + 1) * rb], &x, cols)
                            .unwrap();
                    let diff = (simd[r] - scalar).abs();
                    assert!(
                        diff <= 1e-3 * scalar.abs().max(1.0),
                        "{qt:?} cols={cols} fila {r}: simd={} scalar={} diff={diff}",
                        simd[r],
                        scalar
                    );
                }
            }
        }
    }

    #[test]
    fn f32_and_f16_match_scalar_dequant() {
        if !available() {
            return;
        }
        let mut state = 7u64;
        for qt in [QuantType::F32, QuantType::F16] {
            let cols = 96;
            let rows = 2;
            let mut weights = Vec::new();
            for _ in 0..rows * cols {
                let v = ((lcg(&mut state) % 100) as f32 - 50.0) / 25.0;
                if qt == QuantType::F32 {
                    weights.extend_from_slice(&v.to_le_bytes());
                } else {
                    weights.extend_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
                }
            }
            let x: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.1 - 2.0).collect();
            let mut simd = vec![0.0f32; rows];
            matvec_avx2(qt, &weights, rows, cols, &x, &mut simd).unwrap();
            let rb = qt.row_bytes(cols).unwrap();
            for r in 0..rows {
                let scalar =
                    quant::dequant_and_dot(qt, &weights[r * rb..(r + 1) * rb], &x, cols).unwrap();
                assert!((simd[r] - scalar).abs() <= 1e-3 * scalar.abs().max(1.0));
            }
        }
    }
}
