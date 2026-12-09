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

/// Activación cuantizada a int8 por bloques de 32 valores.
///
/// `d` es la escala del bloque (`x ≈ d * q`), `bsum` la suma entera de `q`
/// (para los términos constantes de Q4_K/Q5_0/Q5_1) y `q` los 32 valores.
#[derive(Clone, Copy)]
struct Q8x32 {
    d: f32,
    bsum: i32,
    q: [i8; 32],
}

/// Cuantiza la activación una vez por matvec. El coste (una pasada sobre
/// `cols` floats) es despreciable frente a mover GB de pesos.
fn quantize_activation(x: &[f32]) -> Vec<Q8x32> {
    let mut out = Vec::with_capacity(x.len().div_ceil(32));
    for chunk in x.chunks(32) {
        let amax = chunk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let (d, inv) = if amax > 0.0 {
            (amax / 127.0, 127.0 / amax)
        } else {
            (0.0, 0.0)
        };
        let mut q = [0i8; 32];
        let mut bsum = 0i32;
        for (i, &v) in chunk.iter().enumerate() {
            let qv = (v * inv).round().clamp(-127.0, 127.0) as i8;
            q[i] = qv;
            bsum += qv as i32;
        }
        out.push(Q8x32 { d, bsum, q });
    }
    out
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
    // Los tipos con muchos enteros (Q4_K, Q5_0, Q5_1, Q8_0) hacen el dot en
    // int8: se cuantiza la activación una vez y cada fila usa vpmaddubsw /
    // vpmaddwd, en vez de convertir cada peso a f32.
    let q8 = match qt {
        QuantType::Q4K | QuantType::Q5_0 | QuantType::Q5_1 | QuantType::Q8_0 => {
            Some(quantize_activation(x))
        }
        _ => None,
    };
    out.par_iter_mut().enumerate().for_each(|(r, value)| {
        let row = &weights[r * row_bytes..(r + 1) * row_bytes];
        // SAFETY: `available()` comprobó AVX2+FMA+F16C y las longitudes se
        // validaron arriba; cada carga va dentro de los límites de la fila.
        *value = unsafe { dot_row(qt, row, x, cols, q8.as_deref()) };
    });
    Ok(())
}

/// `out[t*rows + r] = dot(weights[r], x[t])` para `t` en `0..n_tokens`.
///
/// Es el mismo dot que `matvec_avx2`, pero recorre la matriz de pesos una sola
/// vez y la multiplica por todos los vectores de activación (prefill por
/// lotes). La cuantización de la activación se hace una vez por token, así que
/// cada elemento se calcula exactamente igual que en la ruta token a token.
#[cfg(target_arch = "x86_64")]
pub fn matmul_avx2(
    qt: QuantType,
    weights: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    n_tokens: usize,
    out: &mut [f32],
) -> Result<()> {
    let row_bytes = qt.row_bytes(cols)?;
    if weights.len() != rows * row_bytes {
        return Err(Error::new("gemm: tamaño de pesos inesperado"));
    }
    if x.len() != n_tokens * cols || out.len() != n_tokens * rows {
        return Err(Error::new("gemm: dimensiones de entrada/salida inválidas"));
    }
    let integer = matches!(
        qt,
        QuantType::Q4K | QuantType::Q5_0 | QuantType::Q5_1 | QuantType::Q8_0
    );
    if qt == QuantType::MXFP4 && cols % 32 == 0 {
        return matmul_mxfp4_avx2(weights, rows, cols, x, n_tokens, out);
    }
    let q8: Vec<Vec<Q8x32>> = if integer {
        (0..n_tokens)
            .map(|t| quantize_activation(&x[t * cols..(t + 1) * cols]))
            .collect()
    } else {
        Vec::new()
    };
    // Se calcula por filas (los pesos se leen una vez) en un buffer
    // transpuesto y se vuelca al layout por token: escribir directamente
    // `out[t*rows + r]` desde varios hilos exigiría punteros crudos.
    let mut tmp = vec![0.0f32; rows * n_tokens];
    tmp.par_chunks_mut(n_tokens)
        .enumerate()
        .for_each(|(r, dst)| {
            let row = &weights[r * row_bytes..(r + 1) * row_bytes];
            for t in 0..n_tokens {
                // SAFETY: `available()` comprobó AVX2+FMA+F16C y las longitudes se
                // validaron arriba; cada carga va dentro de los límites de la fila.
                dst[t] = unsafe {
                    dot_row(
                        qt,
                        row,
                        &x[t * cols..(t + 1) * cols],
                        cols,
                        q8.get(t).map(|v| v.as_slice()),
                    )
                };
            }
        });
    for t in 0..n_tokens {
        for r in 0..rows {
            out[t * rows + r] = tmp[r * n_tokens + t];
        }
    }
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
unsafe fn dot_row(qt: QuantType, row: &[u8], x: &[f32], cols: usize, q8: Option<&[Q8x32]>) -> f32 {
    match qt {
        QuantType::F32 => dot_f32(row, x, cols),
        QuantType::F16 => dot_f16(row, x, cols),
        QuantType::Q8_0 => dot_q8_0_i8(row, x, cols, q8.expect("q8 preparado")),
        QuantType::Q5_0 => dot_q5_i8(row, x, cols, 22, q8.expect("q8 preparado")),
        QuantType::Q5_1 => dot_q5_i8(row, x, cols, 24, q8.expect("q8 preparado")),
        QuantType::Q4K => dot_q4k_i8(row, x, cols, q8.expect("q8 preparado")),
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
        // row puede venir desalineada (subslice de bytes): leer f32 en crudo
        // desde ahí es UB y en debug truena con "misaligned pointer".
        let wi = f32::from_ne_bytes(row[i * 4..i * 4 + 4].try_into().unwrap());
        s += wi * *xp.add(i);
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

/// 32 bytes sin signo (0..31) por 32 int8: 8 sumas de 4 productos.
///
/// Se devuelve el vector i32 para aplicar la escala f32 por bloque y hacer
/// una sola reducción horizontal por fila, no una por bloque.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn madd_u8_i8_32(w: __m256i, x: __m256i) -> __m256i {
    // 31*127*2 = 7874, cabe de sobra en i16; maddubs no satura aquí.
    _mm256_madd_epi16(_mm256_maddubs_epi16(w, x), _mm256_set1_epi16(1))
}

/// 32 int8 por 32 int8 (Q8_0, ambos con signo): 8 sumas de 4 productos.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn madd_i8_i8_32(w: __m256i, x: __m256i) -> __m256i {
    let wlo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w));
    let whi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w, 1));
    let xlo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(x));
    let xhi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(x, 1));
    let lo = _mm256_madd_epi16(wlo, xlo);
    let hi = _mm256_madd_epi16(whi, xhi);
    _mm256_add_epi32(lo, hi)
}

/// Bits altos de Q5 (`qh`) como 16 bytes con 0x10 donde el bit está puesto.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn q5_high_bytes(qh: u32) -> (__m128i, __m128i) {
    let bits = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
    let pick = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    let qv = _mm_set1_epi32(qh as i32);
    let lo_src = _mm_shuffle_epi8(qv, pick);
    let hi_src = _mm_shuffle_epi8(_mm_srli_epi32(qv, 16), pick);
    let zero = _mm_setzero_si128();
    let mask = _mm_set1_epi8(0x10);
    let lo = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(lo_src, bits), zero), mask);
    let hi = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(hi_src, bits), zero), mask);
    (lo, hi)
}

/// Q8_0 × activación int8.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q8_0_i8(row: &[u8], x: &[f32], cols: usize, q8: &[Q8x32]) -> f32 {
    let b = row.as_ptr();
    let mut acc = _mm256_setzero_ps();
    let mut tail = 0.0f32;
    let mut i = 0;
    let mut off = 0usize;
    let mut blk = 0usize;
    while i + 32 <= cols {
        let d = quant::f16_at_slice(row, off);
        let w = _mm256_loadu_si256(b.add(off + 2) as *const __m256i);
        let xv = _mm256_loadu_si256(q8[blk].q.as_ptr() as *const __m256i);
        let p = madd_i8_i8_32(w, xv);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d * q8[blk].d), _mm256_cvtepi32_ps(p), acc);
        i += 32;
        off += 34;
        blk += 1;
    }
    while i < cols {
        let base = (i / 32) * 34;
        let d = quant::f16_at_slice(row, base);
        let q = *row.get_unchecked(base + 2 + (i % 32)) as i8;
        tail += d * q as f32 * *x.get_unchecked(i);
        i += 1;
    }
    hsum(acc) + tail
}

/// Q5_0/Q5_1 × activación int8. `block_bytes` 22 = Q5_0 (−16 por valor),
/// 24 = Q5_1 (+m por bloque).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q5_i8(row: &[u8], x: &[f32], cols: usize, block_bytes: usize, q8: &[Q8x32]) -> f32 {
    let b = row.as_ptr();
    let add_m = block_bytes == 24;
    let mut acc = _mm256_setzero_ps();
    let mut corr = 0.0f32;
    let mut tail = 0.0f32;
    let mut i = 0;
    let mut off = 0usize;
    let mut blk = 0usize;
    while i + 32 <= cols {
        let blk_ptr = b.add(off);
        let d = quant::f16_at_slice(row, off);
        let m = if add_m {
            quant::f16_at_slice(row, off + 2)
        } else {
            0.0
        };
        let qh_off = if add_m { 4 } else { 2 };
        let qh = u32::from_le_bytes([
            *row.get_unchecked(off + qh_off),
            *row.get_unchecked(off + qh_off + 1),
            *row.get_unchecked(off + qh_off + 2),
            *row.get_unchecked(off + qh_off + 3),
        ]);
        let qs = _mm_loadu_si128(blk_ptr.add(qh_off + 4) as *const __m128i);
        let mask = _mm_set1_epi8(0x0f);
        let lo = _mm_and_si128(qs, mask);
        let hi = _mm_and_si128(_mm_srli_epi16(qs, 4), mask);
        let (hlo, hhi) = q5_high_bytes(qh);
        let lo = _mm_or_si128(lo, hlo);
        let hi = _mm_or_si128(hi, hhi);
        let q = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
        let xv = _mm256_loadu_si256(q8[blk].q.as_ptr() as *const __m256i);
        let xd = q8[blk].d;
        let bsum = q8[blk].bsum as f32;
        acc = _mm256_fmadd_ps(
            _mm256_set1_ps(d * xd),
            _mm256_cvtepi32_ps(madd_u8_i8_32(q, xv)),
            acc,
        );
        corr += if add_m {
            m * xd * bsum
        } else {
            -16.0 * d * xd * bsum
        };
        i += 32;
        off += block_bytes;
        blk += 1;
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
        let qv = if half == 0 {
            ((byte & 0x0f) as u32) | (((qh >> idx) & 1) << 4)
        } else {
            (((byte >> 4) as u32) | (((qh >> (idx + 16)) & 1) << 4))
        };
        let value = if add_m {
            d * qv as f32 + m
        } else {
            d * (qv as i32 - 16) as f32
        };
        tail += value * *x.get_unchecked(i);
        i += 1;
    }
    hsum(acc) + corr + tail
}

/// Q4_K × activación int8. Mantiene la escala/min por sub-bloque de 32 y
/// evalúa el mínimo con `bsum`, igual que el dot f32 pero sin conversiones.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_q4k_i8(row: &[u8], _x: &[f32], cols: usize, q8: &[Q8x32]) -> f32 {
    let b = row.as_ptr();
    let mut acc = _mm256_setzero_ps();
    let mut corr = 0.0f32;
    let mut block = 0usize;
    let mut off = 0usize;
    let mask = _mm256_set1_epi8(0x0f);
    while block * 256 < cols {
        let d = quant::f16_at_slice(row, off);
        let dmin = quant::f16_at_slice(row, off + 2);
        let scales = b.add(off + 4);
        let qs = b.add(off + 16);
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
            let bytes = _mm256_loadu_si256(qs.add((sb / 2) * 32) as *const __m256i);
            let nib = if sb % 2 == 1 {
                _mm256_and_si256(_mm256_srli_epi16(bytes, 4), mask)
            } else {
                _mm256_and_si256(bytes, mask)
            };
            let qb = &q8[block * 8 + sb];
            let xv = _mm256_loadu_si256(qb.q.as_ptr() as *const __m256i);
            acc = _mm256_fmadd_ps(
                _mm256_set1_ps(qb.d * d * sc[sb] as f32),
                _mm256_cvtepi32_ps(madd_u8_i8_32(nib, xv)),
                acc,
            );
            corr -= qb.d * dmin * mn[sb] as f32 * qb.bsum as f32;
        }
        block += 1;
        off += 144;
    }
    hsum(acc) + corr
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
        // Dos acumuladores: la mitad baja y la alta no comparten cadena de FMA.
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut j = 0;
        while j < 16 {
            let bytes = _mm_loadl_epi64(qs.add(j) as *const __m128i);
            let lo = _mm256_cvtepu8_epi32(_mm_and_si128(bytes, _mm_set1_epi8(0x0f)));
            let hi =
                _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(bytes, 4), _mm_set1_epi8(0x0f)));
            a0 = _mm256_fmadd_ps(mxfp4_values(lo), _mm256_loadu_ps(xp.add(i + j)), a0);
            a1 = _mm256_fmadd_ps(mxfp4_values(hi), _mm256_loadu_ps(xp.add(i + 16 + j)), a1);
            j += 8;
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_add_ps(a0, a1), acc);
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

/// Decodifica una fila MXFP4 completa a sus valores E2M1 sin escala. El factor
/// `d` de cada bloque se aplica luego, igual que en `dot_mxfp4`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn decode_mxfp4_row(row: &[u8], cols: usize, dec: &mut [f32]) {
    let blocks = cols / 32;
    let qs = row.as_ptr();
    let dp = dec.as_mut_ptr();
    for b in 0..blocks {
        let q = qs.add(b * 17 + 1);
        let mut j = 0;
        while j < 16 {
            let bytes = _mm_loadl_epi64(q.add(j) as *const __m128i);
            let lo = _mm256_cvtepu8_epi32(_mm_and_si128(bytes, _mm_set1_epi8(0x0f)));
            let hi =
                _mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(bytes, 4), _mm_set1_epi8(0x0f)));
            _mm256_storeu_ps(dp.add(b * 32 + j), mxfp4_values(lo));
            _mm256_storeu_ps(dp.add(b * 32 + 16 + j), mxfp4_values(hi));
            j += 8;
        }
    }
}

/// Una fila MXFP4 multiplicada por todos los tokens del lote.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn matmul_mxfp4_row(
    row: &[u8],
    cols: usize,
    x: &[f32],
    n_tokens: usize,
    dec: &mut [f32],
    dst: &mut [f32],
) {
    decode_mxfp4_row(row, cols, dec);
    let blocks = cols / 32;
    let mut t0 = 0;
    while t0 < n_tokens {
        let c = (n_tokens - t0).min(8);
        let mut acc = [_mm256_setzero_ps(); 8];
        for b in 0..blocks {
            let d = quant::e8m0_to_f32(*row.get_unchecked(b * 17));
            let base = b * 32;
            for (k, acc_k) in acc.iter_mut().enumerate().take(c) {
                let xp = x.as_ptr().add((t0 + k) * cols + base);
                let mut s0 = _mm256_setzero_ps();
                let mut s1 = _mm256_setzero_ps();
                let mut j = 0;
                while j < 16 {
                    s0 = _mm256_fmadd_ps(
                        _mm256_loadu_ps(dec.as_ptr().add(base + j)),
                        _mm256_loadu_ps(xp.add(j)),
                        s0,
                    );
                    s1 = _mm256_fmadd_ps(
                        _mm256_loadu_ps(dec.as_ptr().add(base + 16 + j)),
                        _mm256_loadu_ps(xp.add(16 + j)),
                        s1,
                    );
                    j += 8;
                }
                *acc_k = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_add_ps(s0, s1), *acc_k);
            }
        }
        for k in 0..c {
            dst[t0 + k] = hsum(acc[k]);
        }
        t0 += c;
    }
}

/// GEMM MXFP4: decodifica cada fila una sola vez y la multiplica por todos los
/// tokens del lote. Conserva el orden de acumulación de `dot_mxfp4`, así que el
/// resultado es bit a bit el del camino token a token.
#[cfg(target_arch = "x86_64")]
fn matmul_mxfp4_avx2(
    weights: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    n_tokens: usize,
    out: &mut [f32],
) -> Result<()> {
    let blocks = cols / 32;
    let row_bytes = blocks * 17;
    let mut tmp = vec![0.0f32; rows * n_tokens];
    tmp.par_chunks_mut(n_tokens).enumerate().for_each_init(
        || vec![0.0f32; cols],
        |dec, (r, dst)| {
            let row = &weights[r * row_bytes..(r + 1) * row_bytes];
            // SAFETY: `matmul_avx2` solo se llama tras comprobar `available()`;
            // `cols` es múltiplo de 32 y las longitudes se validaron arriba.
            unsafe { matmul_mxfp4_row(row, cols, x, n_tokens, dec, dst) };
        },
    );
    for t in 0..n_tokens {
        for r in 0..rows {
            out[t * rows + r] = tmp[r * n_tokens + t];
        }
    }
    Ok(())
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

    /// Referencia para los tipos con dot entero: pesos decuantizados por
    /// `dequant_row` y la activación ya cuantizada (d*q). Aísla el kernel de
    /// la pérdida propia de cuantizar la activación.
    fn integer_reference(qt: QuantType, row: &[u8], x: &[f32], cols: usize) -> f32 {
        let q8 = quantize_activation(x);
        let bs = qt.block_size();
        let bb = qt.block_bytes();
        let mut s = 0.0f32;
        for blk in 0..cols.div_ceil(bs) {
            let mut w = vec![0.0f32; bs];
            quant::dequant_block(qt, &row[blk * bb..(blk + 1) * bb], &mut w).unwrap();
            let base = blk * bs;
            let n = bs.min(cols - base);
            for j in 0..n {
                let i = base + j;
                let b = &q8[i / 32];
                s += w[j] * b.d * b.q[i % 32] as f32;
            }
        }
        s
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
                let integer = matches!(
                    qt,
                    QuantType::Q4K | QuantType::Q5_0 | QuantType::Q5_1 | QuantType::Q8_0
                );
                for r in 0..rows {
                    let row = &weights[r * rb..(r + 1) * rb];
                    let scalar = if integer {
                        integer_reference(qt, row, &x, cols)
                    } else {
                        quant::dequant_and_dot(qt, row, &x, cols).unwrap()
                    };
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

    /// La cuantización de activación debe quedar cerca del vector original:
    /// cota de error relativo por bloque (127 niveles).
    #[test]
    fn activation_quantization_is_close() {
        let x: Vec<f32> = (0..257)
            .map(|i| ((i as f32) * 0.37).sin() * 1.7 + 0.1)
            .collect();
        let q8 = quantize_activation(&x);
        let mut worst = 0.0f32;
        for i in 0..x.len() {
            let b = &q8[i / 32];
            let approx = b.d * b.q[i % 32] as f32;
            let amax = x[i / 32 * 32..]
                .iter()
                .take(32)
                .fold(0.0f32, |m, v| m.max(v.abs()));
            let err = (approx - x[i]).abs() / amax.max(1e-6);
            worst = worst.max(err);
        }
        assert!(worst < 0.01, "error relativo máximo {worst}");
    }

    /// El prefill por lotes debe dar exactamente lo mismo que llamar a
    /// `matvec_avx2` una vez por token: es el mismo dot y la misma
    /// cuantización de activación.
    #[test]
    fn matmul_matches_per_token_matvec() {
        if !available() {
            return;
        }
        let mut state = 0x5eed_1234_9876_abcd_u64;
        for qt in [
            QuantType::Q4K,
            QuantType::Q5_0,
            QuantType::Q5_1,
            QuantType::Q8_0,
            QuantType::MXFP4,
            QuantType::F32,
            QuantType::F16,
        ] {
            for (rows, cols, n) in [(3usize, 64usize, 5usize), (5, 96, 7)] {
                let weights = build_rows(qt, rows, cols, &mut state);
                let x: Vec<f32> = (0..n * cols)
                    .map(|i| {
                        ((lcg(&mut state) % 200) as f32 - 100.0) / 50.0 + (i % 13) as f32 * 1e-2
                    })
                    .collect();
                let mut batched = vec![0.0f32; n * rows];
                matmul_avx2(qt, &weights, rows, cols, &x, n, &mut batched).unwrap();
                let mut single = vec![0.0f32; n * rows];
                for t in 0..n {
                    matvec_avx2(
                        qt,
                        &weights,
                        rows,
                        cols,
                        &x[t * cols..(t + 1) * cols],
                        &mut single[t * rows..(t + 1) * rows],
                    )
                    .unwrap();
                }
                for i in 0..n * rows {
                    assert_eq!(
                        batched[i].to_bits(),
                        single[i].to_bits(),
                        "{qt:?} rows={rows} cols={cols} n={n} índice {i}"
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
