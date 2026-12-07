//! Decuantización y productos matriz-vector para los tipos GGML que usa OLMoE.
//!
//! Los pesos se leen directamente del payload UKJ (mmap), sin copiarlos. Cada
//! bloque se decuantiza a una pila de 256 f32 y se multiplica por la entrada.

use half::f16;
use rayon::prelude::*;

use crate::error::{Error, Result};

pub const QK_K: usize = 256;

pub(crate) const E2M1_FP4: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

pub(crate) fn e8m0_to_f32(e: u8) -> f32 {
    if e == 0 {
        0.0
    } else {
        f32::from_bits((e as u32) << 23)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantType {
    F32,
    F16,
    Q2K,
    Q3K,
    Q6K,
    Q4K,
    Q5_0,
    Q5_1,
    Q8_0,
    MXFP4,
}

impl QuantType {
    pub fn from_ggml(value: u32) -> Result<Self> {
        match value {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            10 => Ok(Self::Q2K),
            11 => Ok(Self::Q3K),
            12 => Ok(Self::Q4K),
            14 => Ok(Self::Q6K),
            2 => Ok(Self::Q4K),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            39 => Ok(Self::MXFP4),
            other => Err(Error::new(format!(
                "tipo GGML {other} no soportado por el motor CPU (F32, F16, Q2_K, Q3_K, Q4_K, Q5_0, Q5_1, Q6_K, Q8_0, MXFP4)"
            ))),
        }
    }

    pub fn block_size(self) -> usize {
        match self {
            Self::F32 => 1,
            Self::F16 => 1,
            Self::Q2K => 256,
            Self::Q3K => 256,
            Self::Q6K => 256,
            Self::Q4K => 256,
            Self::Q5_0 => 32,
            Self::Q5_1 => 32,
            Self::Q8_0 => 32,
            Self::MXFP4 => 32,
        }
    }

    pub fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q6K => 210,
            Self::Q4K => 144,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::MXFP4 => 17,
        }
    }

    pub fn row_bytes(self, cols: usize) -> Result<usize> {
        let bs = self.block_size();
        let blocks = (cols + bs - 1) / bs;
        Ok(blocks * self.block_bytes())
    }
}

fn f16_at(bytes: &[u8], off: usize) -> f32 {
    f16::from_bits(u16::from_le_bytes([bytes[off], bytes[off + 1]])).to_f32()
}

/// Igual que `f16_at`, para las rutas SIMD que indexan una fila completa.
#[inline]
pub(crate) fn f16_at_slice(bytes: &[u8], off: usize) -> f32 {
    f16_at(bytes, off)
}

fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

/// Decuantiza un bloque completo (256 valores) a `out`.
pub fn dequant_block(qt: QuantType, bytes: &[u8], out: &mut [f32]) -> Result<()> {
    if out.len() < qt.block_size() {
        return Err(Error::new("buffer de decuantización demasiado pequeño"));
    }
    match qt {
        QuantType::Q2K => {
            if bytes.len() < 84 {
                return Err(Error::new("bloque Q2_K truncado"));
            }
            let d = f16_at(bytes, 80);
            let dmin = f16_at(bytes, 82);
            let scales = &bytes[0..16];
            let qs = &bytes[16..80];
            let mut is = 0;
            let mut y = 0;
            for chunk in 0..2 {
                let q = &qs[chunk * 32..chunk * 32 + 32];
                let mut shift = 0;
                for _ in 0..4 {
                    let sc = scales[is];
                    is += 1;
                    let dl = d * (sc & 0x0f) as f32;
                    let ml = dmin * (sc >> 4) as f32;
                    for &v in &q[..16] {
                        out[y] = dl * ((v >> shift) & 3) as f32 - ml;
                        y += 1;
                    }
                    let sc = scales[is];
                    is += 1;
                    let dl = d * (sc & 0x0f) as f32;
                    let ml = dmin * (sc >> 4) as f32;
                    for &v in &q[16..] {
                        out[y] = dl * ((v >> shift) & 3) as f32 - ml;
                        y += 1;
                    }
                    shift += 2;
                }
            }
            Ok(())
        }
        QuantType::Q3K => {
            if bytes.len() < 110 {
                return Err(Error::new("bloque Q3_K truncado"));
            }
            let hmask = &bytes[0..32];
            let qs = &bytes[32..96];
            let raw_scales = &bytes[96..108];
            let d_all = f16_at(bytes, 108);

            const KMASK1: u32 = 0x0303_0303;
            const KMASK2: u32 = 0x0f0f_0f0f;
            let mut aux = [0u32; 4];
            aux[0] = read_u32_le(raw_scales, 0);
            aux[1] = read_u32_le(raw_scales, 4);
            aux[2] = read_u32_le(raw_scales, 8);
            let tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
            aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
            aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
            aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
            let mut scales = [0i8; 16];
            for (i, slot) in scales.iter_mut().enumerate() {
                *slot = aux[i / 4].to_le_bytes()[i % 4] as i8;
            }

            let mut m = 1u8;
            let mut is = 0;
            let mut y = 0;
            for chunk in 0..2 {
                let q = &qs[chunk * 32..chunk * 32 + 32];
                let mut shift = 0;
                for _ in 0..4 {
                    for scale_index in 0..2 {
                        let dl = d_all * (scales[is] as f32 - 32.0);
                        for i in 0..16 {
                            let idx = i + 16 * scale_index;
                            let mut qv = ((q[idx] >> shift) & 3) as i8;
                            if hmask[idx] & m == 0 {
                                qv -= 4;
                            }
                            out[y] = dl * qv as f32;
                            y += 1;
                        }
                        is += 1;
                    }
                    shift += 2;
                    m <<= 1;
                }
            }
            Ok(())
        }
        QuantType::Q6K => {
            if bytes.len() < 210 {
                return Err(Error::new("bloque Q6_K truncado"));
            }
            let ql = &bytes[0..128];
            let qh = &bytes[128..192];
            let scales = &bytes[192..208];
            let d = f16_at(bytes, 208);
            for chunk in 0..2 {
                let ql = &ql[chunk * 64..chunk * 64 + 64];
                let qh = &qh[chunk * 32..chunk * 32 + 32];
                let sc = &scales[chunk * 8..chunk * 8 + 8];
                let base = chunk * 128;
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = ((ql[l] & 0x0f) | ((qh[l] & 3) << 4)) as i8 - 32;
                    let q2 = ((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                    let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                    let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
                    out[base + l] = d * (sc[is] as i8 as f32) * q1 as f32;
                    out[base + l + 32] = d * (sc[is + 2] as i8 as f32) * q2 as f32;
                    out[base + l + 64] = d * (sc[is + 4] as i8 as f32) * q3 as f32;
                    out[base + l + 96] = d * (sc[is + 6] as i8 as f32) * q4 as f32;
                }
            }
            Ok(())
        }
        QuantType::Q4K => {
            if bytes.len() < 144 {
                return Err(Error::new("bloque Q4_K truncado"));
            }
            let d = f16_at(bytes, 0);
            let dmin = f16_at(bytes, 2);
            let scales = &bytes[4..16];
            let qs = &bytes[16..144];
            let mut sc = [0u8; 8];
            let mut m = [0u8; 8];
            for i in 0..4 {
                sc[i] = scales[i] & 63;
                m[i] = scales[i + 4] & 63;
            }
            for i in 0..4 {
                sc[i + 4] = (scales[i + 8] & 0xF) | ((scales[i] >> 6) << 4);
                m[i + 4] = (scales[i + 8] >> 4) | ((scales[i + 4] >> 6) << 4);
            }
            let mut is = 0;
            for chunk in 0..4 {
                let q = &qs[chunk * 32..chunk * 32 + 32];
                let d1 = d * sc[is] as f32;
                let m1 = dmin * m[is] as f32;
                let d2 = d * sc[is + 1] as f32;
                let m2 = dmin * m[is + 1] as f32;
                for l in 0..32 {
                    out[chunk * 64 + l] = d1 * (q[l] & 0xF) as f32 - m1;
                }
                for l in 0..32 {
                    out[chunk * 64 + 32 + l] = d2 * (q[l] >> 4) as f32 - m2;
                }
                is += 2;
            }
            Ok(())
        }
        QuantType::Q8_0 => {
            if bytes.len() < 34 {
                return Err(Error::new("bloque Q8_0 truncado"));
            }
            let d = f16_at(bytes, 0);
            for i in 0..32 {
                out[i] = d * (bytes[2 + i] as i8 as f32);
            }
            Ok(())
        }
        QuantType::Q5_0 => {
            if bytes.len() < 22 {
                return Err(Error::new("bloque Q5_0 truncado"));
            }
            let d = f16_at(bytes, 0);
            let qh = u32::from_le_bytes([bytes[2], bytes[3], bytes[4], bytes[5]]);
            let qs = &bytes[6..22];
            for i in 0..16 {
                let xh_0 = ((qh >> i) & 1) << 4;
                let xh_1 = ((qh >> (i + 16)) & 1) << 4;
                let q0 = ((qs[i] & 0x0F) as u32 | xh_0) as i32 - 16;
                let q1 = ((qs[i] >> 4) as u32 | xh_1) as i32 - 16;
                out[i] = d * q0 as f32;
                out[i + 16] = d * q1 as f32;
            }
            Ok(())
        }
        QuantType::Q5_1 => {
            if bytes.len() < 24 {
                return Err(Error::new("bloque Q5_1 truncado"));
            }
            let d = f16_at(bytes, 0);
            let m = f16_at(bytes, 2);
            let qh = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            let qs = &bytes[8..24];
            for i in 0..16 {
                let xh_0 = ((qh >> i) & 1) << 4;
                let xh_1 = ((qh >> (i + 16)) & 1) << 4;
                let q0 = (qs[i] & 0x0F) as u32 | xh_0;
                let q1 = (qs[i] >> 4) as u32 | xh_1;
                out[i] = d * q0 as f32 + m;
                out[i + 16] = d * q1 as f32 + m;
            }
            Ok(())
        }
        QuantType::MXFP4 => {
            if bytes.len() < 17 {
                return Err(Error::new("bloque MXFP4 truncado"));
            }
            let d = e8m0_to_f32(bytes[0]);
            let qs = &bytes[1..17];
            for i in 0..16 {
                out[i] = d * E2M1_FP4[(qs[i] & 0x0F) as usize];
            }
            for i in 0..16 {
                out[i + 16] = d * E2M1_FP4[(qs[i] >> 4) as usize];
            }
            Ok(())
        }
        _ => Err(Error::new("dequant_block solo acepta tipos cuantizados")),
    }
}

pub fn dequant_row(qt: QuantType, bytes: &[u8], cols: usize, out: &mut [f32]) -> Result<()> {
    match qt {
        QuantType::F32 => {
            for (i, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
                out[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
            Ok(())
        }
        QuantType::F16 => {
            for (i, chunk) in bytes.as_chunks::<2>().0.iter().enumerate() {
                out[i] = f16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32();
            }
            Ok(())
        }
        _ => {
            let bs = qt.block_size();
            let bb = qt.block_bytes();
            let blocks = cols.div_ceil(bs);
            for b in 0..blocks {
                let start = b * bs;
                let n = bs.min(cols - start);
                dequant_block(qt, &bytes[b * bb..b * bb + bb], &mut out[start..start + n])?;
            }
            Ok(())
        }
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let mut i = 0;
    while i + 4 <= a.len() {
        acc0 += a[i] * b[i];
        acc1 += a[i + 1] * b[i + 1];
        acc2 += a[i + 2] * b[i + 2];
        acc3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    while i < a.len() {
        acc0 += a[i] * b[i];
        i += 1;
    }
    (acc0 + acc1) + (acc2 + acc3)
}

/// Decuantiza una fila y la multiplica por `x` (ruta escalar de respaldo).
pub(crate) fn dequant_and_dot(qt: QuantType, row: &[u8], x: &[f32], cols: usize) -> Result<f32> {
    if matches!(qt, QuantType::F32 | QuantType::F16) {
        let mut tmp = vec![0.0f32; cols];
        dequant_row(qt, row, cols, &mut tmp)?;
        return Ok(dot(&tmp, x));
    }
    let bs = qt.block_size();
    let bb = qt.block_bytes();
    let blocks = cols.div_ceil(bs);
    let mut acc = 0.0f32;
    // El bloque se decuantiza completo (256 valores en los K-quants) y solo
    // se multiplica la parte válida de la última columna parcial.
    let mut tmp = [0.0f32; QK_K];
    for b in 0..blocks {
        let start = b * bs;
        let n = bs.min(cols - start);
        dequant_block(qt, &row[b * bb..b * bb + bb], &mut tmp)?;
        acc += dot(&tmp[..n], &x[start..start + n]);
    }
    Ok(acc)
}

/// `out[t*rows + r] = dot(weights[row], x[t])` para varios tokens.
///
/// En máquinas con AVX2 se usa el GEMM de `gemv`, que lee cada fila de pesos
/// una sola vez. La ruta escalar cae a un `matvec` por token.
pub fn matmul_tokens(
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
        return Err(Error::new(format!(
            "pesos de {} bytes no coinciden con {rows}x{cols} ({})",
            weights.len(),
            rows * row_bytes
        )));
    }
    if x.len() != n_tokens * cols || out.len() != n_tokens * rows {
        return Err(Error::new(
            "matmul_tokens: dimensiones de entrada/salida inválidas",
        ));
    }
    if n_tokens == 0 {
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    if crate::gemv::available() && !matches!(qt, QuantType::Q2K | QuantType::Q3K | QuantType::Q6K) {
        return crate::gemv::matmul_avx2(qt, weights, rows, cols, x, n_tokens, out);
    }
    for t in 0..n_tokens {
        matvec(
            qt,
            weights,
            rows,
            cols,
            &x[t * cols..(t + 1) * cols],
            &mut out[t * rows..(t + 1) * rows],
        )?;
    }
    Ok(())
}

/// `out[row] = dot(weights[row], x)` con `rows` filas de `cols` elementos.
pub fn matvec(
    qt: QuantType,
    weights: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let row_bytes = qt.row_bytes(cols)?;
    if weights.len() != rows * row_bytes {
        return Err(Error::new(format!(
            "pesos de {} bytes no coinciden con {rows}x{cols} ({})",
            weights.len(),
            rows * row_bytes
        )));
    }
    if x.len() != cols || out.len() != rows {
        return Err(Error::new(
            "matvec: dimensiones de entrada/salida inválidas",
        ));
    }
    #[cfg(target_arch = "x86_64")]
    if crate::gemv::available() && !matches!(qt, QuantType::Q2K | QuantType::Q3K | QuantType::Q6K) {
        return crate::gemv::matvec_avx2(qt, weights, rows, cols, x, out);
    }
    match qt {
        QuantType::F32 | QuantType::F16 => {
            out.par_iter_mut().enumerate().for_each(|(r, value)| {
                let mut row = vec![0.0f32; cols];
                dequant_row(
                    qt,
                    &weights[r * row_bytes..(r + 1) * row_bytes],
                    cols,
                    &mut row,
                )
                .expect("fila F32/F16 válida");
                *value = dot(&row, x);
            });
        }
        _ => {
            let bs = qt.block_size();
            let bb = qt.block_bytes();
            let blocks = cols.div_ceil(bs);
            out.par_iter_mut().enumerate().for_each(|(r, value)| {
                let mut acc = 0.0f32;
                let mut tmp = [0.0f32; QK_K];
                let row = &weights[r * row_bytes..(r + 1) * row_bytes];
                for b in 0..blocks {
                    let start = b * bs;
                    let n = bs.min(cols - start);
                    dequant_block(qt, &row[b * bb..b * bb + bb], &mut tmp)
                        .expect("bloque cuantizado válido");
                    acc += dot(&tmp[..n], &x[start..start + n]);
                }
                *value = acc;
            });
        }
    }
    Ok(())
}

/// `out[r * seq + t] = dot(weights[r], xs[t])`; el resultado queda por filas.
pub fn matmul(
    qt: QuantType,
    weights: &[u8],
    rows: usize,
    cols: usize,
    xs: &[f32],
    seq: usize,
    out: &mut [f32],
) -> Result<()> {
    let row_bytes = qt.row_bytes(cols)?;
    if weights.len() != rows * row_bytes {
        return Err(Error::new(format!(
            "pesos de {} bytes no coinciden con {rows}x{cols} ({})",
            weights.len(),
            rows * row_bytes
        )));
    }
    if xs.len() != seq * cols || out.len() != rows * seq {
        return Err(Error::new("matmul: dimensiones inválidas"));
    }
    match qt {
        QuantType::F32 | QuantType::F16 => {
            out.par_chunks_mut(seq).enumerate().for_each(|(r, dst)| {
                let mut row = vec![0.0f32; cols];
                dequant_row(
                    qt,
                    &weights[r * row_bytes..(r + 1) * row_bytes],
                    cols,
                    &mut row,
                )
                .expect("fila F32/F16 válida");
                for (d, xrow) in dst.iter_mut().zip(xs.chunks_exact(cols)).take(seq) {
                    *d = dot(&row, xrow);
                }
            });
        }
        _ => {
            let bs = qt.block_size();
            let bb = qt.block_bytes();
            let blocks = cols.div_ceil(bs);
            out.par_chunks_mut(seq).enumerate().for_each(|(r, dst)| {
                let row = &weights[r * row_bytes..(r + 1) * row_bytes];
                let mut tmp = [0.0f32; QK_K];
                dst[..seq].fill(0.0);
                for b in 0..blocks {
                    let start = b * bs;
                    let n = bs.min(cols - start);
                    dequant_block(qt, &row[b * bb..b * bb + bb], &mut tmp)
                        .expect("bloque cuantizado válido");
                    for (d, xrow) in dst.iter_mut().zip(xs.chunks_exact(cols)).take(seq) {
                        *d += dot(&tmp[..n], &xrow[start..start + n]);
                    }
                }
            });
        }
    }
    Ok(())
}

/// Convierte una salida por filas `[rows][seq]` a `[seq][rows]`.
pub fn rows_to_seq(src: &[f32], rows: usize, seq: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; src.len()];
    for r in 0..rows {
        for t in 0..seq {
            dst[t * rows + r] = src[r * seq + t];
        }
    }
    dst
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q2k_block(d: f32, dmin: f32, scale: u8) -> Vec<u8> {
        let mut b = vec![0u8; 84];
        for s in &mut b[0..16] {
            *s = scale;
        }
        b[16..80].fill(0b01_01_01_01);
        b[80..82].copy_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
        b[82..84].copy_from_slice(&f16::from_f32(dmin).to_bits().to_le_bytes());
        b
    }

    #[test]
    fn q2k_dequant_simple() {
        let b = q2k_block(1.0, 0.5, 0x21);
        let mut out = [0.0f32; QK_K];
        dequant_block(QuantType::Q2K, &b, &mut out).unwrap();
        // scale = 1, min = 2, q = 1 -> 1*1 - 0.5*2 = 0
        for v in out {
            assert!((v - 0.0).abs() < 1e-6);
        }
    }

    #[test]
    fn matvec_f32_matches_naive() {
        let rows = 4;
        let cols = 8;
        let mut w = vec![0.0f32; rows * cols];
        for (i, v) in w.iter_mut().enumerate() {
            *v = (i as f32) * 0.25 - 1.0;
        }
        let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x = [0.5f32, -1.0, 2.0, 0.0, 1.5, 0.25, -0.75, 3.0];
        let mut out = vec![0.0f32; rows];
        matvec(QuantType::F32, &bytes, rows, cols, &x, &mut out).unwrap();
        for r in 0..rows {
            let expected: f32 = (0..cols).map(|c| w[r * cols + c] * x[c]).sum();
            assert!((out[r] - expected).abs() < 1e-4);
        }
    }

    #[test]
    fn matmul_f32_matches_matvec() {
        let rows = 3;
        let cols = 8;
        let mut w = vec![0.0f32; rows * cols];
        for (i, v) in w.iter_mut().enumerate() {
            *v = ((i * 7) % 11) as f32 * 0.1;
        }
        let bytes: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        let xs = [
            0.5f32, -1.0, 2.0, 0.0, 1.5, 0.25, -0.75, 3.0, 1.0, 0.0, -2.0, 0.5, 0.25, -1.0, 2.0,
            0.0,
        ];
        let mut out = vec![0.0f32; rows * 2];
        matmul(QuantType::F32, &bytes, rows, cols, &xs, 2, &mut out).unwrap();
        for t in 0..2 {
            for r in 0..rows {
                let expected: f32 = (0..cols).map(|c| w[r * cols + c] * xs[t * cols + c]).sum();
                assert!((out[r * 2 + t] - expected).abs() < 1e-4);
            }
        }
    }

    /// Q8_0 agrupa 32 valores por bloque: una fila de 64 columnas son 2
    /// bloques, no 0 como asumía el cálculo con QK_K fijo.
    #[test]
    fn q8_0_row_uses_32_value_blocks() {
        let cols = 64;
        let mut bytes = Vec::new();
        for block in 0..2 {
            bytes.extend(f16::from_f32(0.5).to_bits().to_le_bytes());
            for i in 0..32 {
                let q = (block * 32 + i) as i8 - 32;
                bytes.push(q as u8);
            }
        }
        let mut out = vec![0.0f32; cols];
        dequant_row(QuantType::Q8_0, &bytes, cols, &mut out).unwrap();
        for i in 0..cols {
            let expected = 0.5 * (i as i8 - 32) as f32;
            assert!((out[i] - expected).abs() < 1e-6, "col {i}: {}", out[i]);
        }
        // matvec debe recorrer los mismos bloques.
        let x = vec![1.0f32; cols];
        let mut y = vec![0.0f32; 1];
        matvec(QuantType::Q8_0, &bytes, 1, cols, &x, &mut y).unwrap();
        let expected: f32 = out.iter().sum();
        assert!((y[0] - expected).abs() < 1e-4);
    }

    /// MXFP4: exponente compartido E8M0 y nibbles E2M1; 32 valores por bloque.
    #[test]
    fn mxfp4_row_dequantizes_all_blocks() {
        let cols = 64;
        let mut bytes = Vec::new();
        for _ in 0..2 {
            bytes.push(127); // 2^(127-127) = 1.0
                             // nibble bajo = 2 (1.0), nibble alto = 4 (2.0)
            bytes.extend(std::iter::repeat(0x42u8).take(16));
        }
        let mut out = vec![0.0f32; cols];
        dequant_row(QuantType::MXFP4, &bytes, cols, &mut out).unwrap();
        for i in 0..cols {
            let expected = if i % 32 < 16 { 1.0 } else { 2.0 };
            assert!((out[i] - expected).abs() < 1e-6, "col {i}: {}", out[i]);
        }
    }

    #[test]
    fn block_size_is_per_type() {
        assert_eq!(QuantType::Q4K.block_size(), 256);
        assert_eq!(QuantType::Q8_0.block_size(), 32);
        assert_eq!(QuantType::MXFP4.block_size(), 32);
        assert_eq!(QuantType::Q8_0.row_bytes(2880).unwrap(), 90 * 34);
    }
}
