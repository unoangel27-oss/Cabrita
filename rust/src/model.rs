//! Motor de inferencia CPU para OLMoE leído directamente de un `.ukj`.
//!
//! Los pesos no se copian: se mapea el archivo completo y cada tensor se
//! decuantiza por bloques al vuelo. El KV cache es la única memoria que crece
//! con la conversación.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::path::PathBuf;
use std::time::Instant;

use memmap2::{Mmap, MmapOptions};
use serde_json::Value;

use crate::error::{Error, Result};
use crate::format::{validate_header, Header, SUBS_MAGIC};
use crate::operators::{
    ExecutionMapEntry, FrozenSubtree, LayerGroupsState, OperatorConfig, OperatorEvent, SessionLog,
    TicControl, TicReport, TicState, TicsTracker,
};
use crate::quant::{self, dequant_row, QuantType};
use crate::reader::{SubsFile, UkjFile};
use crate::tokenizer::Tokenizer;

pub const PAGE_SIZE: usize = 4096;

#[cfg(unix)]
pub(crate) const MADV_WILLNEED: i32 = libc::MADV_WILLNEED;
#[cfg(unix)]
pub(crate) const MADV_DONTNEED: i32 = libc::MADV_DONTNEED;
#[cfg(not(unix))]
pub(crate) const MADV_WILLNEED: i32 = 3;
#[cfg(not(unix))]
pub(crate) const MADV_DONTNEED: i32 = 4;

/// Presupuesto por defecto de la caché de expertos (MB). `0` vuelve al
/// streaming capa a capa con `MADV_DONTNEED`.
pub const DEFAULT_EXPERT_CACHE_MB: usize = 3072;

/// El prefetch por slab es opt-in (`CABRITA_SUBS_PREFETCH=1`): en F5.3.b no
/// mejoró de forma medible ni la ruta real (el hash ya deja el fichero en page
/// cache) ni el prefill frío tras `--drop-page-cache`. El presupuesto se puede
/// ajustar con `CABRITA_PREFETCH_MB` (64 MB decimales por capa por defecto).
fn prefetch_enabled() -> bool {
    matches!(std::env::var("CABRITA_SUBS_PREFETCH").as_deref(), Ok("1"))
}

/// Presupuesto por capa en MB decimales (`CABRITA_PREFETCH_MB`).
fn prefetch_budget_mb() -> u64 {
    std::env::var("CABRITA_PREFETCH_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_PREFETCH_MB)
}

fn expert_cache_bytes() -> usize {
    static BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        std::env::var("CABRITA_EXPERT_CACHE_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(DEFAULT_EXPERT_CACHE_MB)
            * 1024
            * 1024
    })
}

/// Caché LRU de subparámetros: guarda qué expertos siguen desplegados y
/// suelta (`MADV_DONTNEED`) los menos usados cuando se excede el presupuesto.
/// Así el RSS queda acotado sin liberar y volver a tocar toda la capa en cada
/// token.
struct ExpertCache {
    budget: usize,
    bytes: usize,
    entries: std::collections::VecDeque<(usize, usize)>,
    ranges: std::collections::HashMap<(usize, usize), Vec<(usize, usize, usize)>>,
}

impl ExpertCache {
    fn new(budget: usize) -> Self {
        Self {
            budget,
            bytes: 0,
            entries: std::collections::VecDeque::new(),
            ranges: std::collections::HashMap::new(),
        }
    }

    fn enabled(&self) -> bool {
        self.budget > 0
    }

    /// Registra `key` (MRU) y devuelve los rangos de los expertos desalojados.
    fn touch(
        &mut self,
        key: (usize, usize),
        ranges: Vec<(usize, usize, usize)>,
    ) -> Vec<Vec<(usize, usize, usize)>> {
        if !self.enabled() {
            return Vec::new();
        }
        if let Some(pos) = self.entries.iter().position(|&k| k == key) {
            self.entries.remove(pos);
            self.entries.push_back(key);
            return Vec::new();
        }
        let bytes: usize = ranges.iter().map(|r| r.2).sum();
        self.ranges.insert(key, ranges);
        self.entries.push_back(key);
        self.bytes += bytes;
        let mut evicted = Vec::new();
        while self.bytes > self.budget {
            let Some(old) = self.entries.pop_front() else {
                break;
            };
            if old == key {
                self.entries.push_back(old);
                break;
            }
            if let Some(rs) = self.ranges.remove(&old) {
                self.bytes -= rs.iter().map(|r| r.2).sum::<usize>();
                evicted.push(rs);
            }
        }
        evicted
    }

    fn is_resident(&self, key: (usize, usize)) -> bool {
        self.ranges.contains_key(&key)
    }

    /// Olvida las entradas de una capa cuando sus páginas se sueltan por un
    /// tic de grupo de capas apagado.
    fn drop_layer(&mut self, layer: usize) {
        self.entries.retain(|&(l, _)| l != layer);
        self.ranges.retain(|&(l, _), _| l != layer);
        self.bytes = self.ranges.values().flatten().map(|r| r.2).sum();
    }
}

fn profile_enabled() -> bool {
    static PROFILE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PROFILE.get_or_init(|| std::env::var("CABRITA_PROFILE").is_ok())
}

/// `true` si el prefill procesa el prompt por lotes (GEMM). `CABRITA_NO_BATCH_PREFILL=1`
/// vuelve al camino token a token para comparar o depurar.
fn batch_prefill_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("CABRITA_NO_BATCH_PREFILL").is_err())
}

fn stream_layers() -> bool {
    static STREAM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *STREAM.get_or_init(|| std::env::var("CABRITA_NO_STREAM").is_err())
}

/// `madvise` portátil: en Windows es un no-op; la carga se hace tocando páginas.
#[cfg(unix)]
pub(crate) unsafe fn madvise_range(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32 {
    libc::madvise(addr as *mut libc::c_void, len, advice)
}

#[cfg(not(unix))]
pub(crate) unsafe fn madvise_range(_addr: *mut std::ffi::c_void, _len: usize, _advice: i32) -> i32 {
    0
}

#[derive(Debug, Clone)]
pub struct OlmoeConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub experts: usize,
    pub top_k: usize,
    pub vocab: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub context: usize,
    pub rope_scaling_type: String,
    pub rope_scaling_factor: f32,
    pub rope_scaling_original_context: usize,
    pub(crate) inv_freq: Vec<f32>,
}

fn meta_u64(meta: &serde_json::Map<String, Value>, key: &str) -> Result<usize> {
    meta.get(key)
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .ok_or_else(|| Error::new(format!("falta el metadato {key} en la cabecera")))
}

fn meta_f32(meta: &serde_json::Map<String, Value>, key: &str, default: f32) -> f32 {
    meta.get(key)
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .unwrap_or(default)
}

impl OlmoeConfig {
    pub fn from_header(header: &Header) -> Result<Self> {
        let meta = header
            .model
            .metadata
            .as_object()
            .ok_or_else(|| Error::new("la cabecera no contiene model.metadata"))?;
        let arch = meta
            .get("general.architecture")
            .and_then(Value::as_str)
            .unwrap_or("");
        if arch != "olmoe" {
            return Err(Error::new(format!(
                "arquitectura '{arch}' no soportada por el motor OLMoE"
            )));
        }
        let hidden = meta_u64(meta, "olmoe.embedding_length")?;
        let layers = meta_u64(meta, "olmoe.block_count")?;
        let heads = meta_u64(meta, "olmoe.attention.head_count")?;
        let kv_heads = meta_u64(meta, "olmoe.attention.head_count_kv")?;
        let intermediate = meta_u64(meta, "olmoe.feed_forward_length")?;
        let experts = meta_u64(meta, "olmoe.expert_count")?;
        let top_k = meta_u64(meta, "olmoe.expert_used_count")?;
        let context = meta_u64(meta, "olmoe.context_length")?;
        let vocab = meta
            .get("tokenizer.ggml.tokens")
            .and_then(Value::as_array)
            .map(|a| a.len())
            .unwrap_or(0);
        if vocab == 0 {
            return Err(Error::new("la cabecera no declara el vocabulario"));
        }
        if heads == 0 || hidden % heads != 0 {
            return Err(Error::new("head_count incompatible con hidden_size"));
        }
        if kv_heads == 0 || kv_heads > heads || heads % kv_heads != 0 {
            return Err(Error::new("head_count_kv inválido"));
        }
        let head_dim = hidden / heads;
        let eps = meta_f32(meta, "olmoe.attention.layer_norm_rms_epsilon", 1e-5);
        let rope_theta = meta_f32(meta, "olmoe.rope.freq_base", 10000.0);
        let inv_freq = (0..head_dim / 2)
            .map(|i| 1.0 / rope_theta.powf((2 * i) as f32 / head_dim as f32))
            .collect();
        Ok(Self {
            hidden,
            layers,
            heads,
            kv_heads,
            head_dim,
            intermediate,
            experts,
            top_k,
            vocab,
            eps,
            rope_theta,
            context,
            rope_scaling_type: "none".to_string(),
            rope_scaling_factor: 1.0,
            rope_scaling_original_context: context,
            inv_freq,
        })
    }
}

impl GptOssConfig {
    pub fn from_header(header: &Header) -> Result<Self> {
        let meta = header
            .model
            .metadata
            .as_object()
            .ok_or_else(|| Error::new("la cabecera no contiene model.metadata"))?;
        let arch = meta
            .get("general.architecture")
            .and_then(Value::as_str)
            .unwrap_or("");
        if arch != "gpt-oss" && arch != "gpt_oss" {
            return Err(Error::new(format!(
                "arquitectura '{arch}' no soportada por el motor GptOss"
            )));
        }
        let hidden = meta_u64(meta, "gpt-oss.embedding_length")?;
        let layers = meta_u64(meta, "gpt-oss.block_count")?;
        let heads = meta_u64(meta, "gpt-oss.attention.head_count")?;
        let kv_heads = meta_u64(meta, "gpt-oss.attention.head_count_kv")?;
        let intermediate = meta_u64(meta, "gpt-oss.feed_forward_length")?;
        let experts = meta_u64(meta, "gpt-oss.expert_count")?;
        let top_k = meta_u64(meta, "gpt-oss.expert_used_count")?;
        let context = meta_u64(meta, "gpt-oss.context_length")?;
        let vocab = meta
            .get("tokenizer.ggml.tokens")
            .and_then(Value::as_array)
            .map(|a| a.len())
            .unwrap_or(0);
        if vocab == 0 {
            return Err(Error::new("la cabecera no declara el vocabulario"));
        }
        if heads == 0 || hidden % heads != 0 {
            return Err(Error::new("head_count incompatible con hidden_size"));
        }
        if kv_heads == 0 || kv_heads > heads || heads % kv_heads != 0 {
            return Err(Error::new("head_count_kv inválido"));
        }
        let head_dim = meta
            .get("gpt-oss.attention.key_length")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(hidden / heads);
        let sliding_window = meta
            .get("gpt-oss.attention.sliding_window")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(0);
        let eps = meta_f32_opts(meta, "gpt-oss.attention.layer_norm_rms_epsilon", 1e-5);
        let rope_theta = meta_f32_opts(meta, "gpt-oss.rope.freq_base", 10000.0);
        let rope_scaling_type = meta
            .get("gpt-oss.rope.scaling.type")
            .and_then(Value::as_str)
            .unwrap_or("none")
            .to_string();
        let rope_scaling_factor = meta_f32_opts(meta, "gpt-oss.rope.scaling.factor", 1.0);
        let rope_scaling_original_context = meta
            .get("gpt-oss.rope.scaling.original_context_length")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(context);
        let rope_mode = std::env::var("CABRITA_ROPE").unwrap_or_default();
        let plain: Vec<f32> = (0..head_dim / 2)
            .map(|i| 1.0 / rope_theta.powf((2 * i) as f32 / head_dim as f32))
            .collect();
        let (inv_freq, rope_attn_factor) = if rope_mode.eq_ignore_ascii_case("plain") {
            (plain, 1.0)
        } else if rope_mode.eq_ignore_ascii_case("linear") {
            let f = rope_scaling_factor.max(1.0);
            (plain.iter().map(|v| v / f).collect(), 1.0)
        } else if rope_scaling_type.eq_ignore_ascii_case("yarn") {
            yarn_inv_freq(
                head_dim,
                rope_theta,
                rope_scaling_factor,
                rope_scaling_original_context,
            )
        } else {
            (
                (0..head_dim / 2)
                    .map(|i| 1.0 / rope_theta.powf((2 * i) as f32 / head_dim as f32))
                    .collect(),
                1.0,
            )
        };
        Ok(Self {
            hidden,
            layers,
            heads,
            kv_heads,
            head_dim,
            intermediate,
            experts,
            top_k,
            vocab,
            eps,
            rope_theta,
            context,
            sliding_window,
            rope_scaling_type,
            rope_scaling_factor,
            rope_scaling_original_context,
            rope_attn_factor,
            inv_freq,
        })
    }

    pub fn into_parts(self) -> (OlmoeConfig, GptOssParams) {
        (
            OlmoeConfig {
                hidden: self.hidden,
                layers: self.layers,
                heads: self.heads,
                kv_heads: self.kv_heads,
                head_dim: self.head_dim,
                intermediate: self.intermediate,
                experts: self.experts,
                top_k: self.top_k,
                vocab: self.vocab,
                eps: self.eps,
                rope_theta: self.rope_theta,
                context: self.context,
                rope_scaling_type: self.rope_scaling_type,
                rope_scaling_factor: self.rope_scaling_factor,
                rope_scaling_original_context: self.rope_scaling_original_context,
                inv_freq: self.inv_freq,
            },
            GptOssParams {
                sliding_window: self.sliding_window,
                limit: 7.0,
                alpha: 1.702,
                rope_attn_factor: self.rope_attn_factor,
            },
        )
    }
}

/// Parámetros propios de gpt-oss que no encajan en `OlmoeConfig`.
#[derive(Debug, Clone, Copy)]
pub struct GptOssParams {
    /// Ventana deslizante de atención (0 = desactivada). gpt-oss alterna
    /// capas con ventana (pares) y atención completa (impares).
    pub sliding_window: usize,
    /// Tope de las activaciones del experto (7.0 en gpt-oss).
    pub limit: f32,
    /// Pendiente del sigmoide de la puerta (1.702 en gpt-oss).
    pub alpha: f32,
    /// Escala de magnitud de RoPE YaRN aplicada a cos/sin.
    pub rope_attn_factor: f32,
}

/// Frecuencias inversas de RoPE con corrección YaRN (beta_fast=32,
/// beta_slow=1, que son los valores de gpt-oss). Devuelve también el
/// `attn_factor` que escala la magnitud de la rotación.
fn yarn_inv_freq(
    head_dim: usize,
    theta: f32,
    factor: f32,
    original_context: usize,
) -> (Vec<f32>, f32) {
    let dim = head_dim as f64;
    let base = theta as f64;
    let factor = factor.max(1.0) as f64;
    let orig = original_context.max(1) as f64;
    let n = head_dim / 2;
    let correction = |num_rot: f64| -> f64 {
        (dim * (orig / (num_rot * 2.0 * std::f64::consts::PI)).ln()) / (2.0 * base.ln())
    };
    // La referencia de gpt-oss usa los valores exactos (sin floor/ceil):
    // redondear desplaza la rampa de interpolación de las frecuencias bajas.
    let low = correction(32.0).max(0.0);
    let high = correction(1.0).min((n.saturating_sub(1)) as f64);
    let mut inv = Vec::with_capacity(n);
    for i in 0..n {
        let pos_freq = 1.0 / base.powf((2 * i) as f64 / dim);
        let ramp = if (high - low).abs() < 1e-9 {
            if i as f64 > low {
                1.0
            } else {
                0.0
            }
        } else {
            ((i as f64 - low) / (high - low)).clamp(0.0, 1.0)
        };
        // ramp=0 conserva la frecuencia original; ramp=1 interpola 1/factor.
        let extrapolation = 1.0 - ramp;
        inv.push((pos_freq / factor * (1.0 - extrapolation) + pos_freq * extrapolation) as f32);
    }
    let attn_factor = (0.1 * factor.ln() + 1.0) as f32;
    (inv, attn_factor)
}

#[derive(Debug, Clone)]
pub struct GptOssConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub experts: usize,
    pub top_k: usize,
    pub vocab: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub context: usize,
    pub sliding_window: usize,
    pub rope_scaling_type: String,
    pub rope_scaling_factor: f32,
    pub rope_scaling_original_context: usize,
    pub rope_attn_factor: f32,
    pub inv_freq: Vec<f32>,
}

fn meta_f32_opts(meta: &serde_json::Map<String, Value>, key: &str, default: f32) -> f32 {
    meta.get(key)
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .unwrap_or(default)
}

fn meta_string(meta: &serde_json::Map<String, Value>, key: &str) -> Result<String> {
    meta.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| Error::new(format!("falta el metadato {key} en la cabecera")))
        .map(|s| s.to_string())
}

#[derive(Debug, Clone, Copy)]
pub struct SubRange {
    pub index: u32,
    pub row_start: u64,
    pub row_count: u64,
    pub byte_offset: u64,
    pub nbytes: u64,
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub qt: QuantType,
    pub rows: usize,
    pub cols: usize,
    /// Offset relativo al inicio del payload de la parte que contiene este tensor.
    pub offset: u64,
    pub nbytes: u64,
    pub route: Option<String>,
    pub density: Option<String>,
    pub subs: Vec<SubRange>,
    /// Índice de la parte (0-based) dentro de `OlmoeModel::parts`.
    pub part: usize,
}

impl TensorInfo {
    pub fn row_bytes(&self) -> Result<usize> {
        self.qt.row_bytes(self.cols)
    }

    /// Bytes que ocupan `count` filas a partir de `start`.
    pub fn row_range_bytes(&self, start: usize, count: usize) -> Result<u64> {
        if start + count > self.rows {
            return Err(Error::new(format!(
                "tensor '{}': filas {start}..{} fuera de {}",
                self.name,
                start + count,
                self.rows
            )));
        }
        let rb = self.row_bytes()? as u64;
        Ok(start as u64 * rb + count as u64 * rb)
    }

    /// Offset relativo al payload de una fila.
    pub fn row_offset(&self, start: usize) -> Result<u64> {
        let rb = self.row_bytes()? as u64;
        Ok(self.offset + start as u64 * rb)
    }
}

/// Un segmento mapeado del modelo (un .ukj o una parte de un sharding).
pub struct PartData {
    pub mmap: Mmap,
    pub payload_offset: usize,
    pub payload_len: u64,
    pub path: std::path::PathBuf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelType {
    Olmoe,
    GptOss,
}

/// Presupuesto por defecto del prefetch por slab: 64 MB decimales.
pub const DEFAULT_PREFETCH_MB: u64 = 64;
/// Tope del presupuesto por capa: nunca más de la mitad de los bytes de
/// expertos de esa capa, así que ninguna capa se precarga entera y el total
/// aconsejado no puede llegar nunca al conjunto completo de expertos.
const MAX_PREFETCH_FRACTION_DIV: u64 = 2;

impl PrefetchPlan {
    /// Agrupa por capa los slabs de expertos (entradas `role=expert`) en orden
    /// de carga. El presupuesto se expresa en MB decimales; además de ese
    /// techo, cada capa se recorta a la mitad de sus bytes de expertos.
    fn from_entries(entries: &[crate::reader::SubsEntry], budget_mb: u64) -> Self {
        Self::with_budget(entries, budget_mb.saturating_mul(1_000_000))
    }

    fn with_budget(entries: &[crate::reader::SubsEntry], requested: u64) -> Self {
        let mut grouped: std::collections::BTreeMap<usize, Vec<&crate::reader::SubsEntry>> =
            std::collections::BTreeMap::new();
        for e in entries {
            if e.role != "expert" || e.nbytes == 0 {
                continue;
            }
            if let Some(layer) = tensor_layer(&e.tensor) {
                grouped.entry(layer).or_default().push(e);
            }
        }
        let total_bytes: u64 = grouped
            .values()
            .flat_map(|v| v.iter())
            .map(|e| e.nbytes)
            .sum();
        let budget = if requested == 0 || total_bytes == 0 {
            0
        } else {
            requested.min(total_bytes / MAX_PREFETCH_FRACTION_DIV)
        };
        let layers_len = grouped.keys().next_back().map_or(0, |m| m + 1);
        let mut layers: Vec<Vec<(u64, u64)>> = vec![Vec::new(); layers_len];
        for (layer, mut list) in grouped {
            list.sort_by_key(|e| e.load_order);
            layers[layer] = list.into_iter().map(|e| (e.offset, e.nbytes)).collect();
        }
        Self {
            layers,
            budget,
            total_bytes,
        }
    }

    fn budget_bytes(&self) -> u64 {
        self.budget
    }

    fn total_expert_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Prefijo de slabs de una capa que cabe en `budget` bytes lógicos, en
    /// orden de carga. El presupuesto efectivo de la capa se recorta a la
    /// mitad de sus bytes de expertos. Se detiene en el primer slab que no
    /// cabe.
    fn take_for_layer(&self, layer: usize, budget: u64) -> (&[(u64, u64)], u64) {
        let Some(slabs) = self.layers.get(layer) else {
            return (&[], 0);
        };
        let layer_bytes: u64 = slabs.iter().map(|&(_, len)| len).sum();
        let budget = budget.min(layer_bytes / MAX_PREFETCH_FRACTION_DIV);
        let mut used = 0u64;
        let mut n = 0usize;
        for &(_, len) in slabs {
            if len == 0 || used.saturating_add(len) > budget {
                break;
            }
            used += len;
            n += 1;
        }
        (&slabs[..n], used)
    }
}

#[derive(Debug, Clone, Default)]
struct PrefetchPlan {
    /// Por capa: slabs `(offset relativo al payload, bytes)` en orden de carga.
    layers: Vec<Vec<(u64, u64)>>,
    budget: u64,
    total_bytes: u64,
}

pub struct OlmoeModel {
    pub ukj: UkjFile,
    parts: Vec<PartData>,
    cfg: OlmoeConfig,
    model_type: ModelType,
    /// Parámetros extra cuando la arquitectura es gpt-oss.
    gptoss: Option<GptOssParams>,
    tensors: HashMap<String, TensorInfo>,
    routes: Vec<crate::format::Route>,
    /// Tensores lógicos reensamblados desde cortes de `continue parameter`.
    logical: HashMap<String, TensorInfo>,
    pub tokenizer: Tokenizer,
    /// Máscara opcional de expertos permitidos por capa (bit e = experto e).
    expert_mask: Option<Vec<u64>>,
    /// Con máscara, reparte el peso de los expertos permitidos para conservar
    /// la escala que OLMoE no renormaliza.
    renormalize_moe: bool,
    /// Contadores de uso por capa y experto (diagnóstico del router real).
    usage: RefCell<Option<Vec<[u64; 64]>>>,
    /// Temperatura aplicada al router MoE (solo efecto en selección de expertos).
    /// 1.0 = sin cambio; <1 afila, >1 suaviza.
    expert_temp: f32,
    /// Seguimiento TICS (opcional).
    tics: RefCell<Option<TicsTracker>>,
    operator_log: RefCell<Option<SessionLog>>,
    tics_actions: Cell<u64>,
    /// Backend Vulkan opcional; None usa la ruta CPU.
    vulkan: RefCell<Option<crate::vulkan::VulkanBackend>>,
    /// Estado de ejecución de los controles F5.4 (cap de expertos, subárboles
    /// congelados, grupos de capas apagados). Los pesos no se modifican.
    tic_state: RefCell<TicState>,
    tic_control_actions: Cell<u64>,
    /// Mapa de ejecución `.subs` v2 retenido para validar los tics por
    /// subárbol; vacío si el modelo se abrió desde un `.ukj`.
    execution_map: Vec<ExecutionMapEntry>,
    subs_version: Option<u32>,
    /// Caché LRU acotada de subparámetros (expertos) residentes.
    expert_cache: RefCell<ExpertCache>,
    /// Contadores de perfilado (ns dentro de matvec y número de llamadas).
    profile_ns: Cell<u64>,
    profile_calls: Cell<u64>,
    profile_expert_ns: Cell<u64>,
    profile_attn_ns: Cell<u64>,
    profile_out_ns: Cell<u64>,
    profile_core_ns: Cell<u64>,
    profile_norm_ns: Cell<u64>,
    profile_layer_ns: Cell<u64>,
    profile_moe_ns: Cell<u64>,
    /// Plan de prefetch por capa: slabs de expertos en orden de carga y
    /// presupuesto por capa (`CABRITA_PREFETCH_MB`, 64 MB decimales por defecto).
    prefetch: PrefetchPlan,
    prefetch_advised: RefCell<Vec<bool>>,
    prefetch_bytes_advised: Cell<u64>,
}

impl OlmoeModel {
    /// Apertura rápida sin verificar checksums (bench, route, ejemplos).
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_with_verify(path, false, false)
    }

    /// Apertura verificando payload y trailer; es la ruta que usa `chat`.
    pub fn open_verified(path: &Path) -> Result<Self> {
        Self::open_with_verify(path, true, true)
    }

    pub fn open_with_verify(
        path: &Path,
        verify_payload: bool,
        verify_trailer: bool,
    ) -> Result<Self> {
        crate::loadprof::reset();
        let started = Instant::now();
        let result = Self::open_with_verify_inner(path, verify_payload, verify_trailer);
        if result.is_ok() {
            crate::loadprof::finish(started.elapsed());
        }
        result
    }

    fn open_with_verify_inner(
        path: &Path,
        verify_payload: bool,
        verify_trailer: bool,
    ) -> Result<Self> {
        let (primary, prefetch, execution_map, subs_version) =
            Self::open_primary(path, verify_payload, verify_trailer)?;
        // F5.1: un manifiesto de arquitectura incoherente no debe llegar a
        // ejecutar el modelo. `inspect`/`verify` sí pueden abrirlo y señalar
        // el problema.
        if let Some(manifest) = &primary.header.architecture {
            crate::arch::validate(manifest)?;
        }
        let total_parts = primary.header.partes.unwrap_or(1);

        if total_parts < 1 {
            return Err(Error::new("el campo 'partes' debe ser un entero >= 1"));
        }

        let part_paths = if total_parts > 1 {
            crate::reader::discover_part_paths(path, total_parts)?
        } else {
            vec![path.to_path_buf()]
        };

        let mut part_files: Vec<UkjFile> = Vec::with_capacity(part_paths.len());
        for (pi, pp) in part_paths.iter().enumerate() {
            let mut ukj_part = if part_paths.len() == 1 {
                // Un solo fichero: reutiliza el primario ya abierto (también
                // cubre el caso .subs, que no se puede releer como .ukj).
                primary.clone()
            } else {
                UkjFile::open(pp, verify_payload, verify_trailer)?
            };
            let expected_parte = (pi + 1) as u32;
            if total_parts == 1 {
                // Compatibilidad legacy mono-fichero v1: parte ausente => 1.
                if ukj_part.header.parte.is_none() {
                    ukj_part.header.parte = Some(1);
                } else if ukj_part.header.parte != Some(1) {
                    return Err(Error::new(format!(
                        "parte {} declara parte={:?}; se esperaba 1",
                        pp.display(),
                        ukj_part.header.parte
                    )));
                }
            } else {
                match ukj_part.header.parte {
                    Some(p) if p == expected_parte => {}
                    Some(p) => {
                        return Err(Error::new(format!(
                            "parte {} declara parte={}; se esperaba {expected_parte}",
                            pp.display(),
                            p
                        )));
                    }
                    None => {
                        return Err(Error::new(format!(
                            "parte {} no declara 'parte'; en multi-parte se exige secuencia 1..={total_parts}",
                            pp.display()
                        )));
                    }
                }
                if ukj_part.header.partes != Some(total_parts) {
                    return Err(Error::new(format!(
                        "parte {} declara partes={:?}; se esperaba {total_parts}",
                        pp.display(),
                        ukj_part.header.partes
                    )));
                }
            }

            if ukj_part.header.format != primary.header.format
                || ukj_part.header.version != primary.header.version
            {
                return Err(Error::new(format!(
                    "parte {} tiene formato/versión distinto al primario",
                    pp.display()
                )));
            }
            if ukj_part.header.model.id != primary.header.model.id {
                return Err(Error::new(format!(
                    "parte {} pertenece al modelo '{}' y no a '{}'",
                    pp.display(),
                    ukj_part.header.model.id,
                    primary.header.model.id
                )));
            }
            part_files.push(ukj_part);
        }

        let mut tensors: HashMap<String, TensorInfo> = HashMap::new();
        // Cortes de `continue parameter`: base lógica -> fragmentos
        // (parte, offset, nbytes, nombre del fragmento).
        let mut continued: HashMap<String, Vec<(usize, u64, u64, String)>> = HashMap::new();
        for (pi, ukj_part) in part_files.iter().enumerate() {
            for t in &ukj_part.header.tensors {
                let cols = t.dims.first().copied().unwrap_or(0) as usize;
                let rows = if t.dims.len() <= 1 {
                    1
                } else {
                    t.dims[1..].iter().product::<u64>() as usize
                };
                let qt = QuantType::from_ggml(t.ggml_type)?;
                if t.continued_from.is_none() {
                    let expect = qt.row_bytes(cols)?.checked_mul(rows).ok_or_else(|| {
                        Error::new(format!("tensor '{}': tamaño desbordado", t.name))
                    })?;
                    if expect != t.nbytes as usize {
                        return Err(Error::new(format!(
                            "tensor '{}': {} bytes no coinciden con {rows}x{cols} ({expect})",
                            t.name, t.nbytes
                        )));
                    }
                    if let Some(declared) = t.rows {
                        if declared as usize != rows && t.dims.len() > 1 {
                            return Err(Error::new(format!(
                                "tensor '{}': rows={declared} no coincide con las dimensiones ({rows})",
                                t.name
                            )));
                        }
                    }
                } else if let Some(declared) = t.rows {
                    // Un fragmento declara sus propias filas; no se puede inferir
                    // el tamaño del tensor original desde `dims`.
                    let expect = qt
                        .row_bytes(cols)?
                        .checked_mul(declared as usize)
                        .ok_or_else(|| {
                            Error::new(format!("tensor '{}': tamaño desbordado", t.name))
                        })?;
                    if expect != t.nbytes as usize {
                        return Err(Error::new(format!(
                            "corte '{}': {} bytes no coinciden con {declared}x{cols} ({expect})",
                            t.name, t.nbytes
                        )));
                    }
                }
                let subs: Vec<SubRange> = t
                    .subs
                    .iter()
                    .map(|s| SubRange {
                        index: s.index,
                        row_start: s.row_start,
                        row_count: s.row_count,
                        byte_offset: s.byte_offset,
                        nbytes: s.nbytes,
                    })
                    .collect();

                if let Some(base) = &t.continued_from {
                    continued.entry(base.clone()).or_default().push((
                        pi,
                        t.offset,
                        t.nbytes,
                        t.name.clone(),
                    ));
                }
                if tensors.contains_key(&t.name) {
                    return Err(Error::new(format!(
                        "tensor '{}' duplicado entre partes",
                        t.name
                    )));
                }
                tensors.insert(
                    t.name.clone(),
                    TensorInfo {
                        name: t.name.clone(),
                        qt,
                        rows,
                        cols,
                        offset: t.offset,
                        nbytes: t.nbytes,
                        route: t.route.clone(),
                        density: t.density.clone(),
                        subs,
                        part: pi,
                    },
                );
            }
        }

        // Reensambla el tensor lógico para que el motor siga llamándolo por su
        // nombre original aunque el contenedor lo haya partido (definición 46).
        // Los fragmentos deben ser contiguos y vivir en la misma parte.
        let mut logical = HashMap::new();
        for (base, mut frags) in continued {
            if tensors.contains_key(&base) || frags.is_empty() {
                continue;
            }
            frags.sort_by_key(|f| (f.0, f.1));
            let part_idx = frags[0].0;
            if frags.iter().any(|f| f.0 != part_idx) {
                return Err(Error::new(format!(
                    "grupo continued '{}' repartido entre partes: los fragmentos deben vivir en la misma parte",
                    base
                )));
            }
            // Validar coherencia de qt entre fragmentos del mismo grupo continued
            let first_qt = &tensors[&frags[0].3].qt;
            for (i, (_, _offset, _nbytes, name)) in frags.iter().enumerate() {
                let t = &tensors[name];
                if t.qt != *first_qt {
                    return Err(Error::new(format!(
                        "grupo continued '{}': fragment {} tiene qt inconsistente ({:?} vs {:?})",
                        base, i, t.qt, first_qt
                    )));
                }
            }
            let first = &tensors[&frags[0].3];
            let mut expected = first.offset;
            let mut total = 0u64;
            let mut contiguo = true;
            for (_, offset, nbytes, _) in &frags {
                if *offset != expected {
                    contiguo = false;
                    break;
                }
                expected += *nbytes;
                total += *nbytes;
            }
            if !contiguo {
                return Err(Error::new(format!(
                    "grupo continued '{}' no contiguo: los fragmentos deben ser contiguos en offset y nbytes",
                    base
                )));
            }
            if total != expected - first.offset {
                continue;
            }
            let Ok(rb) = first.row_bytes() else {
                continue;
            };
            if rb == 0 || total as usize % rb != 0 {
                continue;
            }
            let rows = total as usize / rb;
            logical.insert(
                base.clone(),
                TensorInfo {
                    name: base,
                    qt: first.qt,
                    rows,
                    cols: first.cols,
                    offset: first.offset,
                    nbytes: total,
                    route: None,
                    density: None,
                    subs: Vec::new(),
                    part: part_idx,
                },
            );
        }

        // Agrega rutas de todas las partes: fuente de verdad global.
        let mut routes: Vec<crate::format::Route> = Vec::new();
        let mut route_index: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();
        for pf in &part_files {
            for r in &pf.header.routes {
                if let Some(&idx) = route_index.get(&r.id) {
                    let existing = &mut routes[idx];
                    for t in &r.tensors {
                        if !existing.tensors.iter().any(|x| x == t) {
                            existing.tensors.push(t.clone());
                        }
                    }
                } else {
                    route_index.insert(r.id.clone(), routes.len());
                    routes.push(r.clone());
                }
            }
        }

        let arch = primary
            .header
            .model
            .metadata
            .as_object()
            .map(|m| {
                m.get("general.architecture")
                    .and_then(Value::as_str)
                    .unwrap_or("")
            })
            .unwrap_or("");

        let (cfg, model_type, gptoss) = if arch == "olmoe" || arch == "OLMoE" {
            (
                OlmoeConfig::from_header(&primary.header)?,
                ModelType::Olmoe,
                None,
            )
        } else if arch == "gpt-oss" || arch == "gpt_oss" {
            let (cfg, params) = GptOssConfig::from_header(&primary.header)?.into_parts();
            (cfg, ModelType::GptOss, Some(params))
        } else {
            return Err(Error::new(format!(
                "arquitectura '{arch}' no soportada. Use olmoe o gpt-oss"
            )));
        };

        let tokenizer = Tokenizer::from_header(&primary.header)?;

        let mut parts = Vec::with_capacity(part_paths.len());
        for (i, pp) in part_paths.iter().enumerate() {
            let file = File::open(pp)
                .map_err(|e| Error::new(format!("no se puede abrir {}: {e}", pp.display())))?;
            let mmap = unsafe { MmapOptions::new().map(&file)? };
            parts.push(PartData {
                mmap,
                payload_offset: part_files[i].container.payload_offset as usize,
                payload_len: part_files[i].container.payload_len,
                path: pp.clone(),
            });
        }

        Ok(Self {
            ukj: primary,
            parts,
            cfg,
            model_type,
            gptoss,
            tensors,
            routes,
            logical,
            tokenizer,
            expert_mask: None,
            renormalize_moe: false,
            usage: RefCell::new(None),
            expert_temp: 1.0,
            tics: RefCell::new(None),
            operator_log: RefCell::new(None),
            tics_actions: Cell::new(0),
            tic_state: RefCell::new(TicState::default()),
            tic_control_actions: Cell::new(0),
            execution_map,
            subs_version,
            vulkan: RefCell::new(None),
            expert_cache: RefCell::new(ExpertCache::new(expert_cache_bytes())),
            profile_ns: Cell::new(0),
            profile_calls: Cell::new(0),
            profile_expert_ns: Cell::new(0),
            profile_attn_ns: Cell::new(0),
            profile_out_ns: Cell::new(0),
            profile_core_ns: Cell::new(0),
            profile_norm_ns: Cell::new(0),
            profile_layer_ns: Cell::new(0),
            profile_moe_ns: Cell::new(0),
            prefetch_advised: RefCell::new(vec![false; prefetch.layers.len()]),
            prefetch_bytes_advised: Cell::new(0),
            prefetch,
        })
    }

    /// Abre el contenedor primario: `.ukj` normal o `.subs` v2 (que embebe la
    /// cabecera UKJ y retargetea los offsets al payload denso).
    fn open_primary(
        path: &Path,
        verify_payload: bool,
        verify_trailer: bool,
    ) -> Result<(UkjFile, PrefetchPlan, Vec<ExecutionMapEntry>, Option<u32>)> {
        let mut f = File::open(path)
            .map_err(|e| Error::new(format!("no se puede abrir {}: {e}", path.display())))?;
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic)
            .map_err(|_| Error::new(format!("{}: archivo truncado", path.display())))?;
        drop(f);
        if &magic == SUBS_MAGIC {
            let subs = SubsFile::open(path, verify_payload, verify_trailer)?;
            let (mut header, subs_header, container) = subs.into_standalone_header()?;
            // El .subs siempre es un único fichero, aunque el .ukj de origen
            // estuviera partido: todos los fragmentos ya están fusionados.
            header.partes = None;
            header.parte = None;
            {
                let _validate_timer = crate::loadprof::PhaseTimer::validate();
                validate_header(&header, container.payload_len)?;
                if let Some(manifest) = &header.architecture {
                    crate::arch::validate(manifest)?;
                }
            }
            let execution_map: Vec<ExecutionMapEntry> = if subs_header.version >= 2 {
                subs_header
                    .entries
                    .iter()
                    .map(|e| ExecutionMapEntry {
                        tensor: e.tensor.clone(),
                        index: e.index,
                        role: e.role.clone(),
                        affinity: e.affinity.clone(),
                        density: e.density.clone(),
                        load_order: e.load_order,
                        nbytes: e.nbytes,
                    })
                    .collect()
            } else {
                Vec::new()
            };
            // El mapa de ejecución ordena el prefetch por capa: solo expertos,
            // agrupados por capa, en orden de carga y con presupuesto por capa
            // (`CABRITA_PREFETCH_MB`, 64 MB decimal por defecto).
            let prefetch = if subs_header.version >= 2 && prefetch_enabled() {
                PrefetchPlan::from_entries(&subs_header.entries, prefetch_budget_mb())
            } else {
                PrefetchPlan::default()
            };
            return Ok((
                UkjFile { container, header },
                prefetch,
                execution_map,
                Some(subs_header.version),
            ));
        }
        Ok((
            UkjFile::open(path, verify_payload, verify_trailer)?,
            PrefetchPlan::default(),
            Vec::new(),
            None,
        ))
    }

    /// Advierte `MADV_WILLNEED` para los slabs de expertos de la siguiente
    /// capa habilitada, en orden de carga y sin pasar del presupuesto
    /// (`CABRITA_PREFETCH_MB`, 64 MB decimales por capa por defecto).
    ///
    /// Se llama al entrar en cada capa y pide la siguiente: los slabs de
    /// `L+1` se solapan con el cálculo de `L`. Cada capa se precarga como
    /// mucho una vez, nunca se pide entera (el presupuesto se recorta a la
    /// mitad de sus expertos) y la capa 0 no se precarga porque se necesita
    /// de inmediato. Devuelve los bytes aconsejados en esta llamada.
    pub fn prefetch_next_layer(&self, current_layer: usize) -> u64 {
        let budget = self.prefetch.budget_bytes();
        if budget == 0 || self.experts_frozen() {
            return 0;
        }
        let layers_len = self.prefetch.layers.len();
        let mut next = None;
        for l in (current_layer + 1)..layers_len {
            if self.layer_enabled(l) && !self.prefetch.layers[l].is_empty() {
                next = Some(l);
                break;
            }
        }
        let Some(next) = next else {
            return 0;
        };
        let Some(part) = self.parts.first() else {
            return 0;
        };
        {
            let mut advised = self.prefetch_advised.borrow_mut();
            if next >= advised.len() || advised[next] {
                return 0;
            }
            advised[next] = true;
        }
        let page = PAGE_SIZE as usize;
        let (slabs, _) = self.prefetch.take_for_layer(next, budget);
        let mut remaining = budget;
        let mut touched = 0u64;
        for &(offset, len) in slabs {
            let Some(start) = part.payload_offset.checked_add(offset as usize) else {
                break;
            };
            let Some(raw_end) = start.checked_add(len as usize) else {
                break;
            };
            let Some(end) = raw_end.checked_add(page - 1).map(|v| v & !(page - 1)) else {
                break;
            };
            let aligned = start & !(page - 1);
            let span = end.saturating_sub(aligned) as u64;
            if span == 0 || span > remaining {
                break;
            }
            let ptr = unsafe { part.mmap.as_ptr().add(aligned) as *mut std::ffi::c_void };
            if unsafe { madvise_range(ptr, span as usize, MADV_WILLNEED) } != 0 {
                break;
            }
            remaining -= span;
            touched += span;
        }
        self.prefetch_bytes_advised
            .set(self.prefetch_bytes_advised.get() + touched);
        touched
    }

    /// Bytes aconsejados con `MADV_WILLNEED` desde la apertura.
    pub fn prefetch_advised_bytes(&self) -> u64 {
        self.prefetch_bytes_advised.get()
    }

    /// (presupuesto por capa, bytes totales de expertos del plan) en bytes.
    pub fn prefetch_plan_bytes(&self) -> (u64, u64) {
        (
            self.prefetch.budget_bytes(),
            self.prefetch.total_expert_bytes(),
        )
    }

    pub fn config(&self) -> &OlmoeConfig {
        &self.cfg
    }

    /// Manifiesto de arquitectura embebido (F5.1), si el contenedor lo trae.
    pub fn manifest(&self) -> Option<&crate::format::Architecture> {
        self.ukj.header.architecture.as_ref()
    }

    pub fn model_type(&self) -> ModelType {
        self.model_type
    }

    /// Nombre de arquitectura usado para elegir taxonomía y ficheros por
    /// modelo (`worlds/olmoe.json`, `worlds/gpt-oss.json`).
    pub fn architecture(&self) -> &'static str {
        match self.model_type {
            ModelType::Olmoe => "olmoe",
            ModelType::GptOss => "gpt-oss",
        }
    }

    pub fn parts(&self) -> &[PartData] {
        &self.parts
    }

    pub fn tensor_infos(&self) -> &HashMap<String, TensorInfo> {
        &self.tensors
    }

    pub fn routes(&self) -> &[crate::format::Route] {
        &self.routes
    }

    pub fn tensor_info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors
            .get(name)
            .or_else(|| self.logical.get(name))
            .ok_or_else(|| Error::new(format!("tensor '{name}' no encontrado")))
    }

    pub fn payload_offset(&self) -> usize {
        self.parts.first().map(|p| p.payload_offset).unwrap_or(0)
    }

    /// Vista del archivo mapeado completo (cabecera incluida) de la parte 0.
    pub fn mmap(&self) -> &Mmap {
        &self.parts[0].mmap
    }

    pub fn payload_len(&self) -> u64 {
        self.parts.iter().map(|p| p.payload_len).sum()
    }

    pub fn part_paths(&self) -> Vec<&std::path::Path> {
        self.parts.iter().map(|p| p.path.as_path()).collect()
    }

    pub fn model_id(&self) -> &str {
        &self.ukj.header.model.id
    }

    /// Expulsa de la page cache las páginas de todas las partes del modelo.
    ///
    /// No necesita privilegios: usa `MADV_DONTNEED` sobre los mapeos y
    /// `POSIX_FADV_DONTNEED` sobre los descriptores. Sirve para medir el techo
    /// real en frío (F4.1) y para que un `--ram-budget` estricto empiece desde
    /// un estado conocido.
    pub fn drop_page_cache(&self) -> Result<()> {
        for part in &self.parts {
            #[cfg(unix)]
            unsafe {
                madvise_range(
                    part.mmap.as_ptr() as *mut std::ffi::c_void,
                    part.mmap.len(),
                    MADV_DONTNEED,
                );
                use std::os::unix::io::AsRawFd;
                if let Ok(file) = std::fs::File::open(&part.path) {
                    libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
                }
            }
        }
        Ok(())
    }

    pub fn density(&self) -> &str {
        self.ukj
            .header
            .densities
            .declarations
            .as_array()
            .and_then(|a| a.first())
            .and_then(|d| d.get("code"))
            .and_then(Value::as_str)
            .unwrap_or(&self.ukj.header.densities.default)
    }

    /// Activa el backend Vulkan y devuelve la información del adaptador.
    pub fn enable_vulkan(&self, cache_mb: u64) -> Result<crate::vulkan::GpuInfo> {
        let backend = crate::vulkan::VulkanBackend::with_cache_mb(cache_mb)?;
        let info = backend.info().clone();
        *self.vulkan.borrow_mut() = Some(backend);
        Ok(info)
    }

    pub fn disable_vulkan(&self) {
        *self.vulkan.borrow_mut() = None;
    }

    pub fn vulkan_enabled(&self) -> bool {
        self.vulkan.borrow().is_some()
    }

    pub fn vulkan_cached_bytes(&self) -> u64 {
        self.vulkan
            .borrow()
            .as_ref()
            .map(|v| v.cached_bytes())
            .unwrap_or(0)
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let t = self.tensor_info(name)?;
        let part = &self.parts[t.part];
        let start = part.payload_offset + t.offset as usize;
        let end = start + t.nbytes as usize;
        if end > part.mmap.len() {
            return Err(Error::new(format!(
                "tensor '{}' excede el archivo mapeado",
                name
            )));
        }
        Ok(&part.mmap[start..end])
    }

    pub fn tensor_row_bytes(&self, name: &str, start: usize, count: usize) -> Result<&[u8]> {
        let t = self.tensor_info(name)?;
        let part = &self.parts[t.part];
        let rb = t.row_bytes()?;
        if start + count > t.rows {
            return Err(Error::new(format!(
                "tensor '{}': filas {start}..{} fuera de {}",
                name,
                start + count,
                t.rows
            )));
        }
        let off = part.payload_offset + t.offset as usize + start * rb;
        let len = count * rb;
        Ok(&part.mmap[off..off + len])
    }

    /// Restringe el MoE a un subconjunto de expertos (uno por bit). `None`
    /// vuelve a usar los 64 expertos.
    pub fn set_expert_mask(&mut self, mask: Option<Vec<u64>>) -> Result<()> {
        if let Some(m) = &mask {
            if m.len() != self.cfg.layers {
                return Err(Error::new(format!(
                    "máscara de expertos con {} capas; se esperaban {}",
                    m.len(),
                    self.cfg.layers
                )));
            }
        }
        // OLMoE no renormaliza el top-k; hacerlo altera la escala del residual.
        self.renormalize_moe = false;
        self.expert_mask = mask;
        Ok(())
    }

    /// Activa o desactiva la renormalización de pesos MoE.
    pub fn set_renormalize_moe(&mut self, on: bool) {
        self.renormalize_moe = on;
    }

    /// Empieza a contar qué expertos elige el router en cada capa.
    pub fn start_usage(&self) {
        *self.usage.borrow_mut() = Some(vec![[0u64; 64]; self.cfg.layers]);
    }

    /// Devuelve y limpia los contadores de uso.
    pub fn take_usage(&self) -> Option<Vec<[u64; 64]>> {
        self.usage.borrow_mut().take()
    }

    /// Activa los tics y el operador `stop-subparameter`.
    pub fn start_tics(&self, cfg: OperatorConfig, log_path: Option<PathBuf>) -> Result<()> {
        let tracker = TicsTracker::new(cfg, self.cfg.layers)?;
        let log = match log_path {
            Some(path) => Some(SessionLog::create(path)?),
            None => None,
        };
        *self.tics.borrow_mut() = Some(tracker);
        *self.operator_log.borrow_mut() = log;
        self.tics_actions.set(0);
        Ok(())
    }

    /// Devuelve el tracker de tics con sus transiciones.
    pub fn take_tics(&self) -> Option<TicsTracker> {
        self.tics.borrow_mut().take()
    }

    pub fn tics_actions(&self) -> u64 {
        self.tics_actions.get()
    }

    /// Estado vigente de los controles de arquitectura F5.4.
    pub fn tic_state(&self) -> TicState {
        self.tic_state.borrow().clone()
    }

    /// Número de acciones de controles F5.4 ejecutadas (aplicar/revertir).
    pub fn tic_control_actions(&self) -> u64 {
        self.tic_control_actions.get()
    }

    /// Mapa de ejecución `.subs` v2 retenido (vacío si se abrió un `.ukj`).
    pub fn execution_map(&self) -> &[ExecutionMapEntry] {
        &self.execution_map
    }

    pub fn subs_version(&self) -> Option<u32> {
        self.subs_version
    }

    fn reset_expert_cache(&self) {
        let budget = self.expert_cache.borrow().budget;
        *self.expert_cache.borrow_mut() = ExpertCache::new(budget);
    }

    fn forget_experts_layer(&self, layer: usize) {
        self.expert_cache.borrow_mut().drop_layer(layer);
    }

    fn is_role_frozen(&self, role: &str) -> bool {
        self.tic_state
            .borrow()
            .frozen
            .iter()
            .any(|f| f.roles.iter().any(|r| r == role))
    }

    fn experts_frozen(&self) -> bool {
        self.is_role_frozen("expert")
    }

    fn layer_enabled(&self, layer: usize) -> bool {
        state_layer_enabled(self.cfg.layers, &self.tic_state.borrow(), layer)
    }

    fn effective_moe_k(&self, available: usize) -> usize {
        let k = self.cfg.top_k.min(available);
        match self.tic_state.borrow().cap_experts {
            Some(cap) => k.min(cap),
            None => k,
        }
    }

    fn working_bytes(&self, state: &TicState) -> u64 {
        self.tensors
            .values()
            .filter(|t| match tensor_layer(&t.name) {
                Some(l) => state_layer_enabled(self.cfg.layers, state, l),
                None => true,
            })
            .map(|t| t.nbytes)
            .sum()
    }

    fn plan_for_state(
        &self,
        state: &TicState,
        ctx: usize,
        expert_cache_mb: usize,
        ram_budget_mb: usize,
    ) -> Result<(crate::budget::TicBudget, Option<crate::arch::Breakdown>)> {
        let working = self.working_bytes(state);
        let plan = crate::budget::tic_plan(
            &self.cfg,
            ctx,
            expert_cache_mb,
            ram_budget_mb,
            state.frozen_expert_bytes(),
            state.frozen_other_bytes(),
            working,
        );
        let breakdown = match self.manifest() {
            Some(m) => {
                let off = state
                    .layer_groups
                    .as_ref()
                    .map(|lg| (lg.groups, lg.off.as_slice()));
                Some(crate::arch::breakdown_controlled(
                    m,
                    state.cap_experts,
                    off,
                )?)
            }
            None => None,
        };
        Ok((plan, breakdown))
    }

    /// Resuelve un nombre de subárbol a los tensores/subparámetros reales del
    /// modelo. Acepta ids de `densities.subtrees` (F5.2) o selectores de rol
    /// (`experts`, `dense`, `attention`, …). Con `.subs` v2 exige coherencia
    /// con el mapa de ejecución (rol, afinidad, densidad, load_order).
    fn resolve_freeze(&self, raw: &str) -> Result<FrozenSubtree> {
        let name = raw.trim();
        if name.is_empty() {
            return Err(Error::new(
                "subárbol vacío: usa un id de densities.subtrees o un rol/afinidad (experts, dense, attention, router, shared, embedding, output, norm, other)",
            ));
        }
        let density_subtree = self
            .ukj
            .header
            .densities
            .subtrees
            .iter()
            .find(|st| st.id == name);
        let (selectors, density_code): (Vec<String>, Option<String>) =
            if let Some(st) = density_subtree {
                (st.roles.clone(), Some(st.code.clone()))
            } else if crate::format::density_selector_roles(name).is_some() {
                (vec![name.to_string()], None)
            } else {
                let mut ok = String::from(
                "expert/experts, attention, router, shared, embedding, output, norm, other, dense",
            );
                if !self.ukj.header.densities.subtrees.is_empty() {
                    let mut ids: Vec<&str> = self
                        .ukj
                        .header
                        .densities
                        .subtrees
                        .iter()
                        .map(|s| s.id.as_str())
                        .collect();
                    ids.sort_unstable();
                    ok = format!("{} o subárboles declarados: {}", ok, ids.join(", "));
                }
                return Err(Error::new(format!(
                    "subárbol desconocido '{name}' para congelar; usa {ok}"
                )));
            };
        let mut roles: Vec<String> = Vec::new();
        for sel in &selectors {
            let rs = crate::format::density_selector_roles(sel).ok_or_else(|| {
                Error::new(format!("subárbol '{name}': selector desconocido '{sel}'"))
            })?;
            for r in rs {
                if !roles.iter().any(|x| x == r) {
                    roles.push((*r).to_string());
                }
            }
        }

        let mut tensors = 0usize;
        let mut subs = 0usize;
        let mut bytes = 0u64;
        let mut expert_bytes = 0u64;
        let mut layers: Vec<usize> = Vec::new();
        let mut densities: Vec<String> = Vec::new();
        for t in self.tensors.values() {
            let role = crate::format::density_role(&t.name);
            if !roles.iter().any(|r| r == role) {
                continue;
            }
            tensors += 1;
            subs += t.subs.len();
            bytes += t.nbytes;
            if role == "expert" {
                expert_bytes += t.nbytes;
            }
            if let Some(l) = tensor_layer(&t.name) {
                if !layers.contains(&l) {
                    layers.push(l);
                }
            }
            if let Some(d) = &t.density {
                if let Some(code) = &density_code {
                    if d != code {
                        return Err(Error::new(format!(
                            "subárbol '{name}': densidad {d} incoherente en '{}' (el subárbol declara {code})",
                            t.name
                        )));
                    }
                }
                if !densities.contains(d) {
                    densities.push(d.clone());
                }
            }
        }
        if tensors == 0 {
            return Err(Error::new(format!(
                "subárbol '{name}' (roles: {}): no cubre ningún tensor/subparámetro del modelo",
                roles.join(", ")
            )));
        }
        layers.sort_unstable();
        densities.sort();

        let mut map_entries = 0usize;
        let mut load_order_min: Option<u32> = None;
        let mut load_order_max: Option<u32> = None;
        let mut affinities: Vec<String> = Vec::new();
        if !self.execution_map.is_empty() {
            let mut map_bytes = 0u64;
            for e in &self.execution_map {
                if !roles.iter().any(|r| r == &e.role) {
                    continue;
                }
                if e.affinity != crate::format::subs_affinity(&e.role) {
                    return Err(Error::new(format!(
                        "mapa .subs v2 incoherente para el subárbol '{name}': {} usa afinidad '{}' y el rol '{}' exige '{}'",
                        e.tensor,
                        e.affinity,
                        e.role,
                        crate::format::subs_affinity(&e.role)
                    )));
                }
                if let Some(code) = &density_code {
                    if let Some(d) = &e.density {
                        if d != code {
                            return Err(Error::new(format!(
                                "mapa .subs v2 incoherente para el subárbol '{name}': {} sub {} tiene densidad {d} y el subárbol declara {code}",
                                e.tensor, e.index
                            )));
                        }
                    }
                }
                map_entries += 1;
                map_bytes += e.nbytes;
                load_order_min =
                    Some(load_order_min.map_or(e.load_order, |m: u32| m.min(e.load_order)));
                load_order_max =
                    Some(load_order_max.map_or(e.load_order, |m: u32| m.max(e.load_order)));
                if !affinities.contains(&e.affinity) {
                    affinities.push(e.affinity.clone());
                }
            }
            if map_entries == 0 {
                return Err(Error::new(format!(
                    "el mapa .subs v2 no tiene entradas para el subárbol '{name}' (roles: {})",
                    roles.join(", ")
                )));
            }
            if map_bytes != bytes {
                return Err(Error::new(format!(
                    "el mapa .subs v2 no coincide con la cabecera para el subárbol '{name}': {map_bytes} B en el mapa y {bytes} B en los tensores"
                )));
            }
            affinities.sort();
        }

        Ok(FrozenSubtree {
            name: name.to_string(),
            roles,
            density: density_code,
            densities,
            tensors,
            subs,
            bytes,
            expert_bytes,
            other_bytes: bytes - expert_bytes,
            layers,
            map_entries,
            load_order_min,
            load_order_max,
            affinities,
        })
    }

    /// Aplica un control de arquitectura F5.4. Valida el estado resultante
    /// contra `--ram-budget` (estilo F4.1, MB decimales) y los subárboles
    /// F5.2/F5.3 antes de tocar el estado de ejecución. Nunca escribe pesos.
    pub fn apply_tic(
        &self,
        control: TicControl,
        ctx: usize,
        expert_cache_mb: usize,
        ram_budget_mb: usize,
    ) -> Result<TicReport> {
        let current = self.tic_state();
        let label = control.label();
        let mut proposed = current.clone();
        let mut bytes_advised = 0u64;
        let mut advice_tensors: Vec<String> = Vec::new();
        let mut layers_off: Vec<usize> = Vec::new();
        let mut clear_cache = false;
        let mut changed = true;

        match &control {
            TicControl::CapExperts { per_layer } => {
                if *per_layer == 0 {
                    return Err(Error::new(
                        "tic limitar expertos: se necesita al menos 1 experto activo por capa",
                    ));
                }
                if self.cfg.experts == 0 {
                    return Err(Error::new(
                        "tic limitar expertos: el modelo no tiene expertos enrutados",
                    ));
                }
                if *per_layer > self.cfg.experts {
                    return Err(Error::new(format!(
                        "tic limitar expertos a {per_layer}: el modelo tiene {} expertos por capa",
                        self.cfg.experts
                    )));
                }
                changed = proposed.cap_experts != Some(*per_layer);
                proposed.cap_experts = Some(*per_layer);
            }
            TicControl::FreezeSubtree { subtree } => {
                let frozen = self.resolve_freeze(subtree)?;
                if let Some(existing) = proposed.frozen.iter().find(|f| {
                    f.name == frozen.name || f.roles.iter().any(|r| frozen.roles.contains(r))
                }) {
                    if existing.name == frozen.name && existing.roles == frozen.roles {
                        changed = false;
                    } else {
                        return Err(Error::new(format!(
                            "el subárbol '{}' se solapa con el subárbol congelado '{}' (roles: {})",
                            frozen.name,
                            existing.name,
                            existing.roles.join(", ")
                        )));
                    }
                } else {
                    if let Some(lg) = &proposed.layer_groups {
                        for &l in &frozen.layers {
                            let g = crate::operators::layer_group_of(l, self.cfg.layers, lg.groups);
                            if lg.off.contains(&g) {
                                return Err(Error::new(format!(
                                    "no se puede congelar el subárbol '{}': la capa {l} pertenece al grupo apagado {g}/{}",
                                    frozen.name, lg.groups
                                )));
                            }
                        }
                    }
                    if frozen.roles.iter().any(|r| r == "expert") {
                        clear_cache = true;
                    }
                    advice_tensors = self
                        .tensors
                        .values()
                        .filter(|t| {
                            let role = crate::format::density_role(&t.name);
                            frozen.roles.iter().any(|r| r == role)
                        })
                        .map(|t| t.name.clone())
                        .collect();
                    proposed.frozen.push(frozen);
                    proposed.frozen.sort_by(|a, b| a.name.cmp(&b.name));
                }
            }
            TicControl::LayerGroup { groups, group, on } => {
                if *groups == 0 || *groups > self.cfg.layers {
                    return Err(Error::new(format!(
                        "tic grupos de capas: {groups} grupos inválidos para {} capas (usa 1..={})",
                        self.cfg.layers, self.cfg.layers
                    )));
                }
                if *group >= *groups {
                    return Err(Error::new(format!(
                        "tic grupo de capas: grupo {group} fuera de 0..{}",
                        groups - 1
                    )));
                }
                if !*on {
                    for f in &proposed.frozen {
                        for &l in &f.layers {
                            if crate::operators::layer_group_of(l, self.cfg.layers, *groups)
                                == *group
                                && state_layer_enabled(self.cfg.layers, &current, l)
                            {
                                return Err(Error::new(format!(
                                    "no se puede apagar el grupo de capas {group}/{groups}: contiene el subárbol congelado '{}' (capa {l})",
                                    f.name
                                )));
                            }
                        }
                    }
                }
                {
                    let lg = proposed
                        .layer_groups
                        .get_or_insert_with(|| LayerGroupsState {
                            groups: *groups,
                            off: Vec::new(),
                        });
                    if lg.groups != *groups {
                        lg.groups = *groups;
                        lg.off.clear();
                    }
                    if *on {
                        changed = lg.off.contains(group);
                        lg.off.retain(|g| g != group);
                    } else {
                        changed = !lg.off.contains(group);
                        if changed {
                            lg.off.push(*group);
                            lg.off.sort_unstable();
                        }
                    }
                    if lg.off.is_empty() {
                        proposed.layer_groups = None;
                    }
                }
                for l in 0..self.cfg.layers {
                    let was = state_layer_enabled(self.cfg.layers, &current, l);
                    let now = state_layer_enabled(self.cfg.layers, &proposed, l);
                    if was && !now {
                        layers_off.push(l);
                    }
                }
            }
        }

        let (plan, breakdown) =
            self.plan_for_state(&proposed, ctx, expert_cache_mb, ram_budget_mb)?;
        if changed && ram_budget_mb > 0 {
            if !plan.fits {
                return Err(crate::budget::tic_budget_error(
                    &label,
                    ram_budget_mb,
                    &plan,
                ));
            }
            if let Some(bd) = &breakdown {
                if bd.total > plan.ram_budget_bytes {
                    crate::arch::budget_error_effective(plan.ram_budget_bytes, bd, &label)?;
                }
            }
            let prev_working = self.working_bytes(&current);
            if plan.working_bytes > prev_working && plan.working_bytes > plan.page_cache_allowance {
                return Err(crate::budget::tic_working_error(
                    &label,
                    ram_budget_mb,
                    &plan,
                ));
            }
        }

        if changed {
            match &control {
                TicControl::CapExperts { .. } => {}
                TicControl::FreezeSubtree { .. } => {
                    for name in &advice_tensors {
                        bytes_advised += self.madvise_tensor(name, MADV_WILLNEED);
                    }
                    if clear_cache {
                        self.reset_expert_cache();
                    }
                }
                TicControl::LayerGroup { .. } => {
                    for &l in &layers_off {
                        bytes_advised += self.madvise_layer_all(l, MADV_DONTNEED);
                        self.forget_experts_layer(l);
                    }
                }
            }
            *self.tic_state.borrow_mut() = proposed.clone();
            let (target, state_str, action) = match &control {
                TicControl::CapExperts { per_layer } => (
                    "expert".to_string(),
                    "capped".to_string(),
                    format!("cap-experts · {per_layer} por capa"),
                ),
                TicControl::FreezeSubtree { subtree } => (
                    format!("subtree:{}", subtree.trim()),
                    "frozen".to_string(),
                    format!(
                        "freeze · {} bytes",
                        proposed
                            .frozen
                            .iter()
                            .find(|f| f.name == subtree.trim())
                            .map(|f| f.bytes)
                            .unwrap_or(0)
                    ),
                ),
                TicControl::LayerGroup { groups, group, on } => (
                    format!("layers:{group}/{groups}"),
                    if *on { "on" } else { "off" }.to_string(),
                    format!("layer-group · {groups} grupos"),
                ),
            };
            self.log_control_event(
                &target,
                &state_str,
                format!("{action} · {bytes_advised} bytes"),
            );
        }
        let message = if changed {
            format!(
                "tic aplicado: {} · {} bytes aconsejados",
                control.label(),
                bytes_advised
            )
        } else {
            format!("tic sin cambios: {}", control.label())
        };
        Ok(TicReport {
            control,
            action: "apply",
            changed,
            bytes_advised,
            state: proposed,
            budget: Some(plan),
            message,
        })
    }

    /// Revierte un control concreto sin aplicar comprobaciones de presupuesto:
    /// la vuelta al estado base siempre debe poder completarse.
    pub fn revert_tic(&self, control: &TicControl) -> Result<TicReport> {
        let mut proposed = self.tic_state();
        let mut changed = false;
        let mut clear_cache = false;
        match control {
            TicControl::CapExperts { .. } => {
                changed = proposed.cap_experts.take().is_some();
            }
            TicControl::FreezeSubtree { subtree } => {
                let name = subtree.trim();
                let pos = proposed
                    .frozen
                    .iter()
                    .position(|f| f.name == name)
                    .or_else(|| {
                        self.resolve_freeze(name)
                            .ok()
                            .and_then(|f| proposed.frozen.iter().position(|x| x.roles == f.roles))
                    });
                if let Some(pos) = pos {
                    let f = proposed.frozen.remove(pos);
                    clear_cache = f.roles.iter().any(|r| r == "expert");
                    changed = true;
                }
            }
            TicControl::LayerGroup { groups, group, .. } => {
                if let Some(lg) = &mut proposed.layer_groups {
                    if lg.groups == *groups {
                        let before = lg.off.len();
                        lg.off.retain(|g| g != group);
                        changed = lg.off.len() != before;
                        if lg.off.is_empty() {
                            proposed.layer_groups = None;
                        }
                    }
                }
            }
        }
        if changed {
            if clear_cache {
                self.reset_expert_cache();
            }
            *self.tic_state.borrow_mut() = proposed.clone();
            self.log_control_event(
                &format!("revert:{}", control.kind()),
                "reverted",
                format!("revert · {}", control.label()),
            );
        }
        Ok(TicReport {
            control: control.clone(),
            action: "revert",
            changed,
            bytes_advised: 0,
            state: proposed,
            budget: None,
            message: format!("tic revertido: {}", control.label()),
        })
    }

    /// Revierte todos los controles de arquitectura y deja el estado de
    /// ejecución por defecto (el modelo completo, sin cap ni congelados).
    pub fn revert_tics(&self) -> Result<TicState> {
        let current = self.tic_state();
        if !current.is_default() {
            self.reset_expert_cache();
            *self.tic_state.borrow_mut() = TicState::default();
            self.log_control_event(
                "all",
                "reverted",
                "revert · todos los tics de arquitectura".to_string(),
            );
        }
        Ok(self.tic_state())
    }

    /// Comprueba el estado de controles actual contra el presupuesto y el
    /// manifiesto efectivo (F5.1 + F5.4). Se usa tras aplicar los tics de CLI.
    pub fn enforce_tic_budget(
        &self,
        ctx: usize,
        expert_cache_mb: usize,
        ram_budget_mb: usize,
    ) -> Result<crate::budget::TicBudget> {
        let state = self.tic_state();
        let (plan, breakdown) = self.plan_for_state(&state, ctx, expert_cache_mb, ram_budget_mb)?;
        if ram_budget_mb > 0 {
            if let Some(bd) = &breakdown {
                if bd.total > plan.ram_budget_bytes {
                    crate::arch::budget_error_effective(plan.ram_budget_bytes, bd, "aplicado")?;
                }
            }
            if !plan.fits {
                return Err(crate::budget::tic_budget_error(
                    "aplicado",
                    ram_budget_mb,
                    &plan,
                ));
            }
        }
        Ok(plan)
    }

    /// Plan de presupuesto del estado de controles actual.
    pub fn current_tic_budget(
        &self,
        ctx: usize,
        expert_cache_mb: usize,
        ram_budget_mb: usize,
    ) -> Result<crate::budget::TicBudget> {
        Ok(self
            .plan_for_state(&self.tic_state(), ctx, expert_cache_mb, ram_budget_mb)?
            .0)
    }

    /// Bytes activos por token del manifiesto con el estado de controles
    /// vigente (`None` si el contenedor no trae manifiesto).
    pub fn effective_active_bytes(&self) -> Result<Option<u64>> {
        Ok(self
            .plan_for_state(&self.tic_state(), 0, 0, 0)?
            .1
            .map(|b| b.total))
    }

    fn log_control_event(&self, target: &str, state: &str, action: String) {
        self.tic_control_actions
            .set(self.tic_control_actions.get() + 1);
        if let Some(log) = self.operator_log.borrow().as_ref() {
            let event = OperatorEvent {
                ts_ms: crate::operators::unix_ms(),
                operator: "tic-control".to_string(),
                target: target.to_string(),
                tics_per_s: 0.0,
                state: state.to_string(),
                action,
                rss_bytes: rss_bytes(),
            };
            let _ = log.write(&event);
        }
    }

    fn madvise_abs(&self, part_idx: usize, offset: usize, len: usize, advice: i32) -> u64 {
        let page = PAGE_SIZE as usize;
        let Some(part) = self.parts.get(part_idx) else {
            return 0;
        };
        let start = part.payload_offset + offset;
        let aligned = start & !(page - 1);
        let end = (start + len + page - 1) & !(page - 1);
        if end <= aligned {
            return 0;
        }
        let ptr = unsafe { part.mmap.as_ptr().add(aligned) as *mut std::ffi::c_void };
        if unsafe { madvise_range(ptr, end - aligned, advice) } == 0 {
            (end - aligned) as u64
        } else {
            0
        }
    }

    fn madvise_tensor(&self, name: &str, advice: i32) -> u64 {
        match self.tensor_info(name) {
            Ok(t) => self.madvise_abs(t.part, t.offset as usize, t.nbytes as usize, advice),
            Err(_) => 0,
        }
    }

    fn madvise_layer_all(&self, layer: usize, advice: i32) -> u64 {
        self.tensors
            .values()
            .filter(|t| tensor_layer(&t.name) == Some(layer))
            .map(|t| self.madvise_abs(t.part, t.offset as usize, t.nbytes as usize, advice))
            .sum()
    }

    /// (nanosegundos, llamadas) acumulados en `matvec`/`matvec_slice` cuando
    /// `CABRITA_PROFILE` está definido.
    pub fn profile_matvec(&self) -> (u64, u64, u64, u64, u64) {
        (
            self.profile_ns.get(),
            self.profile_calls.get(),
            self.profile_expert_ns.get(),
            self.profile_attn_ns.get(),
            self.profile_out_ns.get(),
        )
    }

    pub fn profile_core_ns(&self) -> u64 {
        self.profile_core_ns.get()
    }

    /// (norma, capa completa, moe completa) en ns.
    pub fn profile_phases(&self) -> (u64, u64, u64) {
        (
            self.profile_norm_ns.get(),
            self.profile_layer_ns.get(),
            self.profile_moe_ns.get(),
        )
    }

    fn profile_add(&self, name: &str, started: Instant) {
        if !profile_enabled() {
            return;
        }
        let ns = started.elapsed().as_nanos() as u64;
        self.profile_ns.set(self.profile_ns.get() + ns);
        self.profile_calls.set(self.profile_calls.get() + 1);
        if name.contains("_exps.") {
            self.profile_expert_ns
                .set(self.profile_expert_ns.get() + ns);
        } else if name.starts_with("blk.") && name.contains("attn_") {
            self.profile_attn_ns.set(self.profile_attn_ns.get() + ns);
        } else if name == "output.weight" {
            self.profile_out_ns.set(self.profile_out_ns.get() + ns);
        }
    }

    pub fn operator_log_path(&self) -> Option<PathBuf> {
        self.operator_log
            .borrow()
            .as_ref()
            .map(|l| l.path().to_path_buf())
    }

    /// Rangos (parte, offset, longitud) de los tensores de expertos de una capa.
    fn expert_ranges(&self, layer: usize) -> Vec<(usize, usize, usize)> {
        let mut out = Vec::with_capacity(3);
        for suffix in [
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ] {
            if let Ok(t) = self.tensor_info(&format!("blk.{layer}.{suffix}")) {
                out.push((t.part, t.offset as usize, t.nbytes as usize));
            }
        }
        out
    }

    /// Despliega o suelta las páginas de todos los subparámetros (expertos)
    /// de una capa. Devuelve los bytes afectados.
    fn madvise_layer_experts(&self, layer: usize, advice: i32) -> u64 {
        if advice == MADV_DONTNEED && self.experts_frozen() {
            return 0;
        }
        let page = PAGE_SIZE as usize;
        let mut touched = 0u64;
        for (part_idx, offset, len) in self.expert_ranges(layer) {
            let part = &self.parts[part_idx];
            let start = part.payload_offset + offset;
            let aligned = start & !(page - 1);
            let end = (start + len + page - 1) & !(page - 1);
            if end <= aligned {
                continue;
            }
            let ptr = unsafe { part.mmap.as_ptr().add(aligned) as *mut std::ffi::c_void };
            let rc = unsafe { madvise_range(ptr, end - aligned, advice) };
            if rc == 0 {
                touched += (end - aligned) as u64;
            }
        }
        touched
    }

    /// Reevalúa todas las capas sin actividad nueva; así el offload ocurre
    /// también cuando el modelo queda idle entre turnos.
    fn tick_tics(&self) {
        let now = Instant::now();
        let transitions = {
            let mut slot = self.tics.borrow_mut();
            match slot.as_mut() {
                Some(t) => {
                    let mut out = Vec::new();
                    for layer in 0..t.layers() {
                        if let Some(tr) = t.tick(layer, now) {
                            out.push(tr);
                        }
                    }
                    out
                }
                None => Vec::new(),
            }
        };
        for tr in transitions {
            self.apply_transition(tr);
        }
    }

    fn apply_tics(&self, layer: usize, activations: usize) {
        let transition = {
            let mut slot = self.tics.borrow_mut();
            match slot.as_mut() {
                Some(t) => t.record(layer, activations, Instant::now()),
                None => None,
            }
        };
        let Some(tr) = transition else { return };
        self.apply_transition(tr);
    }

    fn apply_transition(&self, tr: crate::operators::TicsTransition) {
        let layer = tr.layer;
        let advice = match tr.to {
            crate::operators::DeploymentState::Deployed => MADV_WILLNEED,
            crate::operators::DeploymentState::Stopped => MADV_DONTNEED,
            crate::operators::DeploymentState::Holding => 0,
        };
        let bytes = if advice != 0 {
            self.madvise_layer_experts(layer, advice)
        } else {
            0
        };
        self.tics_actions.set(self.tics_actions.get() + 1);
        if let Some(log) = self.operator_log.borrow().as_ref() {
            let event = OperatorEvent {
                ts_ms: tr.ts_ms,
                operator: "stop-subparameter".to_string(),
                target: format!("blk.{layer}.ffn_*_exps"),
                tics_per_s: tr.tics_per_s,
                state: tr.to.as_str().to_string(),
                action: format!("{} · {} bytes", tr.action, bytes),
                rss_bytes: rss_bytes(),
            };
            let _ = log.write(&event);
        }
    }

    pub fn expert_mask(&self) -> Option<&[u64]> {
        self.expert_mask.as_deref()
    }

    /// Ajusta el presupuesto de la caché de expertos (MB; 0 = streaming).
    pub fn set_expert_cache_mb(&mut self, mb: usize) {
        self.expert_cache
            .replace(ExpertCache::new(mb.saturating_mul(1024 * 1024)));
    }

    pub fn expert_cache_mb(&self) -> usize {
        self.expert_cache.borrow().budget / (1024 * 1024)
    }

    /// Rangos de páginas (parte, inicio alineado, longitud) de un experto.
    fn expert_slab_pages(&self, layer: usize, expert: usize) -> Vec<(usize, usize, usize)> {
        let page = PAGE_SIZE as usize;
        let experts = self.cfg.experts.max(1);
        let mut out = Vec::with_capacity(3);
        for (part_idx, offset, len) in self.expert_ranges(layer) {
            let part = &self.parts[part_idx];
            let base = part.payload_offset + offset;
            let slab = len / experts;
            if slab == 0 {
                continue;
            }
            let start = base + expert * slab;
            let aligned = start & !(page - 1);
            let end = (start + slab + page - 1) & !(page - 1);
            if end > aligned {
                out.push((part_idx, aligned, end - aligned));
            }
        }
        out
    }

    /// Marca `(layer, expert)` como usado y suelta los expertos más antiguos
    /// si el presupuesto se desborda.
    fn touch_expert(&self, layer: usize, expert: usize) {
        if self.experts_frozen() {
            return;
        }
        if !self.expert_cache.borrow().enabled() {
            return;
        }
        let ranges = self.expert_slab_pages(layer, expert);
        let evicted = self
            .expert_cache
            .borrow_mut()
            .touch((layer, expert), ranges);
        for rs in evicted {
            for (part_idx, start, len) in rs {
                let part = &self.parts[part_idx];
                let ptr = unsafe { part.mmap.as_ptr().add(start) as *mut std::ffi::c_void };
                unsafe {
                    madvise_range(ptr, len, MADV_DONTNEED);
                }
            }
        }
    }

    fn norm_weight(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.tensor_info(name)?;
        if t.rows != 1 {
            return Err(Error::new(format!("'{name}' no es un vector de norma")));
        }
        let mut out = vec![0.0f32; t.cols];
        dequant_row(t.qt, self.tensor_bytes(name)?, t.cols, &mut out)?;
        Ok(out)
    }

    fn rmsnorm(&self, x: &[f32], name: &str) -> Result<Vec<f32>> {
        let started = Instant::now();
        let w = self.norm_weight(name)?;
        let mut out = x.to_vec();
        rmsnorm_inplace(&mut out, &w, self.cfg.eps);
        if profile_enabled() {
            self.profile_norm_ns
                .set(self.profile_norm_ns.get() + started.elapsed().as_nanos() as u64);
        }
        Ok(out)
    }

    fn matvec(&self, name: &str, x: &[f32], out: &mut [f32]) -> Result<()> {
        let t = self.tensor_info(name)?;
        if x.len() != t.cols {
            return Err(Error::new(format!(
                "'{name}': entrada de {} valores; se esperaban {}",
                x.len(),
                t.cols
            )));
        }
        if out.len() != t.rows {
            return Err(Error::new(format!(
                "'{name}': salida de {} valores; se esperaban {}",
                out.len(),
                t.rows
            )));
        }
        let bytes = self.tensor_bytes(name)?;
        let started = Instant::now();
        let result = if let Some(gpu) = self.vulkan.borrow_mut().as_mut() {
            gpu.matvec(name, t.qt, bytes, 0, t.rows, t.cols, x, out)
        } else {
            quant::matvec(t.qt, bytes, t.rows, t.cols, x, out)
        };
        self.profile_add(name, started);
        result
    }

    /// Matvec sobre un rango de bytes del tensor (una fila o un experto).
    fn matvec_slice(
        &self,
        name: &str,
        byte_offset: usize,
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        let t = self.tensor_info(name)?;
        let row_bytes = t.row_bytes()?;
        let len = rows
            .checked_mul(row_bytes)
            .ok_or_else(|| Error::new("matvec_slice: tamaño desbordado"))?;
        if byte_offset + len > t.nbytes as usize {
            return Err(Error::new(format!(
                "tensor '{name}': rango {byte_offset}..{} fuera de {} bytes",
                byte_offset + len,
                t.nbytes
            )));
        }
        let bytes = self.tensor_bytes(name)?;
        let started = Instant::now();
        let result = if let Some(gpu) = self.vulkan.borrow_mut().as_mut() {
            gpu.matvec(name, t.qt, bytes, byte_offset, rows, cols, x, out)
        } else {
            quant::matvec(
                t.qt,
                &bytes[byte_offset..byte_offset + len],
                rows,
                cols,
                x,
                out,
            )
        };
        self.profile_add(name, started);
        result
    }

    /// GEMM cuantizado: `out[t*rows + r] = dot(W[r], X[t])`.
    fn matmul(&self, name: &str, x: &[f32], n_tokens: usize, out: &mut [f32]) -> Result<()> {
        let t = self.tensor_info(name)?;
        if x.len() != n_tokens * t.cols || out.len() != n_tokens * t.rows {
            return Err(Error::new(format!(
                "'{name}': entrada/salida de {} y {} valores; se esperaban {}x{}",
                x.len(),
                out.len(),
                n_tokens,
                t.cols
            )));
        }
        let bytes = self.tensor_bytes(name)?;
        let started = Instant::now();
        let result = if let Some(gpu) = self.vulkan.borrow_mut().as_mut() {
            let mut result = Ok(());
            for tok in 0..n_tokens {
                if let Err(e) = gpu.matvec(
                    name,
                    t.qt,
                    bytes,
                    0,
                    t.rows,
                    t.cols,
                    &x[tok * t.cols..(tok + 1) * t.cols],
                    &mut out[tok * t.rows..(tok + 1) * t.rows],
                ) {
                    result = Err(e);
                    break;
                }
            }
            result
        } else {
            quant::matmul_tokens(t.qt, bytes, t.rows, t.cols, x, n_tokens, out)
        };
        self.profile_add(name, started);
        result
    }

    /// GEMM con sesgo opcional compartido por todas las filas del lote.
    fn matmul_bias(
        &self,
        name: &str,
        bias: Option<&str>,
        x: &[f32],
        n_tokens: usize,
        out: &mut [f32],
    ) -> Result<()> {
        self.matmul(name, x, n_tokens, out)?;
        if let Some(bias) = bias {
            let b = self.norm_weight(bias)?;
            if out.len() != n_tokens * b.len() {
                return Err(Error::new(format!(
                    "'{bias}': {} valores de sesgo para {} salidas",
                    b.len(),
                    out.len()
                )));
            }
            for tok in 0..n_tokens {
                for (o, &bv) in out[tok * b.len()..(tok + 1) * b.len()].iter_mut().zip(&b) {
                    *o += bv;
                }
            }
        }
        Ok(())
    }

    /// GEMM sobre un rango de bytes del tensor (los expertos de una capa).
    fn matmul_slice(
        &self,
        name: &str,
        byte_offset: usize,
        rows: usize,
        cols: usize,
        x: &[f32],
        n_tokens: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let t = self.tensor_info(name)?;
        let row_bytes = t.row_bytes()?;
        let len = rows
            .checked_mul(row_bytes)
            .ok_or_else(|| Error::new("matmul_slice: tamaño desbordado"))?;
        if byte_offset + len > t.nbytes as usize {
            return Err(Error::new(format!(
                "tensor '{name}': rango {byte_offset}..{} fuera de {} bytes",
                byte_offset + len,
                t.nbytes
            )));
        }
        if x.len() != n_tokens * cols || out.len() != n_tokens * rows {
            return Err(Error::new("matmul_slice: dimensiones inválidas"));
        }
        let bytes = self.tensor_bytes(name)?;
        let slice = &bytes[byte_offset..byte_offset + len];
        let started = Instant::now();
        let result = if let Some(gpu) = self.vulkan.borrow_mut().as_mut() {
            let mut result = Ok(());
            for tok in 0..n_tokens {
                if let Err(e) = gpu.matvec(
                    name,
                    t.qt,
                    slice,
                    0,
                    rows,
                    cols,
                    &x[tok * cols..(tok + 1) * cols],
                    &mut out[tok * rows..(tok + 1) * rows],
                ) {
                    result = Err(e);
                    break;
                }
            }
            result
        } else {
            quant::matmul_tokens(t.qt, slice, rows, cols, x, n_tokens, out)
        };
        self.profile_add(name, started);
        result
    }

    fn embedding(&self, token: u32) -> Result<Vec<f32>> {
        let t = self.tensor_info("token_embd.weight")?;
        if token as usize >= t.rows {
            return Err(Error::new(format!(
                "token {token} fuera del vocabulario ({})",
                t.rows
            )));
        }
        let rb = t.row_bytes()?;
        let part = &self.parts[t.part];
        let off = part.payload_offset + t.offset as usize + token as usize * rb;
        let mut out = vec![0.0f32; t.cols];
        dequant_row(t.qt, &part.mmap[off..off + rb], t.cols, &mut out)?;
        Ok(out)
    }

    /// Prefill: procesa todos los tokens y devuelve los logits del último.
    ///
    /// Con gpt-oss y más de un token se usa el camino por lotes (GEMM): las
    /// proyecciones y los expertos se calculan para todo el prompt a la vez.
    /// `CABRITA_NO_BATCH_PREFILL=1` fuerza el camino token a token.
    pub fn forward_tokens(&mut self, tokens: &[u32], cache: &mut KvCache) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(Error::new("no hay tokens que procesar"));
        }
        if cache.len + tokens.len() > cache.capacity {
            return Err(Error::new(format!(
                "contexto lleno ({} tokens); usa --ctx para ampliarlo",
                cache.capacity
            )));
        }
        // El camino por lotes se usa con gpt-oss; OLMoE sigue token a token.
        if tokens.len() > 1 && self.gptoss.is_some() && batch_prefill_enabled() {
            return self.prefill_batch(tokens, cache);
        }
        self.forward_tokens_sequential(tokens, cache)
    }

    /// Camino de referencia: un `forward_token` por token.
    pub fn forward_tokens_sequential(
        &mut self,
        tokens: &[u32],
        cache: &mut KvCache,
    ) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(Error::new("no hay tokens que procesar"));
        }
        if cache.len + tokens.len() > cache.capacity {
            return Err(Error::new(format!(
                "contexto lleno ({} tokens); usa --ctx para ampliarlo",
                cache.capacity
            )));
        }
        let mut logits = Vec::new();
        for &token in tokens {
            logits = self.forward_token(token, cache)?;
        }
        Ok(logits)
    }

    /// Prefill por lotes: capa a capa con todos los tokens del prompt.
    ///
    /// Solo se proyectan los logits del último token (los intermedios no se
    /// usan en generación), y cada experto se lee una vez por capa y se
    /// multiplica por todos los tokens que lo eligieron.
    pub fn prefill_batch(&self, tokens: &[u32], cache: &mut KvCache) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(Error::new("no hay tokens que procesar"));
        }
        if cache.len + tokens.len() > cache.capacity {
            return Err(Error::new(format!(
                "contexto lleno ({} tokens); usa --ctx para ampliarlo",
                cache.capacity
            )));
        }
        let n = tokens.len();
        let hidden = self.cfg.hidden;
        let start_pos = cache.len;
        let mut h = vec![0.0f32; n * hidden];
        for (t, &token) in tokens.iter().enumerate() {
            let e = self.embedding(token)?;
            h[t * hidden..(t + 1) * hidden].copy_from_slice(&e);
        }
        // Un tick por token: mantiene la semántica temporal de TICS.
        for _ in 0..n {
            self.tick_tics();
        }
        for layer in 0..self.cfg.layers {
            if !self.layer_enabled(layer) {
                continue;
            }
            self.prefetch_next_layer(layer);
            self.layer_forward_batch(layer, &mut h, start_pos, n, cache)?;
            if self.gptoss.is_some() && stream_layers() && !self.expert_cache.borrow().enabled() {
                self.madvise_layer_experts(layer, MADV_DONTNEED);
            }
        }
        let last = &h[(n - 1) * hidden..n * hidden];
        let hn = self.rmsnorm(last, "output_norm.weight")?;
        let mut logits = vec![0.0f32; self.cfg.vocab];
        self.matvec("output.weight", &hn, &mut logits)?;
        cache.len += n;
        Ok(logits)
    }

    pub fn forward_token(&mut self, token: u32, cache: &mut KvCache) -> Result<Vec<f32>> {
        self.tick_tics();
        if cache.len >= cache.capacity {
            return Err(Error::new(format!(
                "contexto lleno ({} tokens); usa --ctx para ampliarlo",
                cache.capacity
            )));
        }
        let pos = cache.len;
        let mut h = self.embedding(token)?;
        for layer in 0..self.cfg.layers {
            if !self.layer_enabled(layer) {
                continue;
            }
            self.prefetch_next_layer(layer);
            h = self.layer_forward(layer, &h, pos, cache)?;
            // Streaming por bloques: en gpt-oss cada capa se procesa y sus
            // expertos se sueltan antes de pasar a la siguiente, de modo que
            // el RSS no acumula los 24 bloques del modelo. `CABRITA_NO_STREAM`
            // desactiva la liberación para medir el coste del refault.
            if self.gptoss.is_some() && stream_layers() && !self.expert_cache.borrow().enabled() {
                self.madvise_layer_experts(layer, MADV_DONTNEED);
            }
        }
        let hn = self.rmsnorm(&h, "output_norm.weight")?;
        let mut logits = vec![0.0f32; self.cfg.vocab];
        self.matvec("output.weight", &hn, &mut logits)?;
        cache.len += 1;
        Ok(logits)
    }

    fn layer_forward(
        &self,
        layer: usize,
        h: &[f32],
        pos: usize,
        cache: &mut KvCache,
    ) -> Result<Vec<f32>> {
        if let Some(gp) = self.gptoss {
            return self.layer_forward_gptoss(layer, h, pos, cache, &gp);
        }
        let p = |s: &str| format!("blk.{layer}.{s}");
        let hidden = self.cfg.hidden;
        let hd = self.cfg.head_dim;
        let kv_dim = self.cfg.kv_heads * hd;
        let hn = self.rmsnorm(h, &p("attn_norm.weight"))?;

        let mut q = vec![0.0f32; hidden];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        self.matvec(&p("attn_q.weight"), &hn, &mut q)?;
        self.matvec(&p("attn_k.weight"), &hn, &mut k)?;
        self.matvec(&p("attn_v.weight"), &hn, &mut v)?;

        // OLMoE aplica q_norm/k_norm sobre la proyección completa, antes de
        // dividir en cabezas. En GQA la norma de K cubre solo kv_heads.
        let qn = self.norm_weight(&p("attn_q_norm.weight"))?;
        let kn = self.norm_weight(&p("attn_k_norm.weight"))?;
        if qn.len() != q.len() || kn.len() != k.len() {
            return Err(Error::new(format!(
                "capa {layer}: normas q/k incompatibles con GQA ({} y {} vs {} y {})",
                qn.len(),
                kn.len(),
                q.len(),
                k.len()
            )));
        }
        rmsnorm_inplace(&mut q, &qn, self.cfg.eps);
        rmsnorm_inplace(&mut k, &kn, self.cfg.eps);

        apply_rope(&mut q, pos, self.cfg.heads, &self.cfg);
        apply_rope(&mut k, pos, self.cfg.kv_heads, &self.cfg);
        cache.append(layer, &k, &v, pos);

        let attn = attention_heads(&q, cache, layer, pos, self.cfg.heads, self.cfg.kv_heads, hd);

        let mut ao = vec![0.0f32; hidden];
        self.matvec(&p("attn_output.weight"), &attn, &mut ao)?;
        let mut h1 = vec![0.0f32; hidden];
        for i in 0..hidden {
            h1[i] = h[i] + ao[i];
        }

        let hn2 = self.rmsnorm(&h1, &p("ffn_norm.weight"))?;
        let moe = self.moe_forward(layer, &hn2)?;
        let mut out = vec![0.0f32; hidden];
        for i in 0..hidden {
            out[i] = h1[i] + moe[i];
        }
        Ok(out)
    }

    /// Bloque de gpt-oss: q/k/v con sesgo, sin q_norm/k_norm, RoPE YaRN,
    /// atención con sumideros y ventana deslizante, y MoE con activación
    /// recortada.
    fn layer_forward_gptoss(
        &self,
        layer: usize,
        h: &[f32],
        pos: usize,
        cache: &mut KvCache,
        gp: &GptOssParams,
    ) -> Result<Vec<f32>> {
        let layer_started = Instant::now();
        let result = self.layer_forward_gptoss_inner(layer, h, pos, cache, gp);
        if profile_enabled() {
            self.profile_layer_ns
                .set(self.profile_layer_ns.get() + layer_started.elapsed().as_nanos() as u64);
        }
        result
    }

    fn layer_forward_gptoss_inner(
        &self,
        layer: usize,
        h: &[f32],
        pos: usize,
        cache: &mut KvCache,
        gp: &GptOssParams,
    ) -> Result<Vec<f32>> {
        let p = |s: &str| format!("blk.{layer}.{s}");
        let hidden = self.cfg.hidden;
        let hd = self.cfg.head_dim;
        let heads = self.cfg.heads;
        let kv_heads = self.cfg.kv_heads;
        let q_dim = heads * hd;
        let kv_dim = kv_heads * hd;

        let hn = self.rmsnorm(h, &p("attn_norm.weight"))?;

        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        self.matvec_bias(&p("attn_q.weight"), Some(&p("attn_q.bias")), &hn, &mut q)?;
        self.matvec_bias(&p("attn_k.weight"), Some(&p("attn_k.bias")), &hn, &mut k)?;
        self.matvec_bias(&p("attn_v.weight"), Some(&p("attn_v.bias")), &hn, &mut v)?;

        apply_rope_factor(&mut q, pos, heads, &self.cfg, gp.rope_attn_factor);
        apply_rope_factor(&mut k, pos, kv_heads, &self.cfg, gp.rope_attn_factor);
        cache.append(layer, &k, &v, pos);

        let sinks = self.norm_weight(&p("attn_sinks.weight"))?;
        if sinks.len() != heads {
            return Err(Error::new(format!(
                "capa {layer}: attn_sinks tiene {} valores; se esperaban {heads}",
                sinks.len()
            )));
        }
        // gpt-oss alterna atención local (capas pares) y global (impares).
        let window = if layer % 2 == 0 && gp.sliding_window > 0 {
            Some(gp.sliding_window)
        } else {
            None
        };
        let core_start = Instant::now();
        let attn =
            attention_heads_sinks(&q, cache, layer, pos, heads, kv_heads, hd, &sinks, window);
        if profile_enabled() {
            self.profile_core_ns
                .set(self.profile_core_ns.get() + core_start.elapsed().as_nanos() as u64);
        }

        let mut ao = vec![0.0f32; hidden];
        self.matvec_bias(
            &p("attn_output.weight"),
            Some(&p("attn_output.bias")),
            &attn,
            &mut ao,
        )?;
        let mut h1 = vec![0.0f32; hidden];
        for i in 0..hidden {
            h1[i] = h[i] + ao[i];
        }

        let hn2 = self.rmsnorm(&h1, &p("post_attention_norm.weight"))?;
        let moe = self.moe_forward_gptoss(layer, &hn2, gp)?;
        let mut out = vec![0.0f32; hidden];
        for i in 0..hidden {
            out[i] = h1[i] + moe[i];
        }
        Ok(out)
    }

    /// Bloque por lotes: dispatch por arquitectura.
    fn layer_forward_batch(
        &self,
        layer: usize,
        h: &mut [f32],
        start_pos: usize,
        n: usize,
        cache: &mut KvCache,
    ) -> Result<()> {
        if let Some(gp) = self.gptoss.as_ref() {
            self.layer_forward_batch_gptoss(layer, h, start_pos, n, cache, gp)
        } else {
            self.layer_forward_batch_olmoe(layer, h, start_pos, n, cache)
        }
    }

    fn layer_forward_batch_gptoss(
        &self,
        layer: usize,
        h: &mut [f32],
        start_pos: usize,
        n: usize,
        cache: &mut KvCache,
        gp: &GptOssParams,
    ) -> Result<()> {
        let p = |s: &str| format!("blk.{layer}.{s}");
        let hidden = self.cfg.hidden;
        let hd = self.cfg.head_dim;
        let heads = self.cfg.heads;
        let kv_heads = self.cfg.kv_heads;
        let q_dim = heads * hd;
        let kv_dim = kv_heads * hd;

        let w = self.norm_weight(&p("attn_norm.weight"))?;
        let mut hn = h.to_vec();
        for t in 0..n {
            rmsnorm_inplace(&mut hn[t * hidden..(t + 1) * hidden], &w, self.cfg.eps);
        }
        let mut q = vec![0.0f32; n * q_dim];
        let mut k = vec![0.0f32; n * kv_dim];
        let mut v = vec![0.0f32; n * kv_dim];
        self.matmul_bias(&p("attn_q.weight"), Some(&p("attn_q.bias")), &hn, n, &mut q)?;
        self.matmul_bias(&p("attn_k.weight"), Some(&p("attn_k.bias")), &hn, n, &mut k)?;
        self.matmul_bias(&p("attn_v.weight"), Some(&p("attn_v.bias")), &hn, n, &mut v)?;

        for t in 0..n {
            let pos = start_pos + t;
            apply_rope_factor(
                &mut q[t * q_dim..(t + 1) * q_dim],
                pos,
                heads,
                &self.cfg,
                gp.rope_attn_factor,
            );
            apply_rope_factor(
                &mut k[t * kv_dim..(t + 1) * kv_dim],
                pos,
                kv_heads,
                &self.cfg,
                gp.rope_attn_factor,
            );
            cache.append(
                layer,
                &k[t * kv_dim..(t + 1) * kv_dim],
                &v[t * kv_dim..(t + 1) * kv_dim],
                pos,
            );
        }

        let sinks = self.norm_weight(&p("attn_sinks.weight"))?;
        if sinks.len() != heads {
            return Err(Error::new(format!(
                "capa {layer}: attn_sinks tiene {} valores; se esperaban {heads}",
                sinks.len()
            )));
        }
        let window = if layer % 2 == 0 && gp.sliding_window > 0 {
            Some(gp.sliding_window)
        } else {
            None
        };
        let core_start = Instant::now();
        let mut attn = vec![0.0f32; n * q_dim];
        for t in 0..n {
            let a = attention_heads_sinks(
                &q[t * q_dim..(t + 1) * q_dim],
                cache,
                layer,
                start_pos + t,
                heads,
                kv_heads,
                hd,
                &sinks,
                window,
            );
            attn[t * q_dim..(t + 1) * q_dim].copy_from_slice(&a);
        }
        if profile_enabled() {
            self.profile_core_ns
                .set(self.profile_core_ns.get() + core_start.elapsed().as_nanos() as u64);
        }

        let mut ao = vec![0.0f32; n * hidden];
        self.matmul_bias(
            &p("attn_output.weight"),
            Some(&p("attn_output.bias")),
            &attn,
            n,
            &mut ao,
        )?;
        for i in 0..n * hidden {
            h[i] += ao[i];
        }

        let w2 = self.norm_weight(&p("post_attention_norm.weight"))?;
        let mut hn2 = h.to_vec();
        for t in 0..n {
            rmsnorm_inplace(&mut hn2[t * hidden..(t + 1) * hidden], &w2, self.cfg.eps);
        }
        let moe = self.moe_forward_gptoss_batch(layer, &hn2, n, gp)?;
        for i in 0..n * hidden {
            h[i] += moe[i];
        }
        Ok(())
    }

    fn layer_forward_batch_olmoe(
        &self,
        layer: usize,
        h: &mut [f32],
        start_pos: usize,
        n: usize,
        cache: &mut KvCache,
    ) -> Result<()> {
        let p = |s: &str| format!("blk.{layer}.{s}");
        let hidden = self.cfg.hidden;
        let hd = self.cfg.head_dim;
        let heads = self.cfg.heads;
        let kv_heads = self.cfg.kv_heads;
        let kv_dim = kv_heads * hd;

        let w = self.norm_weight(&p("attn_norm.weight"))?;
        let mut hn = h.to_vec();
        for t in 0..n {
            rmsnorm_inplace(&mut hn[t * hidden..(t + 1) * hidden], &w, self.cfg.eps);
        }
        let mut q = vec![0.0f32; n * hidden];
        let mut k = vec![0.0f32; n * kv_dim];
        let mut v = vec![0.0f32; n * kv_dim];
        self.matmul(&p("attn_q.weight"), &hn, n, &mut q)?;
        self.matmul(&p("attn_k.weight"), &hn, n, &mut k)?;
        self.matmul(&p("attn_v.weight"), &hn, n, &mut v)?;

        let qn = self.norm_weight(&p("attn_q_norm.weight"))?;
        let kn = self.norm_weight(&p("attn_k_norm.weight"))?;
        if qn.len() != hidden || kn.len() != kv_dim {
            return Err(Error::new(format!(
                "capa {layer}: normas q/k incompatibles con GQA ({} y {} vs {} y {})",
                qn.len(),
                kn.len(),
                hidden,
                kv_dim
            )));
        }
        for t in 0..n {
            let pos = start_pos + t;
            rmsnorm_inplace(&mut q[t * hidden..(t + 1) * hidden], &qn, self.cfg.eps);
            rmsnorm_inplace(&mut k[t * kv_dim..(t + 1) * kv_dim], &kn, self.cfg.eps);
            apply_rope(&mut q[t * hidden..(t + 1) * hidden], pos, heads, &self.cfg);
            apply_rope(
                &mut k[t * kv_dim..(t + 1) * kv_dim],
                pos,
                kv_heads,
                &self.cfg,
            );
            cache.append(
                layer,
                &k[t * kv_dim..(t + 1) * kv_dim],
                &v[t * kv_dim..(t + 1) * kv_dim],
                pos,
            );
        }

        let core_start = Instant::now();
        let mut attn = vec![0.0f32; n * hidden];
        for t in 0..n {
            let a = attention_heads(
                &q[t * hidden..(t + 1) * hidden],
                cache,
                layer,
                start_pos + t,
                heads,
                kv_heads,
                hd,
            );
            attn[t * hidden..(t + 1) * hidden].copy_from_slice(&a);
        }
        if profile_enabled() {
            self.profile_core_ns
                .set(self.profile_core_ns.get() + core_start.elapsed().as_nanos() as u64);
        }

        let mut ao = vec![0.0f32; n * hidden];
        self.matmul(&p("attn_output.weight"), &attn, n, &mut ao)?;
        for i in 0..n * hidden {
            h[i] += ao[i];
        }

        let w2 = self.norm_weight(&p("ffn_norm.weight"))?;
        let mut hn2 = h.to_vec();
        for t in 0..n {
            rmsnorm_inplace(&mut hn2[t * hidden..(t + 1) * hidden], &w2, self.cfg.eps);
        }
        let moe = self.moe_forward_batch(layer, &hn2, n)?;
        for i in 0..n * hidden {
            h[i] += moe[i];
        }
        Ok(())
    }

    /// Matvec más sesgo opcional (gpt-oss usa sesgos en q/k/v/output y router).
    fn matvec_bias(
        &self,
        name: &str,
        bias: Option<&str>,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        self.matvec(name, x, out)?;
        if let Some(bias) = bias {
            let b = self.norm_weight(bias)?;
            if b.len() != out.len() {
                return Err(Error::new(format!(
                    "'{bias}': {} valores de sesgo para {} salidas",
                    b.len(),
                    out.len()
                )));
            }
            for (o, &bv) in out.iter_mut().zip(&b) {
                *o += bv;
            }
        }
        Ok(())
    }

    /// Fila de sesgo de un experto en tensores de forma (cols, n_expert).
    fn expert_bias(&self, name: &str, expert: usize) -> Result<Vec<f32>> {
        let t = self.tensor_info(name)?;
        if expert >= t.rows {
            return Err(Error::new(format!(
                "tensor '{name}': experto {expert} fuera de rango ({})",
                t.rows
            )));
        }
        let rb = t.row_bytes()?;
        let part = &self.parts[t.part];
        let off = part.payload_offset + t.offset as usize + expert * rb;
        let mut out = vec![0.0f32; t.cols];
        dequant_row(t.qt, &part.mmap[off..off + rb], t.cols, &mut out)?;
        Ok(out)
    }

    /// MoE de gpt-oss: router con sesgo, top-k renormalizado y activación
    /// recortada `(up + 1) * gate * sigmoid(alpha * gate)`.
    fn moe_forward_gptoss(&self, layer: usize, x: &[f32], gp: &GptOssParams) -> Result<Vec<f32>> {
        let started = Instant::now();
        let result = self.moe_forward_gptoss_inner(layer, x, gp);
        if profile_enabled() {
            self.profile_moe_ns
                .set(self.profile_moe_ns.get() + started.elapsed().as_nanos() as u64);
        }
        result
    }

    fn moe_forward_gptoss_inner(
        &self,
        layer: usize,
        x: &[f32],
        gp: &GptOssParams,
    ) -> Result<Vec<f32>> {
        let p = |s: &str| format!("blk.{layer}.{s}");
        let hidden = self.cfg.hidden;
        let inter = self.cfg.intermediate;

        let mut probs = vec![0.0f32; self.cfg.experts];
        self.matvec_bias(
            &p("ffn_gate_inp.weight"),
            Some(&p("ffn_gate_inp.bias")),
            x,
            &mut probs,
        )?;
        softmax_inplace(&mut probs);

        let mut order: Vec<usize> = (0..self.cfg.experts).collect();
        order.sort_by(|&a, &b| {
            probs[b]
                .partial_cmp(&probs[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        let k = self.effective_moe_k(order.len());

        if let Some(usage) = self.usage.borrow_mut().as_mut() {
            for &e in &order[..k] {
                usage[layer][e] += 1;
            }
        }
        self.apply_tics(layer, k);

        let mut weights: Vec<f32> = order[..k].iter().map(|&e| probs[e]).collect();
        let sum: f32 = weights.iter().sum();
        if sum > 0.0 {
            for w in weights.iter_mut() {
                *w /= sum;
            }
        }

        let mut out = vec![0.0f32; hidden];
        for (slot, &expert) in order[..k].iter().enumerate() {
            let w = weights[slot];
            let mut gate =
                self.expert_matvec(&p("ffn_gate_exps.weight"), expert, inter, hidden, x)?;
            let mut up = self.expert_matvec(&p("ffn_up_exps.weight"), expert, inter, hidden, x)?;
            let gb = self.expert_bias(&p("ffn_gate_exps.bias"), expert)?;
            let ub = self.expert_bias(&p("ffn_up_exps.bias"), expert)?;
            for i in 0..inter {
                gate[i] = (gate[i] + gb[i]).min(gp.limit);
                up[i] = (up[i] + ub[i]).clamp(-gp.limit, gp.limit);
            }
            let act: Vec<f32> = gate
                .iter()
                .zip(&up)
                .map(|(&g, &u)| (u + 1.0) * g * (1.0 / (1.0 + (-gp.alpha * g).exp())))
                .collect();
            let down =
                self.expert_matvec(&p("ffn_down_exps.weight"), expert, hidden, inter, &act)?;
            let db = self.expert_bias(&p("ffn_down_exps.bias"), expert)?;
            for i in 0..hidden {
                out[i] += w * (down[i] + db[i]);
            }
        }
        Ok(out)
    }

    fn moe_forward(&self, layer: usize, x: &[f32]) -> Result<Vec<f32>> {
        let p = |s: &str| format!("blk.{layer}.{s}");
        let hidden = self.cfg.hidden;
        let inter = self.cfg.intermediate;

        let mut probs = vec![0.0f32; self.cfg.experts];
        self.matvec(&p("ffn_gate_inp.weight"), x, &mut probs)?;
        softmax_inplace(&mut probs);

        let mut order: Vec<usize> = (0..self.cfg.experts).collect();
        if let Some(mask) = &self.expert_mask {
            let bits = mask[layer];
            order.retain(|&e| bits & (1u64 << e) != 0);
            if order.is_empty() {
                return Err(Error::new(format!(
                    "capa {layer}: la máscara de expertos no deja ninguno"
                )));
            }
        }
        order.sort_by(|&a, &b| {
            probs[b]
                .partial_cmp(&probs[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        let k = self.effective_moe_k(order.len());

        if let Some(usage) = self.usage.borrow_mut().as_mut() {
            for &e in &order[..k] {
                usage[layer][e] += 1;
            }
        }

        self.apply_tics(layer, k);

        let mut weights: Vec<f32> = order[..k].iter().map(|&e| probs[e]).collect();
        if self.renormalize_moe {
            let sum: f32 = weights.iter().sum();
            if sum > 0.0 {
                for w in weights.iter_mut() {
                    *w /= sum;
                }
            }
        }

        let mut out = vec![0.0f32; hidden];
        for (slot, &expert) in order[..k].iter().enumerate() {
            let w = weights[slot];
            let gate = self.expert_matvec(&p("ffn_gate_exps.weight"), expert, inter, hidden, x)?;
            let up = self.expert_matvec(&p("ffn_up_exps.weight"), expert, inter, hidden, x)?;
            let act: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| silu(g) * u).collect();
            let down =
                self.expert_matvec(&p("ffn_down_exps.weight"), expert, hidden, inter, &act)?;
            for i in 0..hidden {
                out[i] += w * down[i];
            }
        }
        Ok(out)
    }

    /// MoE de gpt-oss por lotes: el router se calcula de golpe y cada experto
    /// se multiplica por todos los tokens que lo eligieron.
    fn moe_forward_gptoss_batch(
        &self,
        layer: usize,
        x: &[f32],
        n: usize,
        gp: &GptOssParams,
    ) -> Result<Vec<f32>> {
        let started = Instant::now();
        let result = self.moe_forward_gptoss_batch_inner(layer, x, n, gp);
        if profile_enabled() {
            self.profile_moe_ns
                .set(self.profile_moe_ns.get() + started.elapsed().as_nanos() as u64);
        }
        result
    }

    fn moe_forward_gptoss_batch_inner(
        &self,
        layer: usize,
        x: &[f32],
        n: usize,
        gp: &GptOssParams,
    ) -> Result<Vec<f32>> {
        let p = |s: &str| format!("blk.{layer}.{s}");
        let hidden = self.cfg.hidden;
        let inter = self.cfg.intermediate;
        let experts = self.cfg.experts;

        let mut probs = vec![0.0f32; n * experts];
        self.matmul_bias(
            &p("ffn_gate_inp.weight"),
            Some(&p("ffn_gate_inp.bias")),
            x,
            n,
            &mut probs,
        )?;

        let mut orders: Vec<Vec<usize>> = Vec::with_capacity(n);
        let mut weights: Vec<Vec<f32>> = Vec::with_capacity(n);
        {
            let mut usage = self.usage.borrow_mut();
            for t in 0..n {
                let row = &mut probs[t * experts..(t + 1) * experts];
                softmax_inplace(row);
                let mut order: Vec<usize> = (0..experts).collect();
                order.sort_by(|&a, &b| {
                    row[b]
                        .partial_cmp(&row[a])
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(a.cmp(&b))
                });
                let k = self.effective_moe_k(order.len());
                if let Some(u) = usage.as_mut() {
                    for &e in &order[..k] {
                        u[layer][e] += 1;
                    }
                }
                let mut w: Vec<f32> = order[..k].iter().map(|&e| row[e]).collect();
                let sum: f32 = w.iter().sum();
                if sum > 0.0 {
                    for v in w.iter_mut() {
                        *v /= sum;
                    }
                }
                orders.push(order[..k].to_vec());
                weights.push(w);
            }
        }
        let k = self.effective_moe_k(experts);
        self.apply_tics(layer, n * k);

        // Asignaciones por experto: (token, slot dentro del top-k).
        let mut groups: Vec<Vec<(usize, usize)>> = vec![Vec::new(); experts];
        for t in 0..n {
            for (slot, &e) in orders[t].iter().enumerate() {
                groups[e].push((t, slot));
            }
        }

        let gate_rb = self.tensor_info(&p("ffn_gate_exps.weight"))?.row_bytes()?;
        let up_rb = self.tensor_info(&p("ffn_up_exps.weight"))?.row_bytes()?;
        let down_rb = self.tensor_info(&p("ffn_down_exps.weight"))?.row_bytes()?;
        // Cada (token, slot) escribe su contribución y se suman al final en
        // orden de slot: así el resultado es idéntico al camino token a token.
        let mut contrib = vec![0.0f32; n * k * hidden];
        for (expert, group) in groups.iter().enumerate() {
            if group.is_empty() {
                continue;
            }
            let m = group.len();
            let mut xe = vec![0.0f32; m * hidden];
            for (row, &(t, _)) in group.iter().enumerate() {
                xe[row * hidden..(row + 1) * hidden]
                    .copy_from_slice(&x[t * hidden..(t + 1) * hidden]);
            }
            self.touch_expert(layer, expert);
            let mut gate = vec![0.0f32; m * inter];
            let mut up = vec![0.0f32; m * inter];
            self.matmul_slice(
                &p("ffn_gate_exps.weight"),
                expert * inter * gate_rb,
                inter,
                hidden,
                &xe,
                m,
                &mut gate,
            )?;
            self.matmul_slice(
                &p("ffn_up_exps.weight"),
                expert * inter * up_rb,
                inter,
                hidden,
                &xe,
                m,
                &mut up,
            )?;
            let gb = self.expert_bias(&p("ffn_gate_exps.bias"), expert)?;
            let ub = self.expert_bias(&p("ffn_up_exps.bias"), expert)?;
            let mut act = vec![0.0f32; m * inter];
            for row in 0..m {
                for i in 0..inter {
                    let idx = row * inter + i;
                    let g = (gate[idx] + gb[i]).min(gp.limit);
                    let u = (up[idx] + ub[i]).clamp(-gp.limit, gp.limit);
                    act[idx] = (u + 1.0) * g * (1.0 / (1.0 + (-gp.alpha * g).exp()));
                }
            }
            let mut down = vec![0.0f32; m * hidden];
            self.matmul_slice(
                &p("ffn_down_exps.weight"),
                expert * hidden * down_rb,
                hidden,
                inter,
                &act,
                m,
                &mut down,
            )?;
            let db = self.expert_bias(&p("ffn_down_exps.bias"), expert)?;
            for (row, &(t, slot)) in group.iter().enumerate() {
                let w = weights[t][slot];
                let dst = &mut contrib[(t * k + slot) * hidden..(t * k + slot + 1) * hidden];
                for i in 0..hidden {
                    dst[i] = w * (down[row * hidden + i] + db[i]);
                }
            }
        }

        let mut out = vec![0.0f32; n * hidden];
        for t in 0..n {
            for slot in 0..k {
                let src = &contrib[(t * k + slot) * hidden..(t * k + slot + 1) * hidden];
                for i in 0..hidden {
                    out[t * hidden + i] += src[i];
                }
            }
        }
        Ok(out)
    }

    /// MoE de OLMoE por lotes (sin sesgos, activación SwiGLU).
    fn moe_forward_batch(&self, layer: usize, x: &[f32], n: usize) -> Result<Vec<f32>> {
        let started = Instant::now();
        let result = self.moe_forward_batch_inner(layer, x, n);
        if profile_enabled() {
            self.profile_moe_ns
                .set(self.profile_moe_ns.get() + started.elapsed().as_nanos() as u64);
        }
        result
    }

    fn moe_forward_batch_inner(&self, layer: usize, x: &[f32], n: usize) -> Result<Vec<f32>> {
        let p = |s: &str| format!("blk.{layer}.{s}");
        let hidden = self.cfg.hidden;
        let inter = self.cfg.intermediate;
        let experts = self.cfg.experts;

        let mut probs = vec![0.0f32; n * experts];
        self.matmul(&p("ffn_gate_inp.weight"), x, n, &mut probs)?;

        let mut orders: Vec<Vec<usize>> = Vec::with_capacity(n);
        let mut weights: Vec<Vec<f32>> = Vec::with_capacity(n);
        {
            let mut usage = self.usage.borrow_mut();
            for t in 0..n {
                let row = &mut probs[t * experts..(t + 1) * experts];
                softmax_inplace(row);
                let mut order: Vec<usize> = (0..experts).collect();
                if let Some(mask) = &self.expert_mask {
                    let bits = mask[layer];
                    order.retain(|&e| bits & (1u64 << e) != 0);
                    if order.is_empty() {
                        return Err(Error::new(format!(
                            "capa {layer}: la máscara de expertos no deja ninguno"
                        )));
                    }
                }
                order.sort_by(|&a, &b| {
                    row[b]
                        .partial_cmp(&row[a])
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(a.cmp(&b))
                });
                let k = self.effective_moe_k(order.len());
                if let Some(u) = usage.as_mut() {
                    for &e in &order[..k] {
                        u[layer][e] += 1;
                    }
                }
                let mut w: Vec<f32> = order[..k].iter().map(|&e| row[e]).collect();
                if self.renormalize_moe {
                    let sum: f32 = w.iter().sum();
                    if sum > 0.0 {
                        for v in w.iter_mut() {
                            *v /= sum;
                        }
                    }
                }
                orders.push(order[..k].to_vec());
                weights.push(w);
            }
        }
        let k = self.effective_moe_k(experts);
        self.apply_tics(layer, n * k);

        let mut groups: Vec<Vec<(usize, usize)>> = vec![Vec::new(); experts];
        for t in 0..n {
            for (slot, &e) in orders[t].iter().enumerate() {
                groups[e].push((t, slot));
            }
        }

        let gate_rb = self.tensor_info(&p("ffn_gate_exps.weight"))?.row_bytes()?;
        let up_rb = self.tensor_info(&p("ffn_up_exps.weight"))?.row_bytes()?;
        let down_rb = self.tensor_info(&p("ffn_down_exps.weight"))?.row_bytes()?;
        let mut contrib = vec![0.0f32; n * k * hidden];
        for (expert, group) in groups.iter().enumerate() {
            if group.is_empty() {
                continue;
            }
            let m = group.len();
            let mut xe = vec![0.0f32; m * hidden];
            for (row, &(t, _)) in group.iter().enumerate() {
                xe[row * hidden..(row + 1) * hidden]
                    .copy_from_slice(&x[t * hidden..(t + 1) * hidden]);
            }
            self.touch_expert(layer, expert);
            let mut gate = vec![0.0f32; m * inter];
            let mut up = vec![0.0f32; m * inter];
            self.matmul_slice(
                &p("ffn_gate_exps.weight"),
                expert * inter * gate_rb,
                inter,
                hidden,
                &xe,
                m,
                &mut gate,
            )?;
            self.matmul_slice(
                &p("ffn_up_exps.weight"),
                expert * inter * up_rb,
                inter,
                hidden,
                &xe,
                m,
                &mut up,
            )?;
            let mut act = vec![0.0f32; m * inter];
            for row in 0..m {
                for i in 0..inter {
                    let idx = row * inter + i;
                    act[idx] = silu(gate[idx]) * up[idx];
                }
            }
            let mut down = vec![0.0f32; m * hidden];
            self.matmul_slice(
                &p("ffn_down_exps.weight"),
                expert * hidden * down_rb,
                hidden,
                inter,
                &act,
                m,
                &mut down,
            )?;
            for (row, &(t, slot)) in group.iter().enumerate() {
                let w = weights[t][slot];
                let dst = &mut contrib[(t * k + slot) * hidden..(t * k + slot + 1) * hidden];
                for i in 0..hidden {
                    dst[i] = w * down[row * hidden + i];
                }
            }
        }

        let mut out = vec![0.0f32; n * hidden];
        for t in 0..n {
            for slot in 0..k {
                let src = &contrib[(t * k + slot) * hidden..(t * k + slot + 1) * hidden];
                for i in 0..hidden {
                    out[t * hidden + i] += src[i];
                }
            }
        }
        Ok(out)
    }

    fn expert_matvec(
        &self,
        name: &str,
        expert: usize,
        rows_per_expert: usize,
        cols: usize,
        x: &[f32],
    ) -> Result<Vec<f32>> {
        let t = self.tensor_info(name)?;
        if rows_per_expert == 0 || t.rows % rows_per_expert != 0 {
            return Err(Error::new(format!(
                "tensor '{}': filas no divisibles por experto",
                t.name
            )));
        }
        let rb = t.row_bytes()?;
        let start = expert * rows_per_expert * rb;
        let end = start + rows_per_expert * rb;
        if end > t.nbytes as usize {
            return Err(Error::new(format!(
                "tensor '{}': experto {expert} fuera de rango",
                t.name
            )));
        }
        if let Some(layer) = name
            .strip_prefix("blk.")
            .and_then(|rest| rest.split('.').next())
            .and_then(|n| n.parse::<usize>().ok())
        {
            self.touch_expert(layer, expert);
        }
        let mut out = vec![0.0f32; rows_per_expert];
        self.matvec_slice(name, start, rows_per_expert, cols, x, &mut out)?;
        Ok(out)
    }
}

pub struct KvCache {
    capacity: usize,
    pub len: usize,
    kv_heads: usize,
    head_dim: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl KvCache {
    pub fn new(layers: usize, kv_heads: usize, head_dim: usize, capacity: usize) -> Self {
        Self {
            capacity,
            len: 0,
            kv_heads,
            head_dim,
            k: (0..layers).map(|_| Vec::new()).collect(),
            v: (0..layers).map(|_| Vec::new()).collect(),
        }
    }

    fn ensure(&mut self, layer: usize) {
        if self.k[layer].is_empty() {
            let n = self.kv_heads * self.capacity * self.head_dim;
            self.k[layer] = vec![0.0f32; n];
            self.v[layer] = vec![0.0f32; n];
        }
    }

    fn append(&mut self, layer: usize, k: &[f32], v: &[f32], pos: usize) {
        self.ensure(layer);
        for h in 0..self.kv_heads {
            let dst = (h * self.capacity + pos) * self.head_dim;
            let src = h * self.head_dim;
            self.k[layer][dst..dst + self.head_dim].copy_from_slice(&k[src..src + self.head_dim]);
            self.v[layer][dst..dst + self.head_dim].copy_from_slice(&v[src..src + self.head_dim]);
        }
    }

    fn k_at(&self, layer: usize, head: usize, t: usize) -> &[f32] {
        let base = (head * self.capacity + t) * self.head_dim;
        &self.k[layer][base..base + self.head_dim]
    }

    fn v_at(&self, layer: usize, head: usize, t: usize) -> &[f32] {
        let base = (head * self.capacity + t) * self.head_dim;
        &self.v[layer][base..base + self.head_dim]
    }

    pub fn reset(&mut self) {
        self.len = 0;
        for v in &mut self.k {
            v.clear();
        }
        for v in &mut self.v {
            v.clear();
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Bytes reservados actualmente para K y V.
    pub fn bytes(&self) -> usize {
        self.k.iter().map(Vec::len).sum::<usize>() * 4 * 2
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    let mut i = 0;
    while i + 4 <= a.len() {
        acc += a[i] * b[i] + a[i + 1] * b[i + 1] + a[i + 2] * b[i + 2] + a[i + 3] * b[i + 3];
        i += 4;
    }
    while i < a.len() {
        acc += a[i] * b[i];
        i += 1;
    }
    acc
}

fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x.iter() {
        ss += v * v;
    }
    let scale = 1.0 / (ss / n as f32 + eps).sqrt();
    for i in 0..n {
        x[i] = x[i] * scale * w[i];
    }
}

fn softmax_inplace(x: &mut [f32]) {
    let mut max = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    if sum > 0.0 {
        for v in x.iter_mut() {
            *v /= sum;
        }
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Atención multi-cabeza con GQA: cada grupo de `heads / kv_heads` cabezas Q
/// consecutivas comparte una cabeza KV (convención de HF y llama.cpp).
fn attention_heads(
    q: &[f32],
    cache: &KvCache,
    layer: usize,
    pos: usize,
    heads: usize,
    kv_heads: usize,
    hd: usize,
) -> Vec<f32> {
    let mut attn = vec![0.0f32; heads * hd];
    let scale = 1.0 / (hd as f32).sqrt();
    for head in 0..heads {
        let kv_head = head / (heads / kv_heads);
        let qh = &q[head * hd..(head + 1) * hd];
        let mut scores = vec![0.0f32; pos + 1];
        for (t, score) in scores.iter_mut().enumerate() {
            let kh = cache.k_at(layer, kv_head, t);
            *score = dot(qh, kh) * scale;
        }
        softmax_inplace(&mut scores);
        let out = &mut attn[head * hd..(head + 1) * hd];
        for (t, &w) in scores.iter().enumerate() {
            let vh = cache.v_at(layer, kv_head, t);
            for d in 0..hd {
                out[d] += w * vh[d];
            }
        }
    }
    attn
}

fn apply_rope(x: &mut [f32], pos: usize, heads: usize, cfg: &OlmoeConfig) {
    apply_rope_factor(x, pos, heads, cfg, 1.0);
}

/// RoPE con factor de magnitud (YaRN multiplica cos/sin por `attn_factor`).
fn apply_rope_factor(x: &mut [f32], pos: usize, heads: usize, cfg: &OlmoeConfig, factor: f32) {
    let hd = cfg.head_dim;
    for head in 0..heads {
        let base = head * hd;
        for i in 0..hd / 2 {
            let angle = pos as f32 * cfg.inv_freq[i];
            let (sin, cos) = angle.sin_cos();
            let (sin, cos) = (sin * factor, cos * factor);
            let a = x[base + i];
            let b = x[base + i + hd / 2];
            x[base + i] = a * cos - b * sin;
            x[base + i + hd / 2] = b * cos + a * sin;
        }
    }
}

/// Atención de gpt-oss: como `attention_heads`, pero con un logit de
/// sumidero por cabeza en el denominador del softmax y ventana opcional.
fn attention_heads_sinks(
    q: &[f32],
    cache: &KvCache,
    layer: usize,
    pos: usize,
    heads: usize,
    kv_heads: usize,
    hd: usize,
    sinks: &[f32],
    window: Option<usize>,
) -> Vec<f32> {
    let mut attn = vec![0.0f32; heads * hd];
    let scale = 1.0 / (hd as f32).sqrt();
    let start = match window {
        Some(w) if w > 0 && pos + 1 > w => pos + 1 - w,
        _ => 0,
    };
    for head in 0..heads {
        let kv_head = head / (heads / kv_heads);
        let qh = &q[head * hd..(head + 1) * hd];
        let sink = sinks[head];
        let mut scores = Vec::with_capacity(pos + 1 - start);
        let mut max = sink;
        for t in start..=pos {
            let kh = cache.k_at(layer, kv_head, t);
            let s = dot(qh, kh) * scale;
            if s > max {
                max = s;
            }
            scores.push(s);
        }
        // El sumidero participa en el denominador pero no aporta valores.
        let mut sum = (sink - max).exp();
        for s in scores.iter_mut() {
            *s = (*s - max).exp();
            sum += *s;
        }
        let out = &mut attn[head * hd..(head + 1) * hd];
        if sum > 0.0 {
            for (t, &e) in scores.iter().enumerate() {
                let w = e / sum;
                let vh = cache.v_at(layer, kv_head, start + t);
                for d in 0..hd {
                    out[d] += w * vh[d];
                }
            }
        }
    }
    attn
}

/// Capa `L` de un tensor `blk.L.*`; `None` para embedding, salida, etc.
pub(crate) fn tensor_layer(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let (num, _) = rest.split_once('.')?;
    num.parse::<usize>().ok()
}

/// `true` si la capa se ejecuta con la partición de grupos apagados del estado.
pub(crate) fn state_layer_enabled(layers: usize, state: &TicState, layer: usize) -> bool {
    match &state.layer_groups {
        Some(lg) if lg.groups > 0 => {
            let g = crate::operators::layer_group_of(layer, layers, lg.groups);
            !lg.off.contains(&g)
        }
        _ => true,
    }
}

/// Memoria residente actual del proceso (VmRSS).
pub fn rss_bytes() -> u64 {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(kb) = rest.split_whitespace().next() {
                if let Ok(v) = kb.parse::<u64>() {
                    return v * 1024;
                }
            }
        }
    }
    0
}

pub fn peak_rss_bytes() -> u64 {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            if let Some(kb) = rest.split_whitespace().next() {
                if let Ok(v) = kb.parse::<u64>() {
                    return v * 1024;
                }
            }
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slab(bytes: usize) -> Vec<(usize, usize, usize)> {
        vec![(0, 0, bytes)]
    }

    fn prefetch_entry(
        tensor: &str,
        offset: u64,
        nbytes: u64,
        load_order: u32,
    ) -> crate::reader::SubsEntry {
        crate::reader::SubsEntry {
            tensor: tensor.to_string(),
            index: 0,
            offset,
            nbytes,
            sha256: "0".repeat(64),
            role: "expert".to_string(),
            affinity: "experts".to_string(),
            density: Some("p8_p".to_string()),
            load_order,
            row_start: 0,
            row_count: 0,
        }
    }

    #[test]
    fn prefetch_plan_agrupa_por_capa_respeta_orden_y_presupuesto() {
        let entries = vec![
            prefetch_entry("blk.0.ffn_down_exps.weight", 0, 10, 5),
            prefetch_entry("blk.0.ffn_gate_exps.weight", 10, 10, 2),
            prefetch_entry("blk.1.ffn_down_exps.weight", 20, 15, 9),
            prefetch_entry("blk.1.ffn_up_exps.weight", 35, 15, 7),
            // Un no-experto no entra en el plan.
            crate::reader::SubsEntry {
                tensor: "token_embd.weight".to_string(),
                role: "embedding".to_string(),
                affinity: "embedding".to_string(),
                ..prefetch_entry("token_embd.weight", 50, 100, 0)
            },
        ];
        let plan = PrefetchPlan::with_budget(&entries, 1_000_000);
        assert_eq!(plan.total_expert_bytes(), 50);
        // La suma de presupuestos por capa nunca supera la mitad de expertos.
        assert_eq!(plan.budget_bytes(), 25);

        // Capa 0 en orden de carga (order 2 antes que 5) y sin superar la
        // mitad de la capa (20/2 = 10): entra un slab y se para.
        let (s0, u0) = plan.take_for_layer(0, 25);
        assert_eq!(s0, &[(10, 10)]);
        assert_eq!(u0, 10);
        // Si el primer slab no cabe, se para; no se salta a otro más pequeño.
        let (s_none, u_none) = plan.take_for_layer(0, 5);
        assert!(s_none.is_empty());
        assert_eq!(u_none, 0);
        // Capa 1: la mitad son 15 B; entra el slab de order 7 y no el segundo.
        let (s1, u1) = plan.take_for_layer(1, 25);
        assert_eq!(s1, &[(35, 15)]);
        assert_eq!(u1, 15);

        // MB decimales: 64 MB = 64.000.000 B, no MiB. Cuatro slabs de 40 MB
        // por capa: el presupuesto de 64 MB solo deja entrar uno por capa.
        let mut large = Vec::new();
        for layer in 0..2u64 {
            for slab in 0..4u64 {
                let offset = (layer * 4 + slab) * 40_000_000;
                large.push(prefetch_entry(
                    &format!("blk.{layer}.ffn_gate_exps.weight"),
                    offset,
                    40_000_000,
                    (layer * 4 + slab) as u32,
                ));
            }
        }
        let p64 = PrefetchPlan::from_entries(&large, DEFAULT_PREFETCH_MB);
        assert_eq!(DEFAULT_PREFETCH_MB, 64);
        assert_eq!(p64.budget_bytes(), 64_000_000);
        let (slabs0, used0) = p64.take_for_layer(0, p64.budget_bytes());
        assert_eq!(slabs0, &[(0, 40_000_000)]);
        assert_eq!(used0, 40_000_000);
        // Ninguna capa se precarga completa: como mucho la mitad de su capa.
        for layer in 0..2 {
            let (slabs, used) = p64.take_for_layer(layer, p64.budget_bytes());
            assert!(used <= 160_000_000 / MAX_PREFETCH_FRACTION_DIV);
            assert!(slabs.len() < 4);
        }
    }

    #[test]
    fn expert_cache_is_bounded_and_evicts_lru() {
        // Presupuesto para dos expertos de 10 bytes.
        let mut cache = ExpertCache::new(20);
        assert!(cache.touch((0, 0), slab(10)).is_empty());
        assert!(cache.touch((0, 1), slab(10)).is_empty());
        assert_eq!(cache.bytes, 20);
        // Repetir el primero lo hace MRU: al entrar el tercero se va el (0, 1).
        assert!(cache.touch((0, 0), slab(10)).is_empty());
        let evicted = cache.touch((0, 2), slab(10));
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0], slab(10));
        assert!(cache.is_resident((0, 0)));
        assert!(cache.is_resident((0, 2)));
        assert!(!cache.is_resident((0, 1)));
        assert!(cache.bytes <= 20);
    }

    #[test]
    fn expert_cache_disabled_never_evicts() {
        let mut cache = ExpertCache::new(0);
        assert!(!cache.enabled());
        for e in 0..8 {
            assert!(cache.touch((0, e), slab(10)).is_empty());
        }
        assert_eq!(cache.bytes, 0);
    }

    #[test]
    fn expert_cache_never_evicts_the_requested_expert() {
        // Presupuesto menor que un solo experto: no puede quedar vacío ni
        // desalojar el que se acaba de pedir.
        let mut cache = ExpertCache::new(5);
        assert!(cache.touch((0, 0), slab(10)).is_empty());
        assert!(cache.is_resident((0, 0)));
        assert!(cache.bytes > cache.budget);
    }

    #[test]
    fn softmax_sums_one() {
        let mut v = [1.0, 2.0, 3.0, -1.0];
        softmax_inplace(&mut v);
        let s: f32 = v.iter().sum();
        assert!((s - 1.0).abs() < 1e-5);
        assert!(v[2] > v[1] && v[1] > v[0] && v[0] > v[3]);
    }

    #[test]
    fn rmsnorm_matches_formula() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let w = [1.0f32, 1.0, 1.0, 1.0];
        let mut y = x;
        rmsnorm_inplace(&mut y, &w, 1e-5);
        let ss: f32 = x.iter().map(|v| v * v).sum();
        let scale = 1.0 / (ss / 4.0 + 1e-5).sqrt();
        for i in 0..4 {
            assert!((y[i] - x[i] * scale).abs() < 1e-6);
        }
    }

    #[test]
    fn rope_preserves_norm() {
        let cfg = OlmoeConfig {
            hidden: 8,
            layers: 1,
            heads: 1,
            kv_heads: 1,
            head_dim: 8,
            intermediate: 4,
            experts: 2,
            top_k: 1,
            vocab: 10,
            eps: 1e-5,
            rope_theta: 10000.0,
            context: 16,
            rope_scaling_type: "none".to_string(),
            rope_scaling_factor: 1.0,
            rope_scaling_original_context: 16,
            inv_freq: (0..4)
                .map(|i| 1.0 / 10000f32.powf((2 * i) as f32 / 8.0))
                .collect(),
        };
        let mut x = [0.3f32, -0.7, 1.1, 0.2, 0.5, -0.1, 0.9, -0.4];
        let before: f32 = x.iter().map(|v| v * v).sum();
        apply_rope(&mut x, 7, cfg.heads, &cfg);
        let after: f32 = x.iter().map(|v| v * v).sum();
        assert!((before - after).abs() < 1e-5);
    }

    #[test]
    fn gqa_heads_share_kv_cache() {
        let heads = 4;
        let kv_heads = 2;
        let hd = 2;
        let mut cache = KvCache::new(1, kv_heads, hd, 2);
        // K en cero => softmax uniforme; V identifica la cabeza KV usada.
        let k = vec![0.0f32; kv_heads * hd];
        let v = [1.0f32, 1.0, 2.0, 2.0];
        cache.append(0, &k, &v, 0);

        let q = vec![0.0f32; heads * hd];
        let out = attention_heads(&q, &cache, 0, 0, heads, kv_heads, hd);
        for head in 0..heads {
            let expected = if head / (heads / kv_heads) == 0 {
                1.0
            } else {
                2.0
            };
            for d in 0..hd {
                assert!(
                    (out[head * hd + d] - expected).abs() < 1e-6,
                    "cabeza {head} dimensión {d}: {} != {expected}",
                    out[head * hd + d]
                );
            }
        }
    }
}
