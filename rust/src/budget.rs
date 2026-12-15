//! Contabilidad de bytes por tensor y por token, y presupuesto duro de RAM
//! (F4.1).
//!
//! El objetivo es no confundir el RSS del proceso con la RAM real: las páginas
//! de un `mmap` de fichero cuentan a la vez en el RSS y en `Cached`. Este módulo
//! separa lo que el motor mantiene residente (caché de expertos, KV,
//! activaciones) de lo que el kernel cachea de forma oportunista, y permite
//! rechazar una configuración que no quepa en `--ram-budget`.

use serde::Serialize;

use crate::error::{Error, Result};
use crate::model::{OlmoeConfig, OlmoeModel};

/// MB decimal (1 GB = 1000 MB), la regla de unidades del proyecto. Dividir por
/// 1024² hacía que `--ram-budget 2048` fuera en realidad 2.147483648 bytes y
/// el techo se mostrara como "2,15 GB" en vez de 2,05 GB.
pub const MB: u64 = 1_000_000;
/// Coste fijo aproximado del binario, tokenizador y estructuras del motor.
pub const BASE_OVERHEAD: u64 = 64 * MB;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum TensorGroup {
    Experts,
    Attention,
    Output,
    Shared,
}

impl TensorGroup {
    pub fn label(self) -> &'static str {
        match self {
            TensorGroup::Experts => "expertos",
            TensorGroup::Attention => "atención",
            TensorGroup::Output => "salida",
            TensorGroup::Shared => "compartido",
        }
    }
}

/// Clasifica un tensor por su papel en el coste por token.
pub fn classify(name: &str) -> TensorGroup {
    if name.contains("_exps.") {
        TensorGroup::Experts
    } else if name == "output.weight" {
        TensorGroup::Output
    } else if name.contains("attn_") {
        TensorGroup::Attention
    } else {
        TensorGroup::Shared
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TensorLine {
    pub name: String,
    pub group: &'static str,
    pub bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct GroupLine {
    pub group: &'static str,
    pub bytes: u64,
    pub per_token: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct PerToken {
    /// Pesos de expertos leídos por token (top-k de `experts` por capa).
    pub experts: u64,
    /// Proyecciones de atención (q, k, v, output) leídas por token.
    pub attention: u64,
    /// `output.weight` leído por token.
    pub output: u64,
    /// Router, norma y una fila del embedding.
    pub shared: u64,
    /// K/V leídos en atención en el peor caso (`ctx` posiciones).
    pub kv_read: u64,
    /// Buffers f32 de activaciones (decode + un lote de `ctx` tokens).
    pub activations: u64,
    /// Suma de pesos por token: es el "2,29 GB" que cita la documentación.
    pub weights_total: u64,
    /// Todo lo anterior (pesos + KV + activaciones).
    pub total: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct BudgetPlan {
    pub budget_bytes: u64,
    pub file_bytes: u64,
    pub expert_cache_bytes: u64,
    pub kv_bytes: u64,
    pub activation_bytes: u64,
    pub base_bytes: u64,
    /// Páginas que el motor mantiene residentes (caché de expertos + KV +
    /// activaciones + base). Es lo no expulsable: si no cabe, se rechaza.
    pub resident_bytes: u64,
    /// Techo que queda para page cache del archivo dentro del presupuesto.
    pub page_cache_allowance: u64,
    /// Bytes del archivo que caben en esa page cache.
    pub file_cached_bytes: u64,
    /// Bytes del archivo que, en una pasada completa, habría que leer de disco
    /// (no caben en el techo). `>0` significa thrash potencial en frío.
    pub file_streamed_bytes: u64,
    /// `true` si el residente cabe en el presupuesto.
    pub fits: bool,
    /// Cuánto falta cuando no cabe.
    pub shortfall_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct BudgetReport {
    pub model: String,
    pub density: String,
    pub file_bytes: u64,
    pub tensor_total: u64,
    pub ctx: usize,
    pub groups: Vec<GroupLine>,
    pub per_token: PerToken,
    pub tensors: Vec<TensorLine>,
    pub plan: Option<BudgetPlan>,
    /// `Cached` de `/proc/meminfo` en el momento del informe.
    pub cached_bytes: u64,
    pub available_bytes: u64,
    /// Manifiesto de arquitectura (F5.1), si el contenedor lo trae.
    pub architecture: Option<serde_json::Value>,
}

/// Lee `Cached:` de `/proc/meminfo` (RAM real ocupada por page cache).
pub fn meminfo_cached_bytes() -> u64 {
    meminfo_field("Cached:")
}

/// Lee `MemAvailable:` de `/proc/meminfo`.
pub fn meminfo_available_bytes() -> u64 {
    meminfo_field("MemAvailable:")
}

fn meminfo_field(name: &str) -> u64 {
    let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
        return 0;
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(name) {
            if let Some(kb) = rest.split_whitespace().next() {
                if let Ok(v) = kb.parse::<u64>() {
                    return v * 1024;
                }
            }
        }
    }
    0
}

/// Buffers f32 de activaciones: pico de decode más un lote de `ctx` tokens.
fn activation_bytes(cfg: &OlmoeConfig, ctx: usize) -> u64 {
    let h = cfg.hidden as u64;
    let inter = cfg.intermediate as u64;
    let q = (cfg.heads * cfg.head_dim) as u64;
    let kv = (cfg.kv_heads * cfg.head_dim) as u64;
    let decode = 4 * h + h + h + q + 2 * kv + q + 3 * inter + cfg.experts as u64;
    let prefill = (ctx as u64).saturating_mul(6 * h + 5 * inter);
    4 * (decode + prefill)
}

/// K/V residentes para `ctx` posiciones.
fn kv_bytes(cfg: &OlmoeConfig, ctx: usize) -> u64 {
    let per_pos = (cfg.kv_heads * cfg.head_dim * 2 * 4) as u64;
    (cfg.layers as u64) * (ctx as u64) * per_pos
}

/// Reparte el techo entre residente (no expulsable) y page cache del archivo.
/// Devuelve `(fits, allowance, cached, streamed, shortfall)`.
fn split_budget(budget: u64, resident: u64, file_bytes: u64) -> (bool, u64, u64, u64, u64) {
    if budget == 0 {
        return (true, file_bytes, file_bytes, 0, 0);
    }
    if resident > budget {
        return (false, 0, 0, file_bytes, resident - budget);
    }
    let allowance = budget - resident;
    let cached = file_bytes.min(allowance);
    (true, allowance, cached, file_bytes - cached, 0)
}

pub fn plan(
    cfg: &OlmoeConfig,
    file_bytes: u64,
    ctx: usize,
    expert_cache_mb: usize,
    ram_budget_mb: usize,
) -> BudgetPlan {
    let expert_cache = expert_cache_mb as u64 * MB;
    let kv = kv_bytes(cfg, ctx);
    let activation = activation_bytes(cfg, ctx);
    let resident = expert_cache + kv + activation + BASE_OVERHEAD;
    let budget = ram_budget_mb as u64 * MB;
    let (fits, allowance, cached, streamed, shortfall) = split_budget(budget, resident, file_bytes);
    BudgetPlan {
        budget_bytes: budget,
        file_bytes,
        expert_cache_bytes: expert_cache,
        kv_bytes: kv,
        activation_bytes: activation,
        base_bytes: BASE_OVERHEAD,
        resident_bytes: resident,
        page_cache_allowance: allowance,
        file_cached_bytes: cached,
        file_streamed_bytes: streamed,
        fits,
        shortfall_bytes: shortfall,
    }
}

/// Rechaza en carga una configuración que no quepa en `--ram-budget`.
pub fn enforce(
    cfg: &OlmoeConfig,
    file_bytes: u64,
    ctx: usize,
    expert_cache_mb: usize,
    ram_budget_mb: usize,
    manifest: Option<&crate::format::Architecture>,
) -> Result<BudgetPlan> {
    // F5.1: si el contenedor declara bytes activos por token por encima del
    // techo, la configuración no puede cumplir el presupuesto y se rechaza.
    if let (Some(m), true) = (manifest, ram_budget_mb > 0) {
        crate::arch::budget_error(m, ram_budget_mb as u64 * MB)?;
    }
    let plan = plan(cfg, file_bytes, ctx, expert_cache_mb, ram_budget_mb);
    if !plan.fits {
        return Err(Error::new(format!(
            "no cabe en --ram-budget {} MB: faltan {} MB (residente planificado {} MB = \
             caché de expertos {} MB + KV {} MB + activaciones {} MB + base {} MB)",
            ram_budget_mb,
            plan.shortfall_bytes.div_ceil(MB),
            plan.resident_bytes.div_ceil(MB),
            plan.expert_cache_bytes / MB,
            plan.kv_bytes.div_ceil(MB),
            plan.activation_bytes.div_ceil(MB),
            plan.base_bytes / MB,
        )));
    }
    Ok(plan)
}

/// Plan de presupuesto con controles F5.4 (tics de arquitectura). Mantiene
/// las unidades decimales de F4.1 (`MB = 1_000_000`). Los expertos congelados
/// se reservan dentro de la caché de expertos; el resto de lo congelado se
/// suma como residente fijo. `working_bytes` es lo que sigue haciendo falta
/// del archivo con las capas encendidas.
#[derive(Debug, Clone, Serialize)]
pub struct TicBudget {
    pub ram_budget_bytes: u64,
    pub resident_bytes: u64,
    pub expert_cache_bytes: u64,
    pub frozen_expert_bytes: u64,
    pub frozen_other_bytes: u64,
    /// Exceso de expertos congelados sobre la caché, más lo congelado no experto.
    pub frozen_extra_bytes: u64,
    pub kv_bytes: u64,
    pub activation_bytes: u64,
    pub base_bytes: u64,
    pub working_bytes: u64,
    pub page_cache_allowance: u64,
    pub working_cached_bytes: u64,
    pub working_streamed_bytes: u64,
    pub fits: bool,
    pub shortfall_bytes: u64,
    pub thrash_bytes: u64,
}

/// Calcula el plan de un estado de controles. Con `ram_budget_mb == 0` no hay
/// techo: `fits = true` y todo el conjunto de trabajo cuenta como cacheado.
pub fn tic_plan(
    cfg: &OlmoeConfig,
    ctx: usize,
    expert_cache_mb: usize,
    ram_budget_mb: usize,
    frozen_expert_bytes: u64,
    frozen_other_bytes: u64,
    working_bytes: u64,
) -> TicBudget {
    let expert_cache = expert_cache_mb as u64 * MB;
    let frozen_extra = frozen_expert_bytes.saturating_sub(expert_cache) + frozen_other_bytes;
    let kv = kv_bytes(cfg, ctx);
    let activation = activation_bytes(cfg, ctx);
    let resident = expert_cache + frozen_extra + kv + activation + BASE_OVERHEAD;
    let budget = ram_budget_mb as u64 * MB;
    let (fits, allowance, cached, streamed, shortfall) =
        split_budget(budget, resident, working_bytes);
    TicBudget {
        ram_budget_bytes: budget,
        resident_bytes: resident,
        expert_cache_bytes: expert_cache,
        frozen_expert_bytes,
        frozen_other_bytes,
        frozen_extra_bytes: frozen_extra,
        kv_bytes: kv,
        activation_bytes: activation,
        base_bytes: BASE_OVERHEAD,
        working_bytes,
        page_cache_allowance: allowance,
        working_cached_bytes: cached,
        working_streamed_bytes: streamed,
        fits,
        shortfall_bytes: shortfall,
        thrash_bytes: streamed,
    }
}

/// Reparte los bytes del plan en MB enteros con redondeo por mayor resto.
/// La suma de las partes coincide siempre con `ceil(total / MB)`, de modo que
/// el desglose que se muestra no se contradice con el total.
fn mb_parts(bytes: [u64; 5]) -> [u64; 5] {
    let total_mb = bytes.iter().sum::<u64>().div_ceil(MB);
    let mut parts = bytes.map(|b| b / MB);
    let mut remaining = total_mb.saturating_sub(parts.iter().sum());
    while remaining > 0 {
        let mut chosen: Option<usize> = None;
        let mut best_rem = 0u64;
        for (i, &b) in bytes.iter().enumerate() {
            let rem = b % MB;
            if rem > best_rem && parts[i] < b.div_ceil(MB) {
                best_rem = rem;
                chosen = Some(i);
            }
        }
        let Some(i) = chosen else { break };
        parts[i] += 1;
        remaining -= 1;
    }
    parts
}

/// Rechazo de un tic que no cabe como residente, con el mismo estilo que
/// `budget::enforce` (MB decimales y desglose aditivo).
pub fn tic_budget_error(what: &str, ram_budget_mb: usize, plan: &TicBudget) -> Error {
    let [cache, frozen, kv, act, base] = mb_parts([
        plan.expert_cache_bytes,
        plan.frozen_extra_bytes,
        plan.kv_bytes,
        plan.activation_bytes,
        plan.base_bytes,
    ]);
    Error::new(format!(
        "no cabe en --ram-budget {ram_budget_mb} MB: faltan {} MB para el tic {what} (residente planificado {} MB = caché de expertos {cache} MB + congelado {frozen} MB + KV {kv} MB + activaciones {act} MB + base {base} MB)",
        plan.shortfall_bytes.div_ceil(MB),
        plan.resident_bytes.div_ceil(MB),
    ))
}

/// Rechazo cuando encender un grupo de capas deja el conjunto de trabajo por
/// encima de la page cache que permite el techo.
pub fn tic_working_error(what: &str, ram_budget_mb: usize, plan: &TicBudget) -> Error {
    let allowance = plan.page_cache_allowance;
    let shortfall = plan.working_bytes.saturating_sub(allowance);
    Error::new(format!(
        "no cabe en --ram-budget {ram_budget_mb} MB: el tic {what} deja {} MB de pesos activos y solo caben {} MB en page cache (faltan {} MB)",
        plan.working_bytes.div_ceil(MB),
        allowance.div_ceil(MB),
        shortfall.div_ceil(MB),
    ))
}

/// Aviso legible cuando la configuración cabe pero parte del archivo no entra
/// en page cache y tendrá que leerse de disco en cada pasada.
pub fn thrash_note(plan: &BudgetPlan) -> Option<String> {
    if plan.file_streamed_bytes == 0 {
        return None;
    }
    Some(format!(
        "el archivo no cabe entero en --ram-budget: {} en page cache, {} desde disco por pasada",
        fmt_bytes(plan.file_cached_bytes),
        fmt_bytes(plan.file_streamed_bytes),
    ))
}

/// Construye el informe tensor a tensor y por token.
pub fn report(
    model: &OlmoeModel,
    ctx: usize,
    expert_cache_mb: usize,
    ram_budget_mb: usize,
) -> BudgetReport {
    let cfg = model.config();
    let mut groups = [
        (TensorGroup::Experts, 0u64),
        (TensorGroup::Attention, 0u64),
        (TensorGroup::Output, 0u64),
        (TensorGroup::Shared, 0u64),
    ];
    let mut tensors: Vec<TensorLine> = model
        .tensor_infos()
        .values()
        .map(|t| {
            let group = classify(&t.name);
            let idx = match group {
                TensorGroup::Experts => 0,
                TensorGroup::Attention => 1,
                TensorGroup::Output => 2,
                TensorGroup::Shared => 3,
            };
            groups[idx].1 += t.nbytes;
            TensorLine {
                name: t.name.clone(),
                group: group.label(),
                bytes: t.nbytes,
            }
        })
        .collect();
    tensors.sort_by(|a, b| b.bytes.cmp(&a.bytes).then(a.name.cmp(&b.name)));

    let experts_total = groups[0].1;
    let attention_total = groups[1].1;
    let output_total = groups[2].1;
    let shared_total = groups[3].1;

    let embedding_row = model
        .tensor_info("token_embd.weight")
        .map(|t| t.nbytes / t.rows.max(1) as u64)
        .unwrap_or(0);
    let router_total: u64 = model
        .tensor_infos()
        .values()
        .filter(|t| t.name.contains("ffn_gate_inp"))
        .map(|t| t.nbytes)
        .sum();
    // Del grupo compartido solo se leen por token el router, las normas y una
    // fila del embedding; el resto de `token_embd` no se recorre entero.
    let shared_per_token = embedding_row
        + router_total
        + shared_total
            .saturating_sub(embedding_row.saturating_mul(cfg.vocab as u64))
            .saturating_sub(router_total);

    let experts_per_token = if cfg.experts > 0 {
        experts_total.saturating_mul(cfg.top_k as u64) / cfg.experts as u64
    } else {
        0
    };
    let weights_total = experts_per_token + attention_total + output_total + shared_per_token;
    let kv_read = kv_bytes(cfg, ctx);
    let activation = activation_bytes(cfg, ctx);
    let per_token = PerToken {
        experts: experts_per_token,
        attention: attention_total,
        output: output_total,
        shared: shared_per_token,
        kv_read,
        activations: activation,
        weights_total,
        total: weights_total + kv_read + activation,
    };

    let group_lines = vec![
        GroupLine {
            group: TensorGroup::Experts.label(),
            bytes: experts_total,
            per_token: experts_per_token,
        },
        GroupLine {
            group: TensorGroup::Attention.label(),
            bytes: attention_total,
            per_token: attention_total,
        },
        GroupLine {
            group: TensorGroup::Output.label(),
            bytes: output_total,
            per_token: output_total,
        },
        GroupLine {
            group: TensorGroup::Shared.label(),
            bytes: shared_total,
            per_token: shared_per_token,
        },
    ];

    let file_bytes = model.payload_len();
    let plan = if ram_budget_mb > 0 {
        Some(plan(cfg, file_bytes, ctx, expert_cache_mb, ram_budget_mb))
    } else {
        None
    };

    BudgetReport {
        model: model.model_id().to_string(),
        density: model.density().to_string(),
        file_bytes,
        tensor_total: groups.iter().map(|g| g.1).sum(),
        ctx,
        groups: group_lines,
        per_token,
        tensors,
        plan,
        cached_bytes: meminfo_cached_bytes(),
        available_bytes: meminfo_available_bytes(),
        architecture: model.manifest().map(crate::arch::report),
    }
}

/// Expulsa de la page cache las partes del modelo (para medir en frío).
pub fn drop_page_cache(model: &OlmoeModel) -> Result<()> {
    model.drop_page_cache()
}

/// Traza opcional (`CABRITA_DEBUG_CACHE=1`) del `Cached` del sistema.
pub fn debug_cache(label: &str) {
    if std::env::var("CABRITA_DEBUG_CACHE").is_err() {
        return;
    }
    eprintln!(
        "[cache] {label}: Cached {} · MemAvailable {}",
        fmt_bytes(meminfo_cached_bytes()),
        fmt_bytes(meminfo_available_bytes())
    );
}

/// Formatea bytes en GB/MB decimales, como la documentación (2,29 GB).
pub fn fmt_bytes(bytes: u64) -> String {
    let gb = bytes as f64 / 1e9;
    if gb >= 1.0 {
        format!("{gb:.2} GB")
    } else {
        format!("{:.1} MB", bytes as f64 / 1e6)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_puts_experts_before_attention() {
        assert_eq!(classify("blk.0.ffn_gate_exps.weight"), TensorGroup::Experts);
        assert_eq!(classify("blk.0.attn_output.weight"), TensorGroup::Attention);
        assert_eq!(classify("output.weight"), TensorGroup::Output);
        assert_eq!(classify("blk.0.attn_norm.weight"), TensorGroup::Attention);
        assert_eq!(classify("token_embd.weight"), TensorGroup::Shared);
    }

    #[test]
    fn budget_without_ceiling_reports_whole_file_cached() {
        let (fits, allowance, cached, streamed, shortfall) = split_budget(0, 500 * MB, 11_000 * MB);
        assert!(fits);
        assert_eq!(allowance, 11_000 * MB);
        assert_eq!(cached, 11_000 * MB);
        assert_eq!(streamed, 0);
        assert_eq!(shortfall, 0);
    }

    #[test]
    fn resident_over_ceiling_is_rejected_with_shortfall() {
        let (fits, _, cached, streamed, shortfall) =
            split_budget(2_000 * MB, 4_400 * MB, 11_000 * MB);
        assert!(!fits);
        assert_eq!(cached, 0);
        assert_eq!(streamed, 11_000 * MB);
        assert_eq!(shortfall, 2_400 * MB);
    }

    #[test]
    fn resident_fitting_leaves_rest_of_file_to_disk() {
        let (fits, allowance, cached, streamed, shortfall) =
            split_budget(2_000 * MB, 200 * MB, 10_000 * MB);
        assert!(fits);
        assert_eq!(allowance, 1_800 * MB);
        assert_eq!(cached, 1_800 * MB);
        assert_eq!(streamed, 8_200 * MB);
        assert_eq!(shortfall, 0);
    }

    #[test]
    fn thrash_note_only_when_file_does_not_fit() {
        let fits_all = BudgetPlan {
            budget_bytes: 0,
            file_bytes: 100,
            expert_cache_bytes: 0,
            kv_bytes: 0,
            activation_bytes: 0,
            base_bytes: 0,
            resident_bytes: 0,
            page_cache_allowance: 100,
            file_cached_bytes: 100,
            file_streamed_bytes: 0,
            fits: true,
            shortfall_bytes: 0,
        };
        assert!(thrash_note(&fits_all).is_none());
        let partial = BudgetPlan {
            file_streamed_bytes: 40,
            file_cached_bytes: 60,
            ..fits_all
        };
        assert!(thrash_note(&partial).is_some());
    }

    #[test]
    fn tic_plan_reserves_frozen_experts_inside_cache() {
        let cfg = OlmoeConfig {
            hidden: 32,
            layers: 2,
            heads: 4,
            kv_heads: 4,
            head_dim: 8,
            intermediate: 64,
            experts: 8,
            top_k: 2,
            vocab: 128,
            eps: 1e-5,
            rope_theta: 10000.0,
            context: 64,
            rope_scaling_type: String::new(),
            rope_scaling_factor: 1.0,
            rope_scaling_original_context: 64,
            inv_freq: Vec::new(),
        };
        // Congelar 1000 MB de expertos con 500 MB de caché exige 500 MB extra.
        let p = tic_plan(&cfg, 64, 500, 2048, 1000 * MB, 10 * MB, 4000 * MB);
        assert_eq!(p.frozen_extra_bytes, 510 * MB);
        assert_eq!(
            p.resident_bytes,
            p.expert_cache_bytes
                + p.frozen_extra_bytes
                + p.kv_bytes
                + p.activation_bytes
                + p.base_bytes
        );
        assert!(p.fits);
        // Con 1000 MB de caché, los expertos congelados caben dentro.
        let q = tic_plan(&cfg, 64, 1000, 2048, 1000 * MB, 10 * MB, 4000 * MB);
        assert_eq!(q.frozen_extra_bytes, 10 * MB);

        // Un congelado enorme no cabe y el error usa MB decimales.
        let r = tic_plan(&cfg, 64, 0, 512, 600 * MB, 0, 100);
        assert!(!r.fits);
        let err = tic_budget_error("congelar subárbol 'experts'", 512, &r).to_string();
        assert!(err.contains("no cabe en --ram-budget 512 MB"), "{err}");
        assert!(err.contains("congelar subárbol 'experts'"), "{err}");
        assert!(err.contains("caché de expertos 0 MB"), "{err}");
        assert!(err.contains("congelado 600 MB"), "{err}");

        // Encender un grupo que no cabe en page cache da el error de conjunto de trabajo.
        let w = tic_plan(&cfg, 64, 256, 1024, 0, 0, 2000 * MB);
        assert!(w.fits);
        let err = tic_working_error("encender grupo de capas 0/2", 1024, &w).to_string();
        assert!(err.contains("no cabe en --ram-budget 1024 MB"), "{err}");
        assert!(err.contains("pesos activos"), "{err}");
    }

    #[test]
    fn tic_budget_breakdown_rounds_to_the_same_total() {
        // Valores reales de `out/olmoe-q2_k-p8_p.ukj` con
        // `--ram-budget 512 --expert-cache-mb 256 --tics-freeze expert`.
        let parts = mb_parts([
            256_000_000,
            2_076_033_024,
            134_217_728,
            35_746_048,
            64_000_000,
        ]);
        assert_eq!(parts, [256, 2076, 134, 36, 64]);
        assert_eq!(parts.iter().sum::<u64>(), 2566);
        let plan = TicBudget {
            ram_budget_bytes: 512 * MB,
            resident_bytes: 2_565_996_800,
            expert_cache_bytes: 256_000_000,
            frozen_expert_bytes: 2_332_033_024,
            frozen_other_bytes: 0,
            frozen_extra_bytes: 2_076_033_024,
            kv_bytes: 134_217_728,
            activation_bytes: 35_746_048,
            base_bytes: 64_000_000,
            working_bytes: 0,
            page_cache_allowance: 0,
            working_cached_bytes: 0,
            working_streamed_bytes: 0,
            fits: false,
            shortfall_bytes: 2_053_996_800,
            thrash_bytes: 0,
        };
        let err = tic_budget_error("congelar subárbol 'expert'", 512, &plan).to_string();
        assert!(
            err.contains("residente planificado 2566 MB = caché de expertos 256 MB + congelado 2076 MB + KV 134 MB + activaciones 36 MB + base 64 MB"),
            "{err}"
        );
    }
}
