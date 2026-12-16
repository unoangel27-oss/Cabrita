//! Manifiesto de arquitectura embebido en la cabecera (F5.1).
//!
//! El manifiesto describe la arquitectura que el contenedor dice alojar y
//! declara cuántos bytes activos por token necesita. El runtime recalcula ese
//! número desde los campos estructurales y rechaza la carga si el contenedor
//! no cumple su propio presupuesto. Los `.ukj` antiguos no traen manifiesto y
//! siguen cargando con presupuesto "desconocido".

use std::collections::BTreeMap;

use serde::Serialize;

use crate::error::{Error, Result};
use crate::format::Architecture;

/// Reparto de los bytes activos por token que el manifiesto implica.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Breakdown {
    pub attention: u64,
    pub experts: u64,
    pub shared: u64,
    pub router: u64,
    pub norms: u64,
    pub output: u64,
    pub embedding: u64,
    pub total: u64,
}

/// Bytes por bloque `(bytes, elementos)` de cada cuantización GGML soportada.
///
/// Tabla única: el desglose, `UKJ-SCHEMA-202` y el espejo JSON de
/// `docs/schema/` leen de aquí ([`known_quants`]), así que añadir una fila
/// sin actualizar el esquema lo caza la prueba `espejo_json_y_validador_*
/// de `schema.rs`.
const QUANT_FRACTIONS: &[(&str, u128, u128)] = &[
    ("F32", 4, 1),
    ("I32", 4, 1),
    ("F16", 2, 1),
    ("BF16", 2, 1),
    ("I16", 2, 1),
    ("I8", 1, 1),
    ("I64", 8, 1),
    ("F64", 8, 1),
    ("Q4_0", 18, 32),
    ("Q4_1", 20, 32),
    ("Q5_0", 22, 32),
    ("Q5_1", 24, 32),
    ("Q8_0", 34, 32),
    ("Q8_1", 36, 32),
    ("Q2_K", 84, 256),
    ("Q3_K", 110, 256),
    ("Q4_K", 144, 256),
    ("Q5_K", 176, 256),
    ("Q6_K", 210, 256),
    ("Q8_K", 292, 256),
    ("MXFP4", 17, 32),
    ("IQ4_NL", 18, 32),
    ("IQ4_XS", 136, 256),
    ("IQ3_S", 110, 256),
    ("Q3_K_S", 110, 256),
    ("IQ3_XXS", 98, 256),
    ("IQ2_XS", 74, 256),
    ("IQ2_S", 82, 256),
    ("IQ2_XXS", 66, 256),
    ("IQ1_S", 50, 256),
    ("IQ1_M", 56, 256),
];

fn quant_fraction(name: &str) -> Option<(u128, u128)> {
    let q = name.trim().to_ascii_uppercase();
    QUANT_FRACTIONS
        .iter()
        .find(|(n, _, _)| *n == q)
        .map(|&(_, num, den)| (num, den))
}

/// `true` si la tabla única `quant_fraction` reconoce la cuantización `name`.
///
/// Expone esa tabla al validador F5.5 para que el código `UKJ-SCHEMA-202`
/// consulte la misma fuente que usa el desglose, sin duplicar la lista.
pub fn is_known_quant(name: &str) -> bool {
    quant_fraction(name).is_some()
}

/// Nombres canónicos de las cuantizaciones que la aritmética de bytes
/// conoce, en orden de tabla. Fuente única para el espejo JSON y los tests.
pub fn known_quants() -> impl Iterator<Item = &'static str> {
    QUANT_FRACTIONS.iter().map(|(n, _, _)| *n)
}

/// Bytes que ocupan `elements` valores con la cuantización `name`, redondeando
/// hacia arriba al bloque completo (como hace el tensor real).
fn bytes_of(quant: &str, elements: u128) -> Result<u64> {
    let (num, den) = quant_fraction(quant).ok_or_else(|| {
        Error::new(format!(
            "cuantización desconocida en el manifiesto: {quant}"
        ))
    })?;
    let blocks = elements.div_ceil(den);
    let bytes = blocks
        .checked_mul(num)
        .ok_or_else(|| Error::new("desbordamiento al calcular bytes del manifiesto"))?;
    Ok(bytes as u64)
}

fn q(map: &BTreeMap<String, String>, key: &str) -> String {
    map.get(key)
        .filter(|s| !s.is_empty())
        .cloned()
        .unwrap_or_else(|| "F32".to_string())
}

/// Calcula el reparto de bytes activos por token desde el manifiesto.
pub fn breakdown(m: &Architecture) -> Result<Breakdown> {
    breakdown_with(m, None, |_| false)
}

/// Desglose efectivo con controles F5.4: `cap_experts` limita el top-k de
/// cada capa con expertos y `off_groups` apaga grupos contiguos de capas
/// (`(grupos, grupos_apagados)`), que dejan de leerse por completo.
pub fn breakdown_controlled(
    m: &Architecture,
    cap_experts: Option<usize>,
    off_groups: Option<(usize, &[usize])>,
) -> Result<Breakdown> {
    breakdown_with(m, cap_experts, |i| match off_groups {
        Some((groups, off)) if groups > 0 => {
            off.contains(&crate::operators::layer_group_of(i, m.layers, groups))
        }
        _ => false,
    })
}

fn breakdown_with<F: Fn(usize) -> bool>(
    m: &Architecture,
    cap_experts: Option<usize>,
    layer_off: F,
) -> Result<Breakdown> {
    if m.layers == 0 {
        return Err(Error::new("el manifiesto declara 0 capas"));
    }
    if m.layer.len() != m.layers {
        return Err(Error::new(format!(
            "manifiesto incoherente: declara {} capas pero detalla {}",
            m.layers,
            m.layer.len()
        )));
    }
    if m.hidden == 0 || m.heads == 0 || m.head_dim == 0 {
        return Err(Error::new(
            "manifiesto incoherente: hidden/heads/head_dim no pueden ser 0",
        ));
    }
    let mut b = Breakdown::default();
    let h = m.hidden as u128;
    let q_dim = (m.heads * m.head_dim) as u128;
    let kv_dim = (m.kv_heads.max(1) * m.head_dim) as u128;
    for (i, layer) in m.layer.iter().enumerate() {
        if layer_off(i) {
            continue;
        }
        let w = layer.width as u128;
        let inter = layer.intermediate as u128;
        let expert_inter = if layer.expert_intermediate == 0 {
            inter
        } else {
            layer.expert_intermediate as u128
        };
        let base_top_k = layer.top_k.max(1) as usize;
        let top_k = cap_experts
            .map(|c| base_top_k.min(c.max(1)))
            .unwrap_or(base_top_k) as u128;
        // Proyecciones de atención: q, k, v y salida.
        b.attention += bytes_of(&q(&layer.quant, "attn_q"), w * q_dim)?;
        b.attention += bytes_of(&q(&layer.quant, "attn_k"), w * kv_dim)?;
        b.attention += bytes_of(&q(&layer.quant, "attn_v"), w * kv_dim)?;
        b.attention += bytes_of(&q(&layer.quant, "attn_o"), q_dim * w)?;
        // Expertos enrutados: gate, up y down, por cada experto activo. En un
        // modelo denso (`experts == 0`) no hay expertos que leer.
        if layer.experts > 0 && layer.top_k > 0 {
            b.experts += bytes_of(&q(&layer.quant, "expert_gate"), w * expert_inter * top_k)?;
            b.experts += bytes_of(&q(&layer.quant, "expert_up"), w * expert_inter * top_k)?;
            b.experts += bytes_of(&q(&layer.quant, "expert_down"), expert_inter * w * top_k)?;
        }
        // Expertos compartidos (si los hay).
        if layer.shared_experts > 0 {
            let n = layer.shared_experts as u128;
            b.shared += bytes_of(&q(&layer.quant, "shared_gate"), w * inter * n)?;
            b.shared += bytes_of(&q(&layer.quant, "shared_up"), w * inter * n)?;
            b.shared += bytes_of(&q(&layer.quant, "shared_down"), inter * w * n)?;
        }
        // Router y normas.
        b.router += bytes_of(&q(&layer.quant, "router"), w * layer.experts.max(1) as u128)?;
        let norm_count = if layer.post_attention_norm { 3 } else { 2 };
        b.norms += (w * 4 * norm_count) as u64;
    }
    b.output = bytes_of(&q(&m.quant_by_role, "output"), (m.vocab as u128) * h)?;
    b.embedding = bytes_of(&q(&m.quant_by_role, "embedding"), h)?;
    b.total = b.attention + b.experts + b.shared + b.router + b.norms + b.output + b.embedding;
    Ok(b)
}

/// Valida el manifiesto y devuelve los bytes activos calculados.
///
/// Rechaza capas incoherentes y un `active_bytes_per_token` declarado que no
/// coincida con el cálculo (tolerancia 1 %, mínimo 1 MiB).
pub fn validate(m: &Architecture) -> Result<u64> {
    let b = breakdown(m)?;
    if m.active_bytes_per_token == 0 {
        return Ok(b.total);
    }
    let tolerance = (m.active_bytes_per_token / 100).max(64);
    if b.total.abs_diff(m.active_bytes_per_token) > tolerance {
        return Err(Error::new(format!(
            "manifiesto incoherente: declara {} bytes activos por token y calcular {} ({:.2} GB); \
             desglose: atención {} · expertos {} · compartidos {} · router {} · normas {} · salida {} · embedding {}",
            m.active_bytes_per_token,
            b.total,
            b.total as f64 / 1e9,
            b.attention,
            b.experts,
            b.shared,
            b.router,
            b.norms,
            b.output,
            b.embedding,
        )));
    }
    Ok(b.total)
}

/// Informe JSON del manifiesto para `inspect`.
pub fn report(m: &Architecture) -> serde_json::Value {
    let computed = breakdown(m);
    match computed {
        Ok(b) => {
            let consistent = {
                let tolerance = (m.active_bytes_per_token / 100).max(64);
                m.active_bytes_per_token == 0
                    || b.total.abs_diff(m.active_bytes_per_token) <= tolerance
            };
            serde_json::json!({
                "present": true,
                "version": m.version,
                "kind": m.kind,
                "hidden": m.hidden,
                "layers": m.layers,
                "heads": m.heads,
                "kv_heads": m.kv_heads,
                "head_dim": m.head_dim,
                "vocab": m.vocab,
                "context": m.context,
                "declared_bytes_per_token": m.active_bytes_per_token,
                "computed_bytes_per_token": b.total,
                "consistent": consistent,
                "breakdown": b,
                "quant_by_role": m.quant_by_role,
            })
        }
        Err(e) => serde_json::json!({
            "present": true,
            "kind": m.kind,
            "layers": m.layers,
            "declared_bytes_per_token": m.active_bytes_per_token,
            "consistent": false,
            "error": e.to_string(),
        }),
    }
}

/// Línea legible para `inspect` sin `--json`.
pub fn summary_line(m: &Architecture) -> String {
    match breakdown(m) {
        Ok(b) => format!(
            "arquitectura: {} · {} dim · {} capas · GQA {}/{}x{} · activos {:.2} GB/token (atención {:.2} · expertos {:.2} · salida {:.2} · resto {:.2})\n",
            if m.kind.is_empty() { "?" } else { &m.kind },
            m.hidden,
            m.layers,
            m.heads,
            m.kv_heads,
            m.head_dim,
            b.total as f64 / 1e9,
            b.attention as f64 / 1e9,
            b.experts as f64 / 1e9,
            b.output as f64 / 1e9,
            (b.shared + b.router + b.norms + b.embedding) as f64 / 1e9,
        ),
        Err(e) => format!("arquitectura: manifiesto inválido ({e})\n"),
    }
}

/// Error de carga cuando el manifiesto declara más bytes que el techo pedido.
pub fn budget_error(m: &Architecture, budget_bytes: u64) -> Result<()> {
    let b = breakdown(m)?;
    if budget_bytes > 0 && b.total > budget_bytes {
        return Err(Error::new(format!(
            "el manifiesto declara {:.2} GB de pesos activos por token y el techo es {:.2} GB: \
             no puede cumplirlo (atención {:.2} · expertos {:.2} · salida {:.2} · resto {:.2} GB)",
            b.total as f64 / 1e9,
            budget_bytes as f64 / 1e9,
            b.attention as f64 / 1e9,
            b.experts as f64 / 1e9,
            b.output as f64 / 1e9,
            (b.shared + b.router + b.norms + b.embedding) as f64 / 1e9,
        )));
    }
    Ok(())
}

/// Error de presupuesto con controles F5.4: mismo estilo y unidades que
/// `budget_error`, pero sobre el desglose efectivo que dejan los tics.
pub fn budget_error_effective(budget_bytes: u64, b: &Breakdown, what: &str) -> Result<()> {
    if budget_bytes > 0 && b.total > budget_bytes {
        return Err(Error::new(format!(
            "no cabe en --ram-budget {} MB: el tic {} deja {:.2} GB de pesos activos por token y el \
             techo es {:.2} GB: no puede cumplirlo (atención {:.2} · expertos {:.2} · salida {:.2} · \
             resto {:.2} GB)",
            budget_bytes / 1_000_000,
            what,
            b.total as f64 / 1e9,
            budget_bytes as f64 / 1e9,
            b.attention as f64 / 1e9,
            b.experts as f64 / 1e9,
            b.output as f64 / 1e9,
            (b.shared + b.router + b.norms + b.embedding) as f64 / 1e9,
        )));
    }
    Ok(())
}

/// Bytes activos por token del manifiesto con controles F5.4.
pub fn active_bytes_controlled(
    m: &Architecture,
    cap_experts: Option<usize>,
    off_groups: Option<(usize, &[usize])>,
) -> Result<u64> {
    Ok(breakdown_controlled(m, cap_experts, off_groups)?.total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::ArchLayer;

    fn gptoss_like(top_k: usize) -> Architecture {
        let mut layer = Vec::new();
        for i in 0..2 {
            let mut quant = BTreeMap::new();
            quant.insert("attn_q".into(), "Q5_0".into());
            quant.insert("attn_k".into(), "Q5_0".into());
            quant.insert("attn_v".into(), "Q5_1".into());
            quant.insert("attn_o".into(), "Q4_K".into());
            quant.insert("expert_gate".into(), "MXFP4".into());
            quant.insert("expert_up".into(), "MXFP4".into());
            quant.insert("expert_down".into(), "MXFP4".into());
            quant.insert("router".into(), "F32".into());
            layer.push(ArchLayer {
                index: i,
                width: 2880,
                attention: if i % 2 == 0 { "sliding" } else { "full" }.into(),
                window: Some(128),
                experts: 32,
                top_k,
                shared_experts: 0,
                intermediate: 2880,
                expert_intermediate: 2880,
                post_attention_norm: true,
                quant,
            });
        }
        let mut roles = BTreeMap::new();
        roles.insert("output".into(), "Q8_0".into());
        roles.insert("embedding".into(), "Q5_0".into());
        Architecture {
            version: 1,
            kind: "moe".into(),
            hidden: 2880,
            layers: 2,
            heads: 64,
            kv_heads: 8,
            head_dim: 64,
            vocab: 201088,
            context: 131072,
            active_bytes_per_token: 0,
            quant_by_role: roles,
            density_by_role: BTreeMap::new(),
            layer,
        }
    }

    #[test]
    fn computes_known_gguf_numbers() {
        let b = breakdown(&gptoss_like(4)).unwrap();
        // 2 capas de las 24 reales, con top-4 y MXFP4.
        assert_eq!(b.attention, 2 * 16_865_280);
        assert_eq!(b.experts, 2 * 52_876_800);
        assert_eq!(b.router, 2 * 368_640);
        assert_eq!(b.output, 615_329_280);
        assert_eq!(b.embedding, 1_980);
    }

    #[test]
    fn declared_ceiling_must_match_calculation() {
        let mut m = gptoss_like(4);
        m.active_bytes_per_token = breakdown(&m).unwrap().total;
        assert!(validate(&m).is_ok());
        m.active_bytes_per_token /= 2;
        let err = validate(&m).unwrap_err().to_string();
        assert!(err.contains("manifiesto incoherente"), "{err}");
    }

    #[test]
    fn layer_count_mismatch_is_rejected() {
        let mut m = gptoss_like(4);
        m.layers = 3;
        assert!(breakdown(&m).is_err());
    }

    #[test]
    fn budget_error_reports_breakdown() {
        let mut m = gptoss_like(4);
        m.active_bytes_per_token = breakdown(&m).unwrap().total;
        let err = budget_error(&m, 1024 * 1024).unwrap_err().to_string();
        assert!(err.contains("techo"), "{err}");
        assert!(err.contains("expertos"), "{err}");
        assert!(budget_error(&m, 65 * 1024 * 1024 * 1024).is_ok());
    }

    #[test]
    fn controlled_breakdown_caps_experts_and_skips_layers() {
        let m = gptoss_like(4);
        let full = breakdown(&m).unwrap();
        let capped = breakdown_controlled(&m, Some(2), None).unwrap();
        assert_eq!(capped.attention, full.attention);
        assert_eq!(capped.experts, full.experts / 2);
        assert_eq!(capped.total, full.total - full.experts / 2);

        // Dos grupos de capas: apagar el grupo 0 quita la primera capa.
        let two = breakdown_controlled(&m, Some(2), Some((2, &[0]))).unwrap();
        assert_eq!(two.attention, capped.attention / 2);
        assert_eq!(two.experts, capped.experts / 2);
        // La salida y el embedding no dependen de las capas.
        assert_eq!(two.output, full.output);
        assert_eq!(two.embedding, full.embedding);
        // Apagar todas las capas deja solo salida + embedding.
        let none = breakdown_controlled(&m, None, Some((1, &[0]))).unwrap();
        assert_eq!(none.total, full.output + full.embedding);

        // El error de presupuesto efectivo usa el mismo estilo que F5.1.
        let err = budget_error_effective(1_000_000, &full, "limitar expertos a 4 por capa")
            .unwrap_err()
            .to_string();
        assert!(err.contains("no cabe en --ram-budget 1 MB"), "{err}");
        assert!(
            err.contains("el tic limitar expertos a 4 por capa deja"),
            "{err}"
        );
        assert!(budget_error_effective(1_000_000_000_000, &none, "x").is_ok());
    }
}
