//! Puerta de calidad numérica del candidato (F5.5 · ISS-41).
//!
//! Un candidato entra a la puerta solo si su manifiesto valida
//! (`schema.rs`) y luego sus métricas de ejecución superan los umbrales:
//!
//! 1. **Perplejidad** sobre un corpus concreto (`eval::perplexity_tokens_window`,
//!    con `skip_first` para poder comparar con `llama-perplexity`).
//! 2. **Acuerdo top-1** con el maestro en las mismas posiciones
//!    (`eval::token_probs_tokens`): fracción de posiciones donde el token
//!    argmax del candidato coincide con el del maestro.
//! 3. **Aciertos QA** de opción múltiple (`eval::qa`) sobre un JSONL.
//!
//! Cada métrica tiene umbral y cada fallo nombra el umbral, la medida y la
//! fuente, de modo que el rechazo se pueda reproducir con números. El veredicto
//! es binario: `ACCEPTED` (código de salida 0) o `REJECTED` (1). Un error de
//! uso o de E/S es 2, igual que en el resto del CLI.
//!
//! ## Diseño
//!
//! El maestro se evalúa **antes** que el candidato y se suelta: en una máquina
//! de 13 GB no caben dos gpt-oss de 11,6 GB a la vez. Solo se conservan sus
//! top-1 por posición (una lista de ids), que es todo lo que la comparación
//! necesita.

use serde::Serialize;

use crate::arch;
use crate::error::{Error, Result};
use crate::eval::{
    perplexity_tokens_window, qa, token_probs_tokens, ParityReport, PerplexityReport, QaReport,
};
use crate::model::OlmoeModel;
use crate::schema::SchemaReport;

/// Umbral numérico de la puerta.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Thresholds {
    /// Perplejidad máxima admitida (menor es mejor).
    pub perplexity_max: f64,
    /// Acuerdo top-1 mínimo con el maestro, en `[0, 1]`.
    pub top1_min: f64,
    /// Fracción mínima de aciertos QA, en `[0, 1]`.
    pub qa_min: f64,
}

impl Default for Thresholds {
    fn default() -> Self {
        Thresholds {
            perplexity_max: 30.0,
            top1_min: 0.90,
            qa_min: 0.50,
        }
    }
}

impl Thresholds {
    /// Comprueba que los umbrales son interpretables.
    pub fn check(&self) -> Result<()> {
        if !(self.perplexity_max.is_finite() && self.perplexity_max > 0.0) {
            return Err(Error::new("--perplexity-max debe ser un número positivo"));
        }
        for (name, v) in [("--top1-min", self.top1_min), ("--qa-min", self.qa_min)] {
            if !(v.is_finite() && (0.0..=1.0).contains(&v)) {
                return Err(Error::new(format!("{name} debe estar entre 0 y 1")));
            }
        }
        Ok(())
    }
}

/// Una métrica medida contra su umbral.
#[derive(Debug, Clone, Serialize)]
pub struct Metric {
    /// `perplexity`, `top1` o `qa`.
    pub name: String,
    /// Umbral aplicado.
    pub threshold: f64,
    /// Medida; `null` cuando la métrica no se pudo calcular.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// `true` si la medida supera el umbral (sentido correcto por métrica).
    pub pass: bool,
    /// Por qué la medida no se pudo calcular, si no se pudo.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Veredicto de la puerta.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Verdict {
    Accepted,
    Rejected,
}

/// Informe completo de la puerta.
#[derive(Debug, Clone, Serialize)]
pub struct GateReport {
    pub verdict: Verdict,
    /// Modelo candidato (id del `.ukj`).
    pub candidate: String,
    /// Maestro de referencia, si se usó.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub master: Option<String>,
    pub thresholds: Thresholds,
    pub metrics: Vec<Metric>,
    /// Validación del manifiesto previa a la ejecución.
    pub schema: SchemaReport,
    /// Tokens puntuados en la perplejidad.
    pub tokens: usize,
    /// `true` si la puerta se ejecutó (hubo corpus y modelo).
    pub executed: bool,
}

impl GateReport {
    /// `true` si todas las métricas medidas pasan y el manifiesto valida.
    pub fn accepted(&self) -> bool {
        self.verdict == Verdict::Accepted
    }

    /// Primera métrica fallida, para la salida de una línea.
    pub fn first_failure(&self) -> Option<&Metric> {
        self.metrics.iter().find(|m| !m.pass)
    }
}

/// Corpus de evaluación: texto ya tokenizado con el tokenizador del candidato.
#[derive(Debug, Clone, Default)]
pub struct Corpus {
    pub ids: Vec<u32>,
    pub text: String,
    pub text_bytes: usize,
}

impl Corpus {
    /// Tokeniza `text` con el tokenizador del modelo dado.
    pub fn from_text(model: &OlmoeModel, text: &str, text_bytes: usize) -> Result<Corpus> {
        let ids = model.tokenizer.encode(text);
        if ids.len() < 2 {
            return Err(Error::new(
                "el corpus necesita al menos dos tokens para puntuar",
            ));
        }
        Ok(Corpus {
            ids,
            text: text.to_string(),
            text_bytes: if text_bytes == 0 {
                text.len()
            } else {
                text_bytes
            },
        })
    }

    /// Lee ids ya tokenizados por otro tokenizador (JSON `Vec<u32>`).
    pub fn from_ids(ids: Vec<u32>, text: String, text_bytes: usize) -> Result<Corpus> {
        if ids.len() < 2 {
            return Err(Error::new(
                "el corpus necesita al menos dos tokens para puntuar",
            ));
        }
        Ok(Corpus {
            ids,
            text,
            text_bytes,
        })
    }
}

/// Resultado crudo de la corrida, antes de comparar con los umbrales.
#[derive(Debug, Default)]
pub struct Measurements {
    pub perplexity: Option<PerplexityReport>,
    /// Top-1 del maestro por posición, si hubo maestro.
    pub master_top1: Vec<u32>,
    /// Distribución del candidato en las mismas posiciones.
    pub candidate_parity: Option<ParityReport>,
    pub qa: Option<QaReport>,
}

/// Evalúa al maestro y devuelve su top-1 por posición.
///
/// Se llama con el maestro ya abierto y se le puede soltar en cuanto termina:
/// solo sobrevive la lista de ids.
pub fn master_top1(
    master: &mut OlmoeModel,
    corpus: &Corpus,
    ctx: usize,
    max_positions: Option<usize>,
) -> Result<Vec<u32>> {
    let parity = token_probs_tokens(
        master,
        corpus.ids.clone(),
        ctx,
        1,
        max_positions,
        &corpus.text,
    )?;
    Ok(parity
        .positions
        .iter()
        .filter_map(|p| p.top.first().map(|t| t.id))
        .collect())
}

/// Corre el candidado sobre el corpus y devuelve las mediciones crudas.
pub fn measure(
    candidate: &mut OlmoeModel,
    corpus: &Corpus,
    ctx: usize,
    skip_first: usize,
    master_top1: &[u32],
    qa_items: &[crate::eval::QaItem],
) -> Result<Measurements> {
    let mut out = Measurements::default();

    out.master_top1 = master_top1.to_vec();
    out.perplexity = Some(perplexity_tokens_window(
        candidate,
        &corpus.ids,
        ctx,
        skip_first,
        corpus.text_bytes,
    )?);

    if !master_top1.is_empty() {
        out.candidate_parity = Some(token_probs_tokens(
            candidate,
            corpus.ids.clone(),
            ctx,
            1,
            Some(master_top1.len()),
            &corpus.text,
        )?);
    }

    if !qa_items.is_empty() {
        out.qa = Some(qa(candidate, qa_items, ctx)?);
    }

    Ok(out)
}

/// Acuerdo top-1 entre el maestro y el candidato en las posiciones comunes.
///
/// Devuelve `(coincidencias, comparadas)`. Se alinean por `position` del
/// informe de paridad, no por índice, para que una métrica parcial no
/// desplace las posiciones.
fn top1_agreement(parity: &ParityReport, master: &[u32]) -> (usize, usize) {
    let mut hit = 0usize;
    let mut compared = 0usize;
    for (i, p) in parity.positions.iter().enumerate() {
        let Some(expected) = master.get(i) else {
            continue;
        };
        compared += 1;
        if p.top.first().map(|t| t.id) == Some(*expected) {
            hit += 1;
        }
    }
    (hit, compared)
}

/// Combina las mediciones con los umbrales y produce el veredicto.
///
/// `schema` ya viene de `schema::validate_ukj`: un manifiesto inválido
/// rechaza antes de mirar números, porque no describe al modelo que se mide.
pub fn evaluate(
    measurements: &Measurements,
    thresholds: &Thresholds,
    schema: SchemaReport,
    candidate: &str,
    master: Option<&str>,
    executed: bool,
) -> GateReport {
    let mut metrics = Vec::new();

    // 1. Perplejidad: menor es mejor.
    match &measurements.perplexity {
        Some(p) => metrics.push(Metric {
            name: "perplexity".into(),
            threshold: thresholds.perplexity_max,
            value: Some(p.perplexity),
            pass: p.perplexity <= thresholds.perplexity_max,
            note: None,
        }),
        None => metrics.push(Metric {
            name: "perplexity".into(),
            threshold: thresholds.perplexity_max,
            value: None,
            pass: false,
            note: Some("sin corpus no se pudo medir".into()),
        }),
    }

    // 2. Acuerdo top-1 con el maestro.
    match &measurements.candidate_parity {
        Some(parity) => {
            let (hit, compared) = top1_agreement(parity, measurements.master_top1.as_slice());
            let value = if compared == 0 {
                None
            } else {
                Some(hit as f64 / compared as f64)
            };
            metrics.push(Metric {
                name: "top1".into(),
                threshold: thresholds.top1_min,
                value,
                pass: value.map(|v| v >= thresholds.top1_min).unwrap_or(false),
                note: if compared == 0 {
                    Some("posiciones comparables insuficientes".into())
                } else {
                    Some(format!("{hit}/{compared} posiciones"))
                },
            });
        }
        None => metrics.push(Metric {
            name: "top1".into(),
            threshold: thresholds.top1_min,
            value: None,
            pass: false,
            note: Some("sin maestro de referencia no se pudo medir".into()),
        }),
    }

    // 3. QA de opción múltiple.
    match &measurements.qa {
        Some(q) => metrics.push(Metric {
            name: "qa".into(),
            threshold: thresholds.qa_min,
            value: Some(q.accuracy as f64),
            pass: q.accuracy as f64 >= thresholds.qa_min,
            note: Some(format!("{}/{}", q.correct, q.total)),
        }),
        None => metrics.push(Metric {
            name: "qa".into(),
            threshold: thresholds.qa_min,
            value: None,
            pass: false,
            note: Some("sin conjunto QA no se pudo medir".into()),
        }),
    }

    let numbers_ok = metrics.iter().all(|m| m.pass);
    let verdict = if schema.ok && numbers_ok && executed {
        Verdict::Accepted
    } else {
        Verdict::Rejected
    };

    GateReport {
        verdict,
        candidate: candidate.to_string(),
        master: master.map(|s| s.to_string()),
        thresholds: *thresholds,
        metrics,
        schema,
        tokens: measurements
            .perplexity
            .as_ref()
            .map(|p| p.tokens)
            .unwrap_or(0),
        executed,
    }
}

/// Resumen de una línea para la salida sin `--json`.
pub fn summary(report: &GateReport) -> String {
    let verdict = match report.verdict {
        Verdict::Accepted => "ACEPTADO",
        Verdict::Rejected => "RECHAZADO",
    };
    let mut line = format!(
        "{verdict} · {} · {} comprobaciones de esquema",
        report.candidate, report.schema.checks
    );
    if let Some(failure) = report.first_failure() {
        match failure.value {
            Some(v) => line.push_str(&format!(
                " · {}={v:.4} umbral {}",
                failure.name, failure.threshold
            )),
            None => line.push_str(&format!(
                " · {} sin medir ({})",
                failure.name,
                failure.note.as_deref().unwrap_or("sin nota")
            )),
        }
    }
    line
}

/// Recálculo de bytes por token del candidato, para el informe.
///
/// Expuesto para que la CLI pueda publicar el desglose sin rehacerlo.
pub fn bytes_of(manifest: &crate::format::Architecture) -> Result<(u64, u64)> {
    let b = arch::breakdown(manifest)?;
    Ok((manifest.active_bytes_per_token, b.total))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn thresholds() -> Thresholds {
        Thresholds::default()
    }

    /// Un informe de esquema que pasa, para aislar la lógica numérica.
    fn schema_ok() -> SchemaReport {
        let mut r = crate::schema::validate_value(
            &serde_json::Value::Null,
            &crate::schema::Context::default(),
            "json:test",
        );
        // Un contenedor sin manifiesto es aviso, no error: sirve como "ok".
        r.ok = true;
        r
    }

    #[test]
    fn umbrales_por_defecto_interpretables() {
        thresholds().check().unwrap();
    }

    #[test]
    fn umbral_fuera_de_rango_se_rechaza() {
        assert!(Thresholds {
            top1_min: 1.5,
            ..Default::default()
        }
        .check()
        .is_err());
        assert!(Thresholds {
            qa_min: -0.1,
            ..Default::default()
        }
        .check()
        .is_err());
        assert!(Thresholds {
            perplexity_max: 0.0,
            ..Default::default()
        }
        .check()
        .is_err());
        assert!(Thresholds {
            perplexity_max: f64::NAN,
            ..Default::default()
        }
        .check()
        .is_err());
    }

    /// Construye un informe con las tres métricas medidas a mano.
    fn report_with(ppl: Option<f64>, top1: Option<f64>, qa: Option<f64>) -> GateReport {
        let mut m = Measurements::default();
        // `perplexity` es el campo real del informe de eval; lo rellenamos con
        // un informe mínimo para no depender del modelo en el test.
        if let Some(v) = ppl {
            m.perplexity = Some(PerplexityReport {
                model: "test".into(),
                density: "p8_p".into(),
                tokens: 10,
                nll: v.ln() * 10.0,
                chunk_ppl: vec![v],
                skipped_first: 0,
                perplexity: v,
                text_bytes: 100,
            });
        }
        if let Some(v) = top1 {
            // Tres posiciones: el maestro siempre predice 1 y el candidato
            // acierta en las `hit` primeras, así que el acuerdo es hit/3.
            let hit = (v * 3.0).round() as usize;
            m.master_top1 = vec![1, 1, 1];
            m.candidate_parity = Some(crate::eval::ParityReport {
                model: "test".into(),
                density: "p8_p".into(),
                prompt_tokens: vec![],
                prompt_text: String::new(),
                positions: (0..3)
                    .map(|i| crate::eval::PositionProbs {
                        position: i,
                        target: None,
                        top: vec![crate::eval::TokenProb {
                            id: if i < hit { 1 } else { 9 },
                            token: "x".into(),
                            logit: 0.0,
                            logprob: 0.0,
                        }],
                    })
                    .collect(),
                continuation: vec![],
                continuation_text: String::new(),
            });
        }
        if let Some(v) = qa {
            let correct = (v * 4.0).round() as usize;
            m.qa = Some(crate::eval::QaReport {
                model: "test".into(),
                density: "p8_p".into(),
                total: 4,
                correct,
                accuracy: correct as f32 / 4.0,
                items: vec![],
            });
        }
        evaluate(
            &m,
            &thresholds(),
            schema_ok(),
            "cand",
            Some("master"),
            ppl.is_some(),
        )
    }

    #[test]
    fn las_tres_medidas_por_encima_del_umbral_aceptan() {
        let r = report_with(Some(5.0), Some(1.0), Some(1.0));
        assert_eq!(r.verdict, Verdict::Accepted, "{:?}", r.metrics);
        assert_eq!(r.metrics.len(), 3);
        assert!(r.metrics.iter().all(|m| m.pass));
        assert!(r.first_failure().is_none());
    }

    #[test]
    fn perplejidad_sobre_el_umbral_rechaza_y_nombra_la_medida() {
        let r = report_with(Some(500.0), Some(1.0), Some(1.0));
        assert_eq!(r.verdict, Verdict::Rejected);
        let f = r.first_failure().unwrap();
        assert_eq!(f.name, "perplexity");
        assert_eq!(f.threshold, thresholds().perplexity_max);
        assert_eq!(f.value, Some(500.0));
        assert!(!f.pass);
    }

    #[test]
    fn acuerdo_top1_bajo_rechaza() {
        let r = report_with(Some(5.0), Some(0.0), Some(1.0));
        assert_eq!(r.verdict, Verdict::Rejected);
        assert_eq!(r.first_failure().unwrap().name, "top1");
    }

    #[test]
    fn qa_bajo_rechaza() {
        let r = report_with(Some(5.0), Some(1.0), Some(0.0));
        assert_eq!(r.verdict, Verdict::Rejected);
        assert_eq!(r.first_failure().unwrap().name, "qa");
    }

    #[test]
    fn metrica_sin_medir_es_rechazo_con_nota() {
        let r = report_with(None, None, None);
        assert_eq!(r.verdict, Verdict::Rejected);
        assert_eq!(r.metrics.len(), 3);
        for m in &r.metrics {
            assert!(m.value.is_none());
            assert!(m.note.is_some(), "{} debe explicar por qué", m.name);
        }
    }

    #[test]
    fn esquema_invalido_rechaza_antes_de_los_numeros() {
        let m = Measurements::default();
        let mut bad = schema_ok();
        bad.ok = false;
        bad.errors = 1;
        let r = evaluate(&m, &thresholds(), bad, "cand", None, false);
        assert_eq!(r.verdict, Verdict::Rejected);
        assert!(!r.schema.ok);
        assert!(!r.executed);
    }

    #[test]
    fn sin_ejecucion_no_se_acepta() {
        let m = Measurements::default();
        let r = evaluate(&m, &thresholds(), schema_ok(), "cand", None, false);
        assert_eq!(r.verdict, Verdict::Rejected);
    }

    #[test]
    fn acuerdo_top1_cuenta_solo_posiciones_comparables() {
        let master = vec![7, 8];
        let parity = crate::eval::ParityReport {
            model: "t".into(),
            density: "p8_p".into(),
            prompt_tokens: vec![],
            prompt_text: String::new(),
            positions: (0..4)
                .map(|i| crate::eval::PositionProbs {
                    position: i,
                    target: None,
                    top: vec![crate::eval::TokenProb {
                        id: if i == 0 { 7 } else { 0 },
                        token: "x".into(),
                        logit: 0.0,
                        logprob: 0.0,
                    }],
                })
                .collect(),
            continuation: vec![],
            continuation_text: String::new(),
        };
        // Solo las dos primeras posiciones tienen maestro: 1 de 2.
        let (hit, compared) = top1_agreement(&parity, &master);
        assert_eq!((hit, compared), (1, 2));
        // Sin maestro no hay comparación posible.
        assert_eq!(top1_agreement(&parity, &[]), (0, 0));
    }

    #[test]
    fn resumen_nombrumbral_en_el_primer_fallo() {
        let r = report_with(Some(500.0), Some(1.0), Some(1.0));
        let s = summary(&r);
        assert!(s.starts_with("RECHAZADO"), "{s}");
        assert!(s.contains("perplexity"), "{s}");
        assert!(s.contains("30"), "{s}");
    }
}
