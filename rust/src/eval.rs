//! Evaluación reproducible: perplejidad y QA corto de opción múltiple.
//!
//! La perplejidad se calcula token a token con la misma ruta de inferencia que
//! `chat`. El QA compara la log-verosimilitud media de cada opción.

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::model::{KvCache, OlmoeModel};

#[derive(Debug, Clone, Serialize)]
pub struct PerplexityReport {
    pub model: String,
    pub density: String,
    pub tokens: usize,
    pub nll: f64,
    /// Perplejidad acumulada tras cada trozo de `ctx` tokens.
    #[serde(default)]
    pub chunk_ppl: Vec<f64>,
    /// Posiciones iniciales de cada trozo que no se puntúan (ventana del maestro).
    #[serde(default)]
    pub skipped_first: usize,
    pub perplexity: f64,
    pub text_bytes: usize,
}

/// Distribución top-k de un token candidato, lista para comparar con otro
/// runtime (llama.cpp) sin compartir el muestreador de chat.
#[derive(Debug, Clone, Serialize)]
pub struct TokenProb {
    pub id: u32,
    pub token: String,
    pub logit: f32,
    pub logprob: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct PositionProbs {
    pub position: usize,
    /// Token que realmente ocupa la posición siguiente; `None` en la última
    /// posición del prompt (no hay verdad de referencia).
    pub target: Option<u32>,
    pub top: Vec<TokenProb>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ParityReport {
    pub model: String,
    pub density: String,
    pub prompt_tokens: Vec<u32>,
    pub prompt_text: String,
    pub positions: Vec<PositionProbs>,
    pub continuation: Vec<TokenProb>,
    pub continuation_text: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct QaItem {
    #[serde(default)]
    pub id: Option<String>,
    pub prompt: String,
    pub choices: Vec<String>,
    pub answer: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct QaItemResult {
    pub id: String,
    pub expected: String,
    pub predicted: String,
    pub correct: bool,
    pub scores: Vec<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct QaReport {
    pub model: String,
    pub density: String,
    pub total: usize,
    pub correct: usize,
    pub accuracy: f32,
    pub items: Vec<QaItemResult>,
}

fn log_softmax_at(logits: &[f32], target: usize) -> Result<f64> {
    if target >= logits.len() {
        return Err(Error::new(format!(
            "token objetivo {target} fuera del vocabulario ({})",
            logits.len()
        )));
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits.iter().map(|&v| (v as f64 - max).exp()).sum();
    Ok((logits[target] as f64 - max) - sum.ln())
}

fn new_cache(model: &OlmoeModel, ctx: usize) -> KvCache {
    let cfg = model.config();
    KvCache::new(cfg.layers, cfg.kv_heads, cfg.head_dim, ctx)
}

/// Perplejidad sobre un texto, en trozos de `ctx` tokens sin solape (el primer
/// token de cada trozo no se puntúa), igual que `llama-perplexity`.
pub fn perplexity(model: &mut OlmoeModel, text: &str, ctx: usize) -> Result<PerplexityReport> {
    let tokens = model.tokenizer.encode(text);
    perplexity_tokens(model, &tokens, ctx, text.len())
}

/// Perplejidad sobre una secuencia de ids ya tokenizada. Sirve para comparar
/// con otro tokenizador (llama.cpp) sin que las diferencias de segmentación
/// contaminen la métrica.
pub fn perplexity_tokens(
    model: &mut OlmoeModel,
    tokens: &[u32],
    ctx: usize,
    text_bytes: usize,
) -> Result<PerplexityReport> {
    perplexity_tokens_window(model, tokens, ctx, 0, text_bytes)
}

/// Perplejidad puntuando solo las posiciones `>= skip_first` de cada trozo.
///
/// `llama-perplexity` (b12900 y posteriores) usa `skip_first = ctx / 2` para
/// no puntuar el arranque en frío de cada trozo; sin ese ajuste las cifras no
/// son comparables.
pub fn perplexity_tokens_window(
    model: &mut OlmoeModel,
    tokens: &[u32],
    ctx: usize,
    skip_first: usize,
    text_bytes: usize,
) -> Result<PerplexityReport> {
    if ctx < 2 {
        return Err(Error::new("ctx debe ser al menos 2 para la perplejidad"));
    }
    let tokens = tokens.to_vec();
    if tokens.len() < 2 {
        return Err(Error::new(
            "el texto de evaluación necesita al menos dos tokens",
        ));
    }
    let mut nll = 0.0f64;
    let mut predicted = 0usize;
    let mut chunk_ppl = Vec::new();
    let trace = std::env::var("CABRITA_PPL_TRACE").is_ok();
    for chunk in tokens.chunks(ctx) {
        if chunk.len() < 2 {
            continue;
        }
        let n_scored = chunk.len() - 1 - skip_first.min(chunk.len() - 1);
        if n_scored == 0 {
            continue;
        }
        let mut cache = new_cache(model, ctx);
        for i in 0..chunk.len() - 1 {
            let logits = model.forward_token(chunk[i], &mut cache)?;
            if i < skip_first {
                continue;
            }
            let lp = log_softmax_at(&logits, chunk[i + 1] as usize)?;
            if trace {
                eprintln!("ppl token pos={i} target={} logprob={lp:.4}", chunk[i + 1]);
            }
            nll -= lp;
        }
        predicted += n_scored;
        chunk_ppl.push((nll / predicted as f64).exp());
    }
    if predicted == 0 {
        return Err(Error::new("no hay tokens evaluables en el texto"));
    }
    Ok(PerplexityReport {
        model: model.ukj.model_id().to_string(),
        density: model.density().to_string(),
        tokens: predicted,
        nll,
        chunk_ppl,
        skipped_first: skip_first,
        perplexity: (nll / predicted as f64).exp(),
        text_bytes,
    })
}

/// Top-k (id, logit y log-probabilidad) para cada posición de `text`.
///
/// Consume el texto token a token: la posición `p` es la distribución que
/// predice el token que ocupa `p + 1`, de modo que `positions[p].target` es
/// `tokens[p + 1]`. Con `max_positions` se evalúan solo las últimas.
pub fn token_probs(
    model: &mut OlmoeModel,
    text: &str,
    ctx: usize,
    top_k: usize,
    max_positions: Option<usize>,
) -> Result<ParityReport> {
    let tokens = model.tokenizer.encode(text);
    token_probs_tokens(model, tokens, ctx, top_k, max_positions, text)
}

/// Igual que `token_probs`, pero con los ids ya tokenizados por el maestro.
///
/// Permite comparar distribuciones a cualquier profundidad sin que la
/// detokenización (que no siempre es reversible) contamine la secuencia.
pub fn token_probs_tokens(
    model: &mut OlmoeModel,
    tokens: Vec<u32>,
    ctx: usize,
    top_k: usize,
    max_positions: Option<usize>,
    text: &str,
) -> Result<ParityReport> {
    if tokens.len() < 2 {
        return Err(Error::new("el texto necesita al menos dos tokens"));
    }
    if tokens.len() > ctx {
        return Err(Error::new(format!(
            "el texto tiene {} tokens y no cabe en ctx={ctx}",
            tokens.len()
        )));
    }
    let scored = tokens.len();
    let first = match max_positions {
        Some(n) if n < scored => scored - n,
        _ => 0,
    };
    let mut cache = new_cache(model, ctx);
    let mut positions = Vec::with_capacity(scored - first);
    for i in 0..scored {
        let logits = model.forward_token(tokens[i], &mut cache)?;
        if i >= first {
            positions.push(PositionProbs {
                position: i,
                target: tokens.get(i + 1).copied(),
                top: top_k_of(model, &logits, top_k),
            });
        }
    }
    Ok(ParityReport {
        model: model.ukj.model_id().to_string(),
        density: model.density().to_string(),
        prompt_tokens: tokens.clone(),
        prompt_text: if text.is_empty() {
            model.tokenizer.decode(&tokens)
        } else {
            text.to_string()
        },
        positions,
        continuation: Vec::new(),
        continuation_text: String::new(),
    })
}

/// Genera `n` tokens por argmax desde `text` y devuelve su distribución.
pub fn greedy(
    model: &mut OlmoeModel,
    text: &str,
    ctx: usize,
    top_k: usize,
    n: usize,
) -> Result<ParityReport> {
    let tokens = model.tokenizer.encode(text);
    if tokens.is_empty() {
        return Err(Error::new("el texto no produce tokens"));
    }
    if tokens.len() + n > ctx {
        return Err(Error::new(format!(
            "el texto ({}) y {n} tokens generados no caben en ctx={ctx}",
            tokens.len()
        )));
    }
    let mut cache = new_cache(model, ctx);
    let mut sequence = tokens.clone();
    let mut continuation = Vec::with_capacity(n);
    let logits = model.forward_tokens(&tokens, &mut cache)?;
    let mut logits = logits;
    for _ in 0..n {
        let top = top_k_of(model, &logits, top_k);
        let next = top[0].id;
        sequence.push(next);
        continuation.push(top[0].clone());
        if next == model.tokenizer.eos() {
            break;
        }
        logits = model.forward_token(next, &mut cache)?;
    }
    Ok(ParityReport {
        model: model.ukj.model_id().to_string(),
        density: model.density().to_string(),
        prompt_tokens: tokens,
        prompt_text: model
            .tokenizer
            .decode(&sequence[..sequence.len() - continuation.len()]),
        positions: Vec::new(),
        continuation,
        continuation_text: model.tokenizer.decode(&sequence),
    })
}

fn top_k_of(model: &OlmoeModel, logits: &[f32], k: usize) -> Vec<TokenProb> {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    order.truncate(k.max(1).min(order.len()));
    let max = logits[order[0]] as f64;
    let sum: f64 = logits.iter().map(|&v| (v as f64 - max).exp()).sum();
    let lse = max + sum.ln();
    order
        .into_iter()
        .map(|id| TokenProb {
            id: id as u32,
            token: model.tokenizer.decode(&[id as u32]),
            logit: logits[id],
            logprob: (logits[id] as f64 - lse) as f32,
        })
        .collect()
}

fn continuation_score(
    model: &mut OlmoeModel,
    prompt: &str,
    choice: &str,
    ctx: usize,
) -> Result<f32> {
    let prompt_tokens = model.tokenizer.encode(prompt);
    let full = model.tokenizer.encode(&format!("{prompt} {choice}"));
    if full.len() <= prompt_tokens.len() || !full.starts_with(&prompt_tokens) {
        return Err(Error::new(format!(
            "la opción '{choice}' no continúa el prompt de forma tokenizable"
        )));
    }
    if full.len() > ctx {
        return Err(Error::new(format!(
            "la opción '{choice}' no cabe en ctx={ctx} ({} tokens)",
            full.len()
        )));
    }
    let mut cache = new_cache(model, ctx);
    let mut nll = 0.0f64;
    let mut count = 0usize;
    for i in 0..full.len() - 1 {
        let logits = model.forward_token(full[i], &mut cache)?;
        if i + 1 >= prompt_tokens.len() {
            nll -= log_softmax_at(&logits, full[i + 1] as usize)?;
            count += 1;
        }
    }
    if count == 0 {
        return Err(Error::new("la opción no aporta tokens evaluables"));
    }
    Ok((-(nll / count as f64)) as f32)
}

/// QA de opción múltiple por log-verosimilitud media de cada opción.
pub fn qa(model: &mut OlmoeModel, items: &[QaItem], ctx: usize) -> Result<QaReport> {
    if items.is_empty() {
        return Err(Error::new("el archivo de QA no contiene preguntas"));
    }
    let mut results = Vec::with_capacity(items.len());
    let mut correct = 0usize;
    for item in items {
        if item.choices.len() < 2 {
            return Err(Error::new(format!(
                "la pregunta {:?} necesita al menos dos opciones",
                item.id
            )));
        }
        let mut scores = Vec::with_capacity(item.choices.len());
        for choice in &item.choices {
            scores.push(continuation_score(model, &item.prompt, choice, ctx)?);
        }
        let best = scores
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let predicted = item.choices[best].clone();
        let is_correct = predicted == item.answer;
        if is_correct {
            correct += 1;
        }
        results.push(QaItemResult {
            id: item
                .id
                .clone()
                .unwrap_or_else(|| format!("q{}", results.len() + 1)),
            expected: item.answer.clone(),
            predicted,
            correct: is_correct,
            scores,
        });
    }
    Ok(QaReport {
        model: model.ukj.model_id().to_string(),
        density: model.density().to_string(),
        total: items.len(),
        correct,
        accuracy: correct as f32 / items.len() as f32,
        items: results,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_softmax_is_negative_and_normalized() {
        let logits = [0.0f32, 1.0, 2.0];
        let mut total = 0.0f64;
        for i in 0..3 {
            let v = log_softmax_at(&logits, i).unwrap();
            assert!(v <= 0.0);
            total += v.exp();
        }
        assert!((total - 1.0).abs() < 1e-6);
    }
}
