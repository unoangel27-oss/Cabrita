//! Perfilado opcional de la apertura del modelo.
//!
//! Se activa con `CABRITA_OPEN_PROFILE=1` y emite una línea JSON por stderr
//! con el reparto del tiempo de [`crate::model::OlmoeModel::open_with_verify`]:
//! lectura de cabecera, hash, parseo JSON, validación, expansión de la
//! cabecera embebida del `.subs` y resto (construcción del modelo y mmap).
//! Sin la variable activa el coste es un `Instant::now()` por fase y no se
//! imprime nada.

use std::cell::RefCell;
use std::time::{Duration, Instant};

use serde::Serialize;

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct OpenProfile {
    /// Lectura de preámbulo/cabecera y comprobación de tamaño del contenedor.
    pub io_ms: f64,
    /// SHA-256 del payload y del trailer (verificación por defecto de chat/serve).
    pub hash_ms: f64,
    /// Parseo JSON de la cabecera (`Header` en `.ukj` o `SubsHeader` en `.subs`).
    pub parse_ms: f64,
    /// Validación estructural de la cabecera y del mapa de ejecución.
    pub validate_ms: f64,
    /// Expansión de `ukj_header` embebido a `Header` con offsets retargeteados.
    pub embedded_ms: f64,
    /// Resto: índice de tensores, tokenizador, mmap y plan de prefetch.
    pub rest_ms: f64,
    pub total_ms: f64,
}

#[derive(Clone, Copy)]
enum Phase {
    Io,
    Hash,
    Parse,
    Validate,
    Embedded,
}

thread_local! {
    static PROFILE: RefCell<OpenProfile> = RefCell::new(OpenProfile::default());
}

pub fn reset() {
    PROFILE.with(|p| *p.borrow_mut() = OpenProfile::default());
}

fn add(phase: Phase, d: Duration) {
    let ms = d.as_secs_f64() * 1000.0;
    PROFILE.with(|p| {
        let mut p = p.borrow_mut();
        match phase {
            Phase::Io => p.io_ms += ms,
            Phase::Hash => p.hash_ms += ms,
            Phase::Parse => p.parse_ms += ms,
            Phase::Validate => p.validate_ms += ms,
            Phase::Embedded => p.embedded_ms += ms,
        }
    });
}

/// Cierra el perfil con el tiempo total medido, calcula el resto y lo emite si
/// `CABRITA_OPEN_PROFILE=1`.
pub fn finish(total: Duration) -> OpenProfile {
    let mut p = PROFILE.with(|p| *p.borrow());
    p.total_ms = total.as_secs_f64() * 1000.0;
    let sum = p.io_ms + p.hash_ms + p.parse_ms + p.validate_ms + p.embedded_ms;
    p.rest_ms = (p.total_ms - sum).max(0.0);
    for v in [
        &mut p.io_ms,
        &mut p.hash_ms,
        &mut p.parse_ms,
        &mut p.validate_ms,
        &mut p.embedded_ms,
        &mut p.rest_ms,
        &mut p.total_ms,
    ] {
        *v = (*v * 1000.0).round() / 1000.0;
    }
    if matches!(std::env::var("CABRITA_OPEN_PROFILE").as_deref(), Ok("1")) {
        if let Ok(json) = serde_json::to_string(&p) {
            eprintln!("CABRITA_OPEN_PROFILE {json}");
        }
    }
    p
}

/// Cronómetro de una fase: suma la duración al soltarlo.
pub struct PhaseTimer {
    phase: Phase,
    started: Instant,
}

impl PhaseTimer {
    pub fn io() -> Self {
        Self {
            phase: Phase::Io,
            started: Instant::now(),
        }
    }
    pub fn hash() -> Self {
        Self {
            phase: Phase::Hash,
            started: Instant::now(),
        }
    }
    pub fn parse() -> Self {
        Self {
            phase: Phase::Parse,
            started: Instant::now(),
        }
    }
    pub fn validate() -> Self {
        Self {
            phase: Phase::Validate,
            started: Instant::now(),
        }
    }
    pub fn embedded() -> Self {
        Self {
            phase: Phase::Embedded,
            started: Instant::now(),
        }
    }
}

impl Drop for PhaseTimer {
    fn drop(&mut self) {
        add(self.phase, self.started.elapsed());
    }
}
