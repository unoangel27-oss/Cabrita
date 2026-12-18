use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use clap::{Args, Parser, Subcommand};

use cabrita::budget;
use cabrita::chat::{ChatSession, GenOptions, TurnMetrics};
use cabrita::eval::{
    greedy, perplexity_tokens_window, qa, token_probs, token_probs_tokens, QaItem,
};
use cabrita::memory;
use cabrita::model::{rss_bytes, OlmoeModel};
use cabrita::operators::{
    read_log, OperatorConfig, OperatorEvent, SessionLog, TicControl, TicReport, TicsTracker,
};
use cabrita::router::{evaluate_holdout, Activation, ActivationPolicy, TinyRouter, WorldTaxonomy};
use cabrita::routes::{build_plan, LoadStats};
use cabrita::server::{serve, ServeOptions};
use cabrita::tools::{
    format_tool_catalog, run_tool_agent, ModelEngine, ToolEvent, ToolRegistry, ToolRun,
    ToolRunConfig,
};
use cabrita::{
    backup_worlds, ensure_subs, extract_subs, format_summary, inspect_report, restore_worlds,
    retrain_worlds, verify_report, verify_subs, UkjFile,
};
use cabrita::{bank, gate, schema};
#[derive(Parser)]
#[command(
    name = "cabrita",
    version,
    about = "Runtime y herramientas del formato UKJ"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Rutas, tensores, operadores, densidades y checksums de un .ukj
    Inspect(InspectArgs),
    /// Valida el contenedor de principio a fin
    Verify(VerifyArgs),
    /// Extrae, verifica o repara el .subs de un modelo
    Subs(SubsArgs),
    /// Chat CPU nativo con streaming y métricas
    Chat(ChatArgs),
    /// Asistente local con herramientas integradas (leer, listar, calcular, inspeccionar)
    Tools(ToolsArgs),
    /// Genera tokens y reporta métricas sin REPL
    Bench(BenchArgs),
    /// Contabilidad de bytes por tensor/token y presupuesto de RAM (F4.1)
    Budget(BudgetArgs),
    /// Latencia de carga y coste del índice por densidad (F5.2)
    Loadbench(LoadBenchArgs),
    /// Activa mundos, construye el plan de rutas y mide la carga perezosa
    Route(RouteArgs),
    /// Respaldos, restauración con rollback y reentrenamiento de mundos
    World(WorldArgs),
    /// Perplejidad y QA corto para benchmarks reproducibles
    Eval(EvalArgs),
    /// Valida el manifiesto de arquitectura con códigos estables (F5.5)
    Schema(SchemaArgs),
    /// Puerta de calidad numérica: esquema + perplejidad + top-1 + QA (F5.5)
    Gate(GateArgs),
    /// Banco de arquitecturas candidatas: construye, mide y compara en una tabla (F5.6)
    Banco(BancoArgs),
    /// Servidor HTTP compatible OpenAI + GUI embebida
    Serve(ServeArgs),
    /// Operadores de Fase 0: tics, stop-subparameter y continue parameter
    Tics(TicsArgs),
    /// Diagnóstico del backend Vulkan
    Vulkan(VulkanArgs),
    /// Top-k por posición y continuación codiciosa, para comparar con llama.cpp
    Parity(ParityArgs),
    /// Tokeniza sin ejecutar el modelo (para comparar segmentaciones)
    Tokenize(TokenizeArgs),
    /// Memoria persistente (.mem) — F2.1 toji
    Memory(MemoryArgs),
}

#[derive(Args)]
struct TokenizeArgs {
    /// Modelo .ukj
    file: PathBuf,
    /// Texto a tokenizar
    #[arg(long, conflicts_with = "text_file")]
    text: Option<String>,
    /// Archivo con el texto a tokenizar
    #[arg(long)]
    text_file: Option<PathBuf>,
    #[arg(long)]
    json: bool,
    #[arg(long)]
    no_verify_payload: bool,
}

#[derive(Args)]
struct ParityArgs {
    /// Modelo .ukj
    file: PathBuf,
    /// Texto exacto que se procesa (sin plantilla de chat)
    #[arg(long, required_unless_present = "ids")]
    text: Option<String>,
    /// JSON con los ids exactos que se procesan (misma tokenización que el maestro)
    #[arg(long, conflicts_with = "text")]
    ids: Option<PathBuf>,
    #[arg(long, default_value_t = 512)]
    ctx: usize,
    /// Tokens candidatos por posición
    #[arg(long, default_value_t = 5)]
    top_k: usize,
    /// Evalúa solo las últimas N posiciones del prompt
    #[arg(long)]
    positions: Option<usize>,
    /// Genera N tokens por argmax (temperatura 0)
    #[arg(long, default_value_t = 0)]
    max_tokens: usize,
    #[arg(long)]
    no_verify_payload: bool,
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct InspectArgs {
    file: PathBuf,
    #[arg(long)]
    json: bool,
    #[arg(long)]
    tensors: bool,
    #[arg(long)]
    deep: bool,
    #[arg(long)]
    subs: bool,
    #[arg(long)]
    subs_dir: Option<PathBuf>,
    /// Muestra el log de operadores de la última sesión
    #[arg(long)]
    log: bool,
    /// Log de operadores concreto (implica --log)
    #[arg(long)]
    log_file: Option<PathBuf>,
}

#[derive(Args)]
struct VerifyArgs {
    file: PathBuf,
    #[arg(long)]
    quick: bool,
    #[arg(long)]
    subs: bool,
    #[arg(long)]
    subs_dir: Option<PathBuf>,
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct SubsArgs {
    #[command(subcommand)]
    command: SubsCommand,
}

/// Flags comunes de los tics de arquitectura y presupuesto (F5.4).
#[derive(Args, Clone, Debug, Default)]
struct TicControlArgs {
    /// Limita los expertos activos por capa (cap del top-k efectivo)
    #[arg(long = "tics-cap-experts")]
    cap_experts: Option<usize>,
    /// Congela un subárbol: id de densities.subtrees o rol/afinidad (repetible o separado por comas)
    #[arg(long = "tics-freeze", value_delimiter = ',')]
    freeze: Vec<String>,
    /// Número de grupos contiguos de capas para los tics de presupuesto
    #[arg(long = "tics-layer-groups")]
    layer_groups: Option<usize>,
    /// Grupos de capas (0..G-1) apagados bajo el presupuesto (repetible o separados por coma)
    #[arg(long = "tics-disable-group", value_delimiter = ',')]
    disable_group: Vec<usize>,
}

impl TicControlArgs {
    fn controls(&self) -> std::result::Result<Vec<TicControl>, String> {
        let mut out = Vec::new();
        if let Some(n) = self.cap_experts {
            out.push(TicControl::CapExperts { per_layer: n });
        }
        for raw in &self.freeze {
            let t = raw.trim();
            if t.is_empty() {
                return Err("--tics-freeze vacío".to_string());
            }
            out.push(TicControl::FreezeSubtree {
                subtree: t.to_string(),
            });
        }
        if !self.disable_group.is_empty() && self.layer_groups.is_none() {
            return Err("--tics-disable-group necesita --tics-layer-groups".to_string());
        }
        if let Some(g) = self.layer_groups {
            let mut offs = self.disable_group.clone();
            offs.sort_unstable();
            offs.dedup();
            for group in offs {
                if group >= g {
                    return Err(format!(
                        "--tics-disable-group {group} fuera de 0..{}",
                        g.saturating_sub(1)
                    ));
                }
                out.push(TicControl::LayerGroup {
                    groups: g,
                    group,
                    on: false,
                });
            }
        }
        Ok(out)
    }
}

fn apply_tic_controls(
    model: &OlmoeModel,
    controls: &[TicControl],
    ctx: usize,
    expert_cache_mb: usize,
    ram_budget_mb: usize,
) -> cabrita::error::Result<Vec<TicReport>> {
    let mut reports = Vec::new();
    for control in controls {
        reports.push(model.apply_tic(control.clone(), ctx, expert_cache_mb, ram_budget_mb)?);
    }
    Ok(reports)
}

fn is_budget_error(err: &cabrita::error::Error) -> bool {
    err.to_string().contains("no cabe en --ram-budget")
}

#[derive(Args)]
struct ChatArgs {
    /// Modelo .ukj
    file: PathBuf,
    /// Una sola petición; sin este flag arranca el REPL
    #[arg(long)]
    prompt: Option<String>,
    /// System prompt inyectable
    #[arg(long)]
    system: Option<String>,
    /// Archivo .mem para persistir estado entre turnos (por defecto ~/.cabrita/memory.mem)
    #[arg(long)]
    memory: Option<PathBuf>,
    /// Desactiva la memoria persistente para esta sesión
    #[arg(long)]
    no_memory: bool,
    #[arg(long, default_value_t = 128)]
    max_tokens: usize,
    #[arg(long, default_value_t = 0.7)]
    temperature: f32,
    #[arg(long, default_value_t = 40)]
    top_k: usize,
    #[arg(long, default_value_t = 0.9)]
    top_p: f32,
    #[arg(long, default_value_t = 1.1)]
    repetition_penalty: f32,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long, default_value_t = 1024)]
    ctx: usize,
    /// Caché LRU de expertos residentes (MB; 0 = streaming con MADV_DONTNEED)
    #[arg(long, default_value_t = 3072)]
    expert_cache_mb: usize,
    /// Techo duro de RAM (MB). Si la configuración no cabe, se rechaza al cargar.
    #[arg(long = "ram-budget", default_value_t = 0)]
    ram_budget_mb: usize,
    /// Expulsa el .ukj de la page cache antes del primer turno
    #[arg(long)]
    drop_page_cache: bool,
    /// Salida JSON (respuesta + métricas)
    #[arg(long)]
    json: bool,
    #[arg(long)]
    no_stream: bool,
    #[arg(long)]
    no_metrics: bool,
    /// Taxonomía de mundos para restringir los expertos del MoE. Si se omite,
    /// se busca worlds/<arquitectura>.json (p. ej. worlds/olmoe.json) en el
    /// directorio actual o sus padres.
    #[arg(long)]
    worlds: Option<PathBuf>,
    /// Mundo(s) cuyos expertos se permiten (repetible)
    #[arg(long = "world")]
    world: Vec<String>,
    /// Diagnóstico: permite los 64 expertos con la ruta enmascarada
    #[arg(long)]
    mask_all: bool,
    /// Desactiva la renormalización de pesos MoE con máscara
    #[arg(long)]
    no_renorm: bool,
    /// Omite la verificación SHA-256 del payload y del trailer al abrir
    #[arg(long)]
    no_verify_payload: bool,
    /// Activa los tics y el operador stop-subparameter
    #[arg(long)]
    tics: bool,
    /// Nivel normal de tics (activaciones/s)
    #[arg(long, default_value_t = 2.0)]
    tics_normal: f32,
    /// Nivel anómalo de tics (activaciones/s)
    #[arg(long, default_value_t = 20.0)]
    tics_anomalous: f32,
    /// Escribe el log de operadores en ~/.cabrita/logs
    #[arg(long)]
    log: bool,
    /// Ruta concreta del log de operadores (implica --log)
    #[arg(long)]
    log_file: Option<PathBuf>,
    /// Backend de inferencia
    #[arg(long, default_value = "cpu", value_parser = ["cpu", "vulkan"])]
    backend: String,
    /// Presupuesto de caché de pesos en Vulkan (MB)
    #[arg(long, default_value_t = 4096)]
    vulkan_cache_mb: u64,
    /// Tics de arquitectura y presupuesto (F5.4)
    #[command(flatten)]
    tic_controls: TicControlArgs,
}

#[derive(Args)]
struct ToolsArgs {
    /// Modelo .ukj o .subs (opcional con --list-tools)
    file: Option<PathBuf>,
    /// Petición del usuario; sin este flag arranca un REPL
    #[arg(long)]
    prompt: Option<String>,
    /// Muestra el catálogo de herramientas integradas y sale
    #[arg(long)]
    list_tools: bool,
    /// System prompt adicional (opcional)
    #[arg(long)]
    system: Option<String>,
    /// Turnos máximos modelo → herramienta → modelo
    #[arg(long, default_value_t = 4)]
    max_turns: usize,
    /// Tokens máximos por turno del modelo
    #[arg(long, default_value_t = 384)]
    max_tokens: usize,
    /// Temperatura de muestreo (0 = determinista)
    #[arg(long, default_value_t = 0.0)]
    temperature: f32,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long, default_value_t = 1024)]
    ctx: usize,
    /// Caché LRU de expertos residentes (MB; 0 = streaming con MADV_DONTNEED)
    #[arg(long, default_value_t = 3072)]
    expert_cache_mb: usize,
    /// Omite la verificación SHA-256 del payload y del trailer al abrir
    #[arg(long)]
    no_verify_payload: bool,
    /// Salida JSON (respuesta, eventos y métricas)
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct BenchArgs {
    /// Modelo .ukj
    file: PathBuf,
    #[arg(
        long,
        default_value = "Explain what a transformer is in one paragraph."
    )]
    prompt: String,
    #[arg(long, default_value_t = 32)]
    tokens: usize,
    #[arg(long, default_value_t = 1024)]
    ctx: usize,
    #[arg(long)]
    json: bool,
    /// Backend de inferencia
    #[arg(long, default_value = "cpu", value_parser = ["cpu", "vulkan"])]
    backend: String,
    /// Presupuesto de caché de pesos en Vulkan (MB)
    #[arg(long, default_value_t = 4096)]
    vulkan_cache_mb: u64,
    /// Caché LRU de expertos residentes (MB; 0 = streaming con MADV_DONTNEED)
    #[arg(long, default_value_t = 3072)]
    expert_cache_mb: usize,
    /// Techo duro de RAM (MB). Si la configuración no cabe, se rechaza al cargar.
    #[arg(long = "ram-budget", default_value_t = 0)]
    ram_budget_mb: usize,
    /// Expulsa el .ukj de la page cache antes de medir (techo real en frío)
    #[arg(long)]
    drop_page_cache: bool,
    /// Tics de arquitectura y presupuesto (F5.4)
    #[command(flatten)]
    tic_controls: TicControlArgs,
}

#[derive(Args)]
struct LoadBenchArgs {
    /// Modelos .ukj a medir
    #[arg(required = true)]
    files: Vec<PathBuf>,
    /// Repeticiones por archivo (se informa la mediana)
    #[arg(long, default_value_t = 5)]
    repeat: usize,
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct BudgetArgs {
    /// Modelo .ukj
    file: PathBuf,
    #[arg(long, default_value_t = 512)]
    ctx: usize,
    /// Caché LRU de expertos residentes (MB) que se supone activa
    #[arg(long, default_value_t = 3072)]
    expert_cache_mb: usize,
    /// Techo duro de RAM (MB) que se comprueba
    #[arg(long = "ram-budget", default_value_t = 0)]
    ram_budget_mb: usize,
    /// Lista completa de tensores, no solo los grupos
    #[arg(long)]
    tensors: bool,
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct TicsArgs {
    /// Demostración sintética del ciclo normal → anómalo → offload
    #[arg(long)]
    demo: bool,
    /// Modelo .ukj para ejecutar una petición con tics reales
    #[arg(long)]
    model: Option<PathBuf>,
    #[arg(long, default_value = "Escribe una función Rust que sume dos números.")]
    prompt: String,
    #[arg(long, default_value_t = 64)]
    max_tokens: usize,
    #[arg(long, default_value_t = 1024)]
    ctx: usize,
    #[arg(long, default_value_t = 2.0)]
    normal: f32,
    #[arg(long, default_value_t = 20.0)]
    anomalous: f32,
    /// Escribe el log de operadores en ~/.cabrita/logs
    #[arg(long)]
    log: bool,
    /// Ruta concreta del log de operadores (implica --log)
    #[arg(long)]
    log_file: Option<PathBuf>,
    #[arg(long)]
    json: bool,
    /// Backend de inferencia
    #[arg(long, default_value = "cpu", value_parser = ["cpu", "vulkan"])]
    backend: String,
    /// Presupuesto de caché de pesos en Vulkan (MB)
    #[arg(long, default_value_t = 4096)]
    vulkan_cache_mb: u64,
    /// Techo duro de RAM (MB) para los tics de arquitectura
    #[arg(long = "ram-budget", default_value_t = 0)]
    ram_budget_mb: usize,
    /// Caché LRU de expertos residentes (MB; 0 = streaming)
    #[arg(long, default_value_t = 3072)]
    expert_cache_mb: usize,
    /// Comprueba aplicar → ejecutar → revertir → ejecutar y compara la salida
    #[arg(long)]
    verify_reversal: bool,
    /// Tics de arquitectura y presupuesto (F5.4)
    #[command(flatten)]
    tic_controls: TicControlArgs,
}

#[derive(Args)]
struct VulkanArgs {
    /// Muestra el adaptador Vulkan detectado
    #[arg(long)]
    probe: bool,
    /// Compara el shader con la ruta CPU en F32/F16/Q2_K/Q3_K/Q6_K
    #[arg(long)]
    selftest: bool,
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct RouteArgs {
    /// Modelo .ukj
    file: PathBuf,
    /// Taxonomía de mundos
    #[arg(long, default_value = "worlds/olmoe.json")]
    worlds: PathBuf,
    /// Consulta a clasificar
    #[arg(long)]
    text: Option<String>,
    /// Evalúa el router con ejemplos reservados
    #[arg(long)]
    eval: bool,
    /// Uno de cada N ejemplos de cada mundo queda para evaluación
    #[arg(long, default_value_t = 4)]
    holdout_every: usize,
    /// Carga las páginas del plan y mide el RSS
    #[arg(long)]
    load: bool,
    /// Libera el plan después de cargarlo
    #[arg(long)]
    unload: bool,
    /// Umbral de probabilidad para activar un mundo
    #[arg(long, default_value_t = 0.30)]
    threshold: f32,
    /// Máximo de mundos activados
    #[arg(long, default_value_t = 2)]
    max_worlds: usize,
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct WorldArgs {
    #[command(subcommand)]
    command: WorldCommand,
}

#[derive(Subcommand)]
enum WorldCommand {
    /// Copia la taxonomía a un backup con manifiesto SHA-256
    Backup {
        /// Taxonomía de mundos
        #[arg(long, default_value = "worlds/olmoe.json")]
        worlds: PathBuf,
        /// Directorio de destino (por defecto, <worlds>/backups)
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Restaura un backup; si falla, revierte al checkpoint anterior
    Restore {
        /// Taxonomía de destino
        #[arg(long, default_value = "worlds/olmoe.json")]
        worlds: PathBuf,
        /// Backup con manifiesto
        #[arg(long)]
        backup: PathBuf,
        /// Directorio de checkpoints (por defecto, <worlds>/checkpoints)
        #[arg(long)]
        checkpoint_dir: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Reentrena el router lineal y escribe su artefacto
    Retrain {
        /// Taxonomía de mundos
        #[arg(long, default_value = "worlds/olmoe.json")]
        worlds: PathBuf,
        /// Salida del router (por defecto, <worlds>.router.json)
        #[arg(long)]
        out: Option<PathBuf>,
        /// Evalúa con ejemplos reservados
        #[arg(long)]
        eval: bool,
        /// Uno de cada N ejemplos de cada mundo queda para evaluación
        #[arg(long, default_value_t = 4)]
        holdout_every: usize,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Args)]
struct MemoryArgs {
    #[command(subcommand)]
    command: MemoryCommand,
}

#[derive(Subcommand)]
enum MemoryCommand {
    /// Escribe una nota en la memoria persistente sin romper el contexto tradicional
    Write {
        /// Texto a recordar
        #[arg(long)]
        text: String,
        /// Archivo .mem (por defecto ~/.cabrita/memory.mem)
        #[arg(long)]
        memory: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Muestra el contenido de la memoria
    Show {
        /// Archivo .mem (por defecto ~/.cabrita/memory.mem)
        #[arg(long)]
        memory: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Borra la memoria persistente
    Clear {
        /// Archivo .mem (por defecto ~/.cabrita/memory.mem)
        #[arg(long)]
        memory: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Muestra la ruta de memoria resuelta
    Path {
        #[arg(long)]
        memory: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Args)]
struct ServeArgs {
    /// Uno o más modelos .ukj; el primero es el modelo por defecto
    #[arg(required = true, num_args = 1..)]
    models: Vec<PathBuf>,
    /// Dirección local de escucha
    #[arg(long, default_value = "127.0.0.1:8080")]
    addr: String,
    #[arg(long, default_value_t = 1024)]
    ctx: usize,
    /// Taxonomía de mundos para la GUI
    #[arg(long)]
    worlds: Option<PathBuf>,
    /// Exige Authorization: Bearer <clave> en /v1/*
    #[arg(long)]
    api_key: Option<String>,
    /// Certificado PEM para HTTPS
    #[arg(long)]
    tls_cert: Option<PathBuf>,
    /// Clave privada PEM para HTTPS
    #[arg(long)]
    tls_key: Option<PathBuf>,
    /// Omite la verificación SHA-256 al abrir
    #[arg(long)]
    no_verify_payload: bool,
    /// Archivo .mem para persistir estado entre peticiones (por defecto ~/.cabrita/memory.mem)
    #[arg(long)]
    memory: Option<PathBuf>,
    /// Desactiva la memoria persistente para esta sesión
    #[arg(long)]
    no_memory: bool,
}

#[derive(Args)]
struct EvalArgs {
    #[command(subcommand)]
    command: EvalCommand,
}

#[derive(Subcommand)]
enum EvalCommand {
    /// Perplejidad de un texto con el modelo
    Perplexity {
        /// Modelo .ukj
        file: PathBuf,
        /// Texto de evaluación en UTF-8
        #[arg(long, required_unless_present = "ids")]
        text: Option<PathBuf>,
        /// JSON con los ids exactos a evaluar (misma tokenización que el maestro)
        #[arg(long, conflicts_with = "text")]
        ids: Option<PathBuf>,
        /// Bytes del texto original (tokens por byte en el informe)
        #[arg(long, default_value_t = 0)]
        text_bytes: usize,
        #[arg(long, default_value_t = 512)]
        ctx: usize,
        /// No puntúa las primeras N posiciones de cada trozo (llama-perplexity usa ctx/2)
        #[arg(long, default_value_t = 0)]
        skip_first: usize,
        /// Omite la verificación SHA-256 al abrir
        #[arg(long)]
        no_verify_payload: bool,
        #[arg(long)]
        json: bool,
    },
    /// QA corto de opción múltiple (un JSON por línea)
    Qa {
        /// Modelo .ukj
        file: PathBuf,
        /// JSONL con prompt, choices y answer
        #[arg(long)]
        data: PathBuf,
        #[arg(long, default_value_t = 512)]
        ctx: usize,
        /// Omite la verificación SHA-256 al abrir
        #[arg(long)]
        no_verify_payload: bool,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Args)]
struct SchemaArgs {
    /// Modelo .ukj cuyo manifiesto se valida
    file: PathBuf,
    /// .subs que se contrasta con el manifiesto (F5.3)
    #[arg(long)]
    subs: Option<PathBuf>,
    /// Techo de RAM en MB decimales (1 GB = 1000 MB); 0 = sin techo
    #[arg(long, default_value_t = 0)]
    ram_budget: u64,
    /// Un contenedor sin manifiesto es error, no aviso
    #[arg(long)]
    require_manifest: bool,
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct GateArgs {
    /// Modelo .ukj candidato
    file: PathBuf,
    /// Corpus en UTF-8 con el que se puntúa la perplejidad
    #[arg(long, required_unless_present = "ids")]
    text: Option<PathBuf>,
    /// JSON con los ids exactos a evaluar (misma tokenización que el maestro)
    #[arg(long, conflicts_with = "text")]
    ids: Option<PathBuf>,
    /// Maestro de referencia para el acuerdo top-1 (mismo corpus, mismos ids)
    #[arg(long, required_unless_present = "ids")]
    master: Option<PathBuf>,
    /// JSONL con prompt, choices y answer (la suite de tareas)
    #[arg(long)]
    qa: Option<PathBuf>,
    /// .subs que se contrasta con el manifiesto
    #[arg(long)]
    subs: Option<PathBuf>,
    /// Techo de RAM en MB decimales; 0 = sin techo
    #[arg(long, default_value_t = 0)]
    ram_budget: u64,
    #[arg(long, default_value_t = 512)]
    ctx: usize,
    /// No puntúa las primeras N posiciones de cada trozo (llama-perplexity: ctx/2)
    #[arg(long, default_value_t = 0)]
    skip_first: usize,
    /// Bytes del texto original (0 = tamaño del fichero)
    #[arg(long, default_value_t = 0)]
    text_bytes: usize,
    /// Perplejidad máxima admitida
    #[arg(long, default_value_t = 30.0)]
    perplexity_max: f64,
    /// Acuerdo top-1 mínimo con el maestro (0..1)
    #[arg(long, default_value_t = 0.90)]
    top1_min: f64,
    /// Fracción mínima de aciertos QA (0..1)
    #[arg(long, default_value_t = 0.50)]
    qa_min: f64,
    /// Omite la verificación SHA-256 al abrir
    #[arg(long)]
    no_verify_payload: bool,
    #[arg(long)]
    json: bool,
}

#[derive(Args)]
struct BancoArgs {
    /// Candidata en la forma nombre=manifiesto.json,pesos.ukj (repetible)
    #[arg(long = "candidata", required = true)]
    candidatas: Vec<String>,
    /// Directorio donde se construyen los .ukj del banco
    #[arg(long, default_value = "out/banco")]
    out_dir: PathBuf,
    /// Corpus en UTF-8 con el que se puntúa la perplejidad
    #[arg(long, required_unless_present = "build_only")]
    text: Option<PathBuf>,
    /// Maestro de referencia para el acuerdo top-1 (mismo corpus)
    #[arg(long, required_unless_present = "build_only")]
    master: Option<PathBuf>,
    /// JSONL con prompt, choices y answer (la suite de tareas; la puerta
    /// puntúa el QA y sin ella ningún candidato puede quedar aceptado)
    #[arg(long, required_unless_present = "build_only")]
    qa: Option<PathBuf>,
    /// Construye y valida el esquema, sin medir ni puntuar
    #[arg(long)]
    build_only: bool,
    #[arg(long, default_value_t = 512)]
    ctx: usize,
    /// Tokens generados en cada corrida de bench
    #[arg(long, default_value_t = 32)]
    tokens: usize,
    /// Prompt de las corridas de bench (los modelos pequeños admiten poco contexto)
    #[arg(
        long,
        default_value = "Explain what a transformer is in one paragraph."
    )]
    prompt: String,
    /// Corridas de bench por candidata (la tabla usa la mediana)
    #[arg(long, default_value_t = 3)]
    runs: usize,
    /// Techo de RAM en MB decimales (1 GB = 1000 MB); 0 = sin techo
    #[arg(long = "ram-budget", default_value_t = 0)]
    ram_budget_mb: u64,
    /// Caché LRU de expertes residentes en MB (igual en todas las corridas)
    #[arg(long, default_value_t = 3072)]
    expert_cache_mb: usize,
    /// Expulsa el .ukj de la page cache antes de cada medición
    #[arg(long)]
    drop_page_cache: bool,
    /// Omite la verificación SHA-256 al abrir (más rápido en modelos grandes)
    #[arg(long)]
    no_verify_payload: bool,
    /// Perplejidad máxima admitida
    #[arg(long, default_value_t = 30.0)]
    perplexity_max: f64,
    /// Acuerdo top-1 mínimo con el maestro (0..1)
    #[arg(long, default_value_t = 0.90)]
    top1_min: f64,
    /// Fracción mínima de aciertos QA (0..1)
    #[arg(long, default_value_t = 0.50)]
    qa_min: f64,
    /// Escribe el resultado completo (entorno + filas) en esta ruta JSON
    #[arg(long)]
    json: Option<PathBuf>,
}

#[derive(Subcommand)]
enum SubsCommand {
    /// Genera el .subs desde el .ukj
    Extract {
        file: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        subs_dir: Option<PathBuf>,
        #[arg(long)]
        force: bool,
        #[arg(long)]
        json: bool,
    },
    /// Comprueba que el .subs corresponde al .ukj
    Verify {
        file: PathBuf,
        #[arg(long)]
        path: Option<PathBuf>,
        #[arg(long)]
        subs_dir: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Repara el .subs si falta, está corrupto o desincronizado
    Repair {
        file: PathBuf,
        #[arg(long)]
        path: Option<PathBuf>,
        #[arg(long)]
        subs_dir: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
}

fn print_json<T: serde::Serialize>(value: &T) {
    match serde_json::to_string_pretty(value) {
        Ok(s) => println!("{s}"),
        Err(e) => eprintln!("error: no se pudo serializar la salida: {e}"),
    }
}

fn operator_config(normal: f32, anomalous: f32) -> OperatorConfig {
    OperatorConfig {
        stop_subparameter: true,
        continue_parameter: true,
        tics_normal: normal,
        tics_anomalous: anomalous,
        window_ms: 1000,
    }
}

fn log_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".cabrita")
        .join("logs")
}

fn latest_log_path() -> Option<PathBuf> {
    let dir = log_dir();
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    for entry in std::fs::read_dir(&dir).ok()? {
        let entry = entry.ok()?;
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("jsonl") {
            continue;
        }
        let modified = entry.metadata().ok()?.modified().ok()?;
        if best.as_ref().map(|(t, _)| modified > *t).unwrap_or(true) {
            best = Some((modified, path));
        }
    }
    best.map(|(_, path)| path)
}

fn format_ts(ms: u64) -> String {
    let s = ms / 1000;
    format!(
        "{:02}:{:02}:{:02}.{:03}",
        (s / 3600) % 24,
        (s / 60) % 60,
        s % 60,
        ms % 1000
    )
}

fn print_operator_log(path: &Path, json: bool) -> Result<(), String> {
    let events = read_log(path).map_err(|e| e.to_string())?;
    if json {
        print_json(&serde_json::json!({
            "path": path.display().to_string(),
            "events": events,
        }));
        return Ok(());
    }
    println!("log de operadores: {}", path.display());
    if events.is_empty() {
        println!("  (sin eventos)");
        return Ok(());
    }
    for e in events {
        let ts = e.get("ts_ms").and_then(|v| v.as_u64()).unwrap_or(0);
        let operator = e.get("operator").and_then(|v| v.as_str()).unwrap_or("?");
        let target = e.get("target").and_then(|v| v.as_str()).unwrap_or("?");
        let tics = e.get("tics_per_s").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let state = e.get("state").and_then(|v| v.as_str()).unwrap_or("?");
        let action = e.get("action").and_then(|v| v.as_str()).unwrap_or("");
        let rss = e.get("rss_bytes").and_then(|v| v.as_u64()).unwrap_or(0);
        println!(
            "  {}Z {operator} · {target} · {tics:.1} tics/s · {state} · {action} · RSS {}",
            format_ts(ts),
            format_bytes(rss as f64)
        );
    }
    Ok(())
}

fn write_demo_log(
    path: &Path,
    transitions: &[cabrita::operators::TicsTransition],
) -> Result<(), String> {
    let log = SessionLog::create(path).map_err(|e| e.to_string())?;
    for tr in transitions {
        let event = OperatorEvent {
            ts_ms: tr.ts_ms,
            operator: "stop-subparameter".to_string(),
            target: format!("blk.{}.ffn_*_exps", tr.layer),
            tics_per_s: tr.tics_per_s,
            state: tr.to.as_str().to_string(),
            action: format!("{} · 0 bytes", tr.action),
            rss_bytes: rss_bytes(),
        };
        log.write(&event).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn cmd_inspect(args: InspectArgs) -> ExitCode {
    let ukj = match UkjFile::open(&args.file, args.deep, true) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    let subs_status = if args.subs {
        match verify_subs(&args.file, None, args.subs_dir.as_deref()) {
            Ok(s) => Some(s),
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(2);
            }
        }
    } else {
        None
    };
    let report = inspect_report(&ukj, args.deep, subs_status.as_ref());
    if args.json {
        print_json(&report);
    } else {
        print!("{}", format_summary(&report, args.tensors));
    }
    if args.log || args.log_file.is_some() {
        let path = match args.log_file.clone().or_else(|| {
            let near = SessionLog::path_for_model(&args.file);
            if near.is_file() {
                Some(near)
            } else {
                latest_log_path()
            }
        }) {
            Some(p) => p,
            None => {
                eprintln!(
                    "error: no hay logs de operadores en {}",
                    log_dir().display()
                );
                return ExitCode::from(2);
            }
        };
        if let Err(e) = print_operator_log(&path, args.json) {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    }
    ExitCode::SUCCESS
}

fn cmd_verify(args: VerifyArgs) -> ExitCode {
    let ukj = match UkjFile::open(&args.file, !args.quick, true) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };
    let subs_status = if args.subs {
        match verify_subs(&args.file, None, args.subs_dir.as_deref()) {
            Ok(s) => Some(s),
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        }
    } else {
        None
    };
    let report = verify_report(&ukj, !args.quick, subs_status.as_ref());
    let ok = report.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
    if args.json {
        print_json(&report);
    } else {
        println!(
            "{} · {}",
            if ok { "OK" } else { "FALLO" },
            ukj.path().display()
        );
        println!(
            "model_id: {} · {} tensores",
            ukj.header.model.id,
            report
                .get("tensor_count")
                .and_then(|v| v.as_u64())
                .unwrap_or(ukj.header.tensors.len() as u64)
        );
        println!("payload: {} bytes", ukj.container.payload_len);
        if args.quick {
            println!("payload sha256: omitido (--quick)");
        }
        if let Some(s) = &subs_status {
            println!(".subs: {} · {}", s.status, s.path);
            if !s.ok {
                println!("  {}", s.message);
            }
        }
    }
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn cmd_subs(args: SubsArgs) -> ExitCode {
    match args.command {
        SubsCommand::Extract {
            file,
            out,
            subs_dir,
            force,
            json,
        } => match extract_subs(&file, out.as_deref(), subs_dir.as_deref(), force) {
            Ok(path) => {
                if json {
                    print_json(&serde_json::json!({
                        "ok": true,
                        "action": "extraído",
                        "path": path.display().to_string(),
                    }));
                } else {
                    println!("extraído · {}", path.display());
                }
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::from(2)
            }
        },
        SubsCommand::Verify {
            file,
            path,
            subs_dir,
            json,
        } => match verify_subs(&file, path.as_deref(), subs_dir.as_deref()) {
            Ok(status) => {
                if json {
                    print_json(&serde_json::to_value(&status).unwrap_or_default());
                } else {
                    println!("{} · {}", status.status, status.path);
                    println!("{}", status.message);
                }
                if status.ok {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::from(1)
                }
            }
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::from(2)
            }
        },
        SubsCommand::Repair {
            file,
            path,
            subs_dir,
            json,
        } => match ensure_subs(&file, path.as_deref(), subs_dir.as_deref()) {
            Ok(status) => {
                if json {
                    print_json(&serde_json::to_value(&status).unwrap_or_default());
                } else {
                    println!("{} · {}", status.status, status.path);
                    println!("{}", status.message);
                    if let Some(action) = &status.action {
                        println!("acción: {action}");
                    }
                }
                if status.ok {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::from(1)
                }
            }
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::from(2)
            }
        },
    }
}

/// Bytes en unidades decimales (1 GB = 1000 MB), como budget::fmt_bytes y la
/// documentación; dividir por 1024 etiquetando "GB" mostraba GiB.
fn format_bytes(bytes: f64) -> String {
    if bytes >= 1e9 {
        format!("{:.2} GB", bytes / 1e9)
    } else if bytes >= 1e6 {
        format!("{:.1} MB", bytes / 1e6)
    } else if bytes >= 1e3 {
        format!("{:.1} KB", bytes / 1e3)
    } else {
        format!("{bytes:.0} B")
    }
}

fn format_signed_bytes(bytes: i64) -> String {
    if bytes < 0 {
        format!("-{}", format_bytes((-bytes) as f64))
    } else {
        format!("+{}", format_bytes(bytes as f64))
    }
}

fn format_metrics(m: &TurnMetrics) -> String {
    format!(
        "[métricas] densidad={} · prompt={} tok · generados={} tok · \
         prefill={:.0} ms · decode={:.2} tok/s · ttft={:.0} ms · latencia={:.2} s · \
         RSS={} · pico={} · KV={} · ctx={}/{} · stop={}",
        m.density,
        m.prompt_tokens,
        m.generated_tokens,
        m.prefill_ms,
        m.tokens_per_s,
        m.ttft_ms,
        m.latency_ms / 1000.0,
        format_bytes(m.rss_mb * 1e6),
        format_bytes(m.peak_rss_mb * 1e6),
        format_bytes(m.kv_cache_mb * 1024.0 * 1024.0),
        m.ctx_used,
        m.ctx_capacity,
        m.stop
    )
}

fn gen_options(args: &ChatArgs) -> GenOptions {
    GenOptions {
        max_tokens: args.max_tokens,
        temperature: args.temperature,
        top_k: args.top_k,
        top_p: args.top_p,
        repetition_penalty: args.repetition_penalty,
        seed: args.seed,
        stream: !args.no_stream,
    }
}

fn open_session(
    file: &Path,
    ctx: usize,
    system: Option<String>,
    verify_payload: bool,
) -> Result<ChatSession, String> {
    let model = if verify_payload {
        OlmoeModel::open_verified(file)
    } else {
        OlmoeModel::open(file)
    }
    .map_err(|e| e.to_string())?;
    ChatSession::new(model, ctx, system).map_err(|e| e.to_string())
}

struct LiveMeter {
    start: std::time::Instant,
    count: usize,
    enabled: bool,
}

impl LiveMeter {
    fn new(enabled: bool) -> Self {
        Self {
            start: std::time::Instant::now(),
            count: 0,
            enabled,
        }
    }

    fn tick(&mut self) {
        self.count += 1;
        if self.enabled && self.count.is_multiple_of(8) {
            let s = self.start.elapsed().as_secs_f64().max(1e-6);
            eprint!(
                "\r[en vivo] {} tok · {:.2} tok/s",
                self.count,
                self.count as f64 / s
            );
            io::stderr().flush().ok();
        }
    }

    fn finish(&self) {
        if self.enabled && self.count >= 8 {
            eprintln!();
        }
    }
}

/// Taxonomía efectiva: `--worlds` manda; si no, la copia embebida en el
/// `.ukj` para esa arquitectura; si tampoco, `worlds/<arch>.json`.
fn resolve_taxonomy(
    explicit: Option<&Path>,
    embedded: &[cabrita::format::EmbeddedWorlds],
    arch: &str,
) -> Result<WorldTaxonomy, String> {
    let taxonomy = if let Some(p) = explicit {
        WorldTaxonomy::load(p).map_err(|e| e.to_string())?
    } else if let Some(e) = embedded.iter().find(|e| {
        WorldTaxonomy::normalized_architecture(&e.architecture)
            == WorldTaxonomy::normalized_architecture(arch)
    }) {
        WorldTaxonomy::from_embedded(e).map_err(|err| format!("{}: {err}", e.id))?
    } else {
        let path = find_taxonomy_path(None, arch)?;
        WorldTaxonomy::load(&path).map_err(|e| e.to_string())?
    };
    if !taxonomy.belongs_to(arch) {
        return Err(format!(
            "la taxonomía declara la arquitectura '{}' y el modelo es '{arch}'",
            taxonomy.architecture.as_deref().unwrap_or("?")
        ));
    }
    Ok(taxonomy)
}

/// Ruta de la taxonomía de mundos para una arquitectura.
///
/// Sin `--worlds`, busca `worlds/<arquitectura>.json` en el directorio actual
/// y hasta dos padres, de modo que una taxonomía OLMoE nunca se aplique a
/// gpt-oss.
fn find_taxonomy_path(explicit: Option<&Path>, arch: &str) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        return Ok(p.to_path_buf());
    }
    let cwd = std::env::current_dir()
        .map_err(|e| format!("no se puede leer el directorio actual: {e}"))?;
    find_taxonomy_in(&cwd, arch)
        .ok_or_else(|| format!("no se encontró worlds/{arch}.json; pasa --worlds o usa --world"))
}

/// Busca `worlds/<arch>.json` subiendo desde `base` hasta dos niveles.
fn find_taxonomy_in(base: &Path, arch: &str) -> Option<PathBuf> {
    let rel = PathBuf::from(format!("worlds/{arch}.json"));
    let mut dir = Some(base.to_path_buf());
    for _ in 0..3 {
        let d = dir?;
        let candidate = d.join(&rel);
        if candidate.is_file() {
            return Some(candidate);
        }
        dir = d.parent().map(Path::to_path_buf);
    }
    None
}

/// Router por defecto de `chat`: elige el mundo a partir del texto del usuario.
struct ChatRouter {
    taxonomy: WorldTaxonomy,
    router: TinyRouter,
    policy: ActivationPolicy,
}

impl ChatRouter {
    /// Carga el router por defecto. Devuelve `Ok(None)` cuando la arquitectura
    /// no tiene taxonomía propia y el usuario no pidió una: el modelo se usa
    /// completo, sin aviso ni máscara de expertos.
    fn load(
        explicit: Option<&Path>,
        embedded: &[cabrita::format::EmbeddedWorlds],
        arch: &str,
        layers: usize,
        experts: usize,
    ) -> Result<Option<Self>, String> {
        let cwd = std::env::current_dir()
            .map_err(|e| format!("no se puede leer el directorio actual: {e}"))?;
        Self::load_in(&cwd, explicit, embedded, arch, layers, experts)
    }

    fn load_in(
        base: &Path,
        explicit: Option<&Path>,
        embedded: &[cabrita::format::EmbeddedWorlds],
        arch: &str,
        layers: usize,
        experts: usize,
    ) -> Result<Option<Self>, String> {
        let embedded_hit = explicit.is_none()
            && embedded.iter().any(|e| {
                WorldTaxonomy::normalized_architecture(&e.architecture)
                    == WorldTaxonomy::normalized_architecture(arch)
            });
        let has_external = explicit.is_some() || find_taxonomy_in(base, arch).is_some();
        if !embedded_hit && !has_external {
            // OLMoE conserva el aviso histórico; el resto de arquitecturas
            // arranca en silencio con el modelo completo.
            if WorldTaxonomy::normalized_architecture(arch) == "olmoe" {
                return Err(format!(
                    "no se encontró worlds/{arch}.json; pasa --worlds o usa --world"
                ));
            }
            return Ok(None);
        }
        let taxonomy = if let Some(p) = explicit {
            WorldTaxonomy::load(p).map_err(|e| e.to_string())?
        } else if embedded_hit {
            resolve_taxonomy(None, embedded, arch)?
        } else {
            let path = find_taxonomy_in(base, arch)
                .ok_or_else(|| format!("no se encontró worlds/{arch}.json"))?;
            WorldTaxonomy::load(&path).map_err(|e| e.to_string())?
        };
        for spec in &taxonomy.worlds {
            if !spec.experts_by_layer.is_empty() && spec.experts_by_layer.len() != layers {
                return Err(format!(
                    "taxonomía incompatible con el modelo: el mundo '{}' declara {} capas y el modelo tiene {layers}",
                    spec.id,
                    spec.experts_by_layer.len()
                ));
            }
            let bad_expert = spec
                .experts
                .iter()
                .chain(spec.experts_by_layer.iter().flatten())
                .find(|&&e| e as usize >= experts);
            if let Some(&e) = bad_expert {
                return Err(format!(
                    "taxonomía incompatible con el modelo: el mundo '{}' referencia el experto {e} y el modelo tiene {experts}",
                    spec.id
                ));
            }
        }
        let router = TinyRouter::train(&taxonomy).map_err(|e| e.to_string())?;
        Ok(Some(Self {
            taxonomy,
            router,
            policy: ActivationPolicy::default(),
        }))
    }

    /// Aplica la máscara del mundo elegido. Devuelve la activación y el máximo
    /// de expertos por capa que queda habilitado.
    fn apply(&self, session: &mut ChatSession, text: &str) -> Result<(Activation, usize), String> {
        let activation = self.router.activate(&self.taxonomy, text, &self.policy);
        let cfg = session.model.config().clone();
        if activation.incomplete {
            session
                .model
                .set_expert_mask(None)
                .map_err(|e| e.to_string())?;
            return Ok((activation, cfg.experts));
        }
        let ids: Vec<String> = activation.worlds.iter().map(|w| w.id.clone()).collect();
        let mask = cabrita::routes::expert_mask_for(&self.taxonomy, &ids, cfg.layers, cfg.experts)
            .map_err(|e| e.to_string())?;
        let experts = mask
            .iter()
            .map(|bits| (0..cfg.experts).filter(|e| bits & (1u64 << e) != 0).count())
            .max()
            .unwrap_or(0);
        session
            .model
            .set_expert_mask(Some(mask))
            .map_err(|e| e.to_string())?;
        Ok((activation, experts))
    }
}

fn save_session_memory(session: &ChatSession, memory_path: Option<&Path>) {
    let Some(path) = memory_path else {
        return;
    };
    if let Err(e) = memory::save_chat(path, session.system(), session.messages()) {
        eprintln!(
            "aviso: no se pudo guardar la memoria {}: {e}",
            path.display()
        );
    }
}

fn print_activation(activation: &Activation, experts: usize) {
    if activation.incomplete {
        eprintln!(
            "router: modo incompleto · {} · modelo base completo",
            activation.warning.as_deref().unwrap_or("sin mundo")
        );
        return;
    }
    let worlds: Vec<String> = activation
        .worlds
        .iter()
        .map(|w| format!("{} {:.0}%", w.label, w.probability * 100.0))
        .collect();
    eprintln!("router: {} · {experts} expertos/capa", worlds.join(" + "));
}

fn print_tool_event(ev: &ToolEvent) {
    let args = serde_json::to_string(&ev.args).unwrap_or_else(|_| "{}".to_string());
    if ev.ok {
        eprintln!(
            "[tool turno {}] {}({}) → ok ({:.2} ms)",
            ev.turn, ev.tool, args, ev.duration_ms
        );
    } else {
        let err = ev
            .result
            .get("error")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("error desconocido");
        eprintln!(
            "[tool turno {}] {}({}) → error: {err}",
            ev.turn, ev.tool, args
        );
    }
}

fn execute_tool_run(
    engine: &mut ModelEngine,
    registry: &ToolRegistry,
    prompt: &str,
    cfg: &ToolRunConfig,
    json: bool,
) -> cabrita::Result<ToolRun> {
    let mut on_event = |ev: &ToolEvent| {
        if !json {
            print_tool_event(ev);
        }
    };
    run_tool_agent(engine, registry, prompt, cfg, &mut on_event)
}

fn render_tool_run(
    engine: &ModelEngine,
    registry: &ToolRegistry,
    file: &Path,
    load_ms: f64,
    run: &ToolRun,
    json: bool,
) {
    if json {
        print_json(&serde_json::json!({
            "model_id": engine.model.model_id(),
            "file": file.display().to_string(),
            "wire": run.wire,
            "load_ms": load_ms,
            "response": run.response,
            "turns": run.turns,
            "events": run.events,
            "metrics": run.metrics,
            "total_ms": run.total_ms,
            "tools": registry.names(),
        }));
    } else {
        println!("{}", run.response);
        let errors = run.events.iter().filter(|e| !e.ok).count();
        eprintln!(
            "tools: {} llamada(s), {} error(es) · {} turno(s) · {:.0} ms · ruta {}",
            run.events.len(),
            errors,
            run.turns,
            run.total_ms,
            run.wire
        );
    }
}

fn repl_tools(
    engine: &mut ModelEngine,
    registry: &ToolRegistry,
    file: &Path,
    cfg: &ToolRunConfig,
    json: bool,
) -> ExitCode {
    println!("Cabrita tools · /exit para salir · /tools para ver el catálogo");
    let stdin = io::stdin();
    loop {
        print!("tú> ");
        io::stdout().flush().ok();
        let mut line = String::new();
        match stdin.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) => {
                eprintln!("error leyendo stdin: {e}");
                return ExitCode::from(2);
            }
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line == "/exit" || line == "/quit" {
            break;
        }
        if line == "/tools" {
            print!("{}", format_tool_catalog(registry));
            continue;
        }
        match execute_tool_run(engine, registry, line, cfg, json) {
            Ok(run) => render_tool_run(engine, registry, file, 0.0, &run, json),
            Err(e) => eprintln!("error: {e}"),
        }
    }
    ExitCode::SUCCESS
}

fn cmd_tools(args: ToolsArgs) -> ExitCode {
    let cwd = match std::env::current_dir() {
        Ok(dir) => dir,
        Err(e) => {
            eprintln!("error: no se pudo obtener el directorio de trabajo: {e}");
            return ExitCode::from(2);
        }
    };
    let registry = ToolRegistry::new(cwd);
    if args.list_tools {
        if args.json {
            print_json(&registry.catalog_json());
        } else {
            print!("{}", format_tool_catalog(&registry));
        }
        return ExitCode::SUCCESS;
    }
    let Some(file) = args.file.clone() else {
        eprintln!("error: falta el modelo .ukj o .subs (o usa --list-tools)");
        return ExitCode::from(2);
    };
    if args.max_turns == 0 {
        eprintln!("error: --max-turns debe ser al menos 1");
        return ExitCode::from(2);
    }
    let verify = !args.no_verify_payload;
    if verify {
        eprintln!("verificando payload y trailer…");
    } else {
        eprintln!("aviso: payload no verificado (--no-verify-payload)");
    }
    let load_start = Instant::now();
    let model = if verify {
        OlmoeModel::open_verified(&file)
    } else {
        OlmoeModel::open(&file)
    };
    let model = match model {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    let mut engine = ModelEngine::new(model);
    engine.model.set_expert_cache_mb(args.expert_cache_mb);
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
    let cfg = ToolRunConfig {
        max_turns: args.max_turns,
        gen: GenOptions {
            max_tokens: args.max_tokens,
            temperature: args.temperature,
            top_k: 40,
            top_p: 0.9,
            repetition_penalty: 1.0,
            seed: args.seed,
            stream: false,
        },
        ctx: args.ctx,
        system: args.system.clone(),
    };
    if let Some(prompt) = &args.prompt {
        match execute_tool_run(&mut engine, &registry, prompt, &cfg, args.json) {
            Ok(run) => {
                render_tool_run(&engine, &registry, &file, load_ms, &run, args.json);
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::from(2)
            }
        }
    } else {
        repl_tools(&mut engine, &registry, &file, &cfg, args.json)
    }
}

fn cmd_chat(args: ChatArgs) -> ExitCode {
    let verify = !args.no_verify_payload;
    if verify {
        eprintln!("verificando payload y trailer…");
    } else {
        eprintln!("aviso: payload no verificado (--no-verify-payload)");
    }
    let load_start = std::time::Instant::now();
    let mut session = match open_session(&args.file, args.ctx, args.system.clone(), verify) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
    let memory_path = if args.no_memory {
        None
    } else {
        match memory::resolve_path(args.memory.as_deref()) {
            Ok(p) => Some(p),
            Err(e) => {
                eprintln!("aviso: no se pudo resolver la ruta de memoria: {e}");
                None
            }
        }
    };
    if let Some(path) = &memory_path {
        match memory::load_optional(path) {
            Ok(state) if !state.is_empty() => {
                let system = args.system.clone().or(state.system.clone());
                session.restore_memory(state.messages.clone(), system);
                eprintln!(
                    "memoria: {} · {} mensajes · {} notas",
                    path.display(),
                    state.messages.len(),
                    state.notes.len()
                );
            }
            Ok(_) => {}
            Err(e) => {
                eprintln!(
                    "aviso: no se pudo cargar la memoria {}: {e}",
                    path.display()
                );
            }
        }
    }
    session.model.set_expert_cache_mb(args.expert_cache_mb);
    let tic_controls = match args.tic_controls.controls() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    let tics_configured = !tic_controls.is_empty();
    if !tics_configured && args.ram_budget_mb > 0 {
        let cfg = session.model.config().clone();
        let file_bytes = session.model.payload_len();
        match budget::enforce(
            &cfg,
            file_bytes,
            args.ctx,
            args.expert_cache_mb,
            args.ram_budget_mb,
            session.model.manifest(),
        ) {
            Ok(plan) => {
                if let Some(note) = budget::thrash_note(&plan) {
                    eprintln!("aviso: {note}");
                }
            }
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(3);
            }
        }
    }
    if args.drop_page_cache {
        budget::debug_cache("antes del vaciado");
        if let Err(e) = session.model.drop_page_cache() {
            eprintln!("aviso: no se pudo vaciar la page cache: {e}");
        }
        budget::debug_cache("después del vaciado");
    }
    if args.backend == "vulkan" {
        match session.model.enable_vulkan(args.vulkan_cache_mb) {
            Ok(info) => eprintln!(
                "backend: Vulkan · {} · {} · caché {} MB",
                info.name, info.device_type, args.vulkan_cache_mb
            ),
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(2);
            }
        }
    }
    let arch = session.model.architecture();
    if args.mask_all {
        let layers = session.model.config().layers;
        if let Err(e) = session.model.set_expert_mask(Some(vec![u64::MAX; layers])) {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
        eprintln!("máscara: 64 expertos por capa");
    } else if !args.world.is_empty() {
        let taxonomy = match resolve_taxonomy(
            args.worlds.as_deref(),
            &session.model.ukj.header.worlds,
            arch,
        ) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(2);
            }
        };
        let cfg = session.model.config().clone();
        let mask =
            match cabrita::routes::expert_mask_for(&taxonomy, &args.world, cfg.layers, cfg.experts)
            {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            };
        if let Err(e) = session.model.set_expert_mask(Some(mask)) {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
        let bits = session
            .model
            .expert_mask()
            .and_then(|m| m.first())
            .copied()
            .unwrap_or(0);
        let n = (0..64).filter(|e| bits & (1u64 << e) != 0).count();
        eprintln!(
            "mundo forzado: {} · {n} expertos por capa",
            args.world.join(", ")
        );
    }

    // Sin --world ni --mask-all, el router elige el mundo de cada prompt.
    let router = if args.mask_all || !args.world.is_empty() {
        None
    } else {
        match ChatRouter::load(
            args.worlds.as_deref(),
            &session.model.ukj.header.worlds,
            arch,
            session.model.config().layers,
            session.model.config().experts,
        ) {
            Ok(Some(r)) => Some(r),
            Ok(None) => None,
            Err(e) if args.worlds.is_some() => {
                eprintln!("error: {e}");
                return ExitCode::from(2);
            }
            Err(e) => {
                eprintln!("aviso: router no disponible ({e}); se usa el modelo completo");
                None
            }
        }
    };
    if args.no_renorm {
        session.model.set_renormalize_moe(false);
        eprintln!("renormalización MoE desactivada");
    }
    let mut operator_log: Option<PathBuf> = None;
    if args.tics || args.log || args.log_file.is_some() {
        let path = args
            .log_file
            .clone()
            .unwrap_or_else(|| SessionLog::path_for_model(&args.file));
        let cfg = operator_config(args.tics_normal, args.tics_anomalous);
        if let Err(e) = cfg.validate() {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
        if let Err(e) = session.model.start_tics(cfg.clone(), Some(path.clone())) {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
        eprintln!(
            "tics: normal {}/s · anómalo {}/s · log {}",
            cfg.tics_normal,
            cfg.tics_anomalous,
            path.display()
        );
        operator_log = Some(path);
    }
    let mut tic_reports: Vec<TicReport> = Vec::new();
    let mut tic_budget: Option<cabrita::budget::TicBudget> = None;
    if tics_configured {
        match apply_tic_controls(
            &session.model,
            &tic_controls,
            args.ctx,
            args.expert_cache_mb,
            args.ram_budget_mb,
        ) {
            Ok(reports) => tic_reports = reports,
            Err(e) => {
                let code = if is_budget_error(&e) { 3 } else { 2 };
                eprintln!("error: {e}");
                return ExitCode::from(code);
            }
        }
        if args.ram_budget_mb > 0 {
            match session.model.enforce_tic_budget(
                args.ctx,
                args.expert_cache_mb,
                args.ram_budget_mb,
            ) {
                Ok(plan) => {
                    if plan.working_streamed_bytes > 0 {
                        eprintln!(
                            "aviso: el archivo no cabe entero en --ram-budget: {} en page cache, {} desde disco por pasada",
                            budget::fmt_bytes(plan.working_cached_bytes),
                            budget::fmt_bytes(plan.working_streamed_bytes),
                        );
                    }
                    tic_budget = Some(plan);
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(3);
                }
            }
        } else {
            tic_budget = session
                .model
                .current_tic_budget(args.ctx, args.expert_cache_mb, args.ram_budget_mb)
                .ok();
        }
        for report in &tic_reports {
            eprintln!("{}", report.message);
        }
    }
    let opts = gen_options(&args);

    if let Some(prompt) = &args.prompt {
        let mut router_info = None;
        if let Some(r) = &router {
            match r.apply(&mut session, prompt) {
                Ok((activation, experts)) => {
                    print_activation(&activation, experts);
                    router_info = Some((activation, experts));
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            }
        }
        let mut printed = false;
        let mut meter = LiveMeter::new(!args.no_stream && !args.json);
        let result = session.respond(prompt, &opts, |piece| {
            print!("{piece}");
            io::stdout().flush().ok();
            printed = true;
            meter.tick();
        });
        meter.finish();
        match result {
            Ok((response, metrics)) => {
                if args.no_stream && !args.json {
                    println!("{response}");
                } else if printed {
                    println!();
                }
                if args.json {
                    print_json(&serde_json::json!({
                        "load_ms": load_ms,
                        "prefetch_advised_bytes": session.model.prefetch_advised_bytes(),
                        "response": response,
                        "metrics": metrics,
                        "tics_actions": session.model.tics_actions(),
                        "operator_log": operator_log.as_ref().map(|p| p.display().to_string()),
                        "tic_state": session.model.tic_state(),
                        "tic_reports": &tic_reports,
                        "tic_budget": &tic_budget,
                        "backend": args.backend,
                        "vulkan_cached_bytes": session.model.vulkan_cached_bytes(),
                        "router": router_info.as_ref().map(|(a, n)| serde_json::json!({
                            "worlds": &a.worlds,
                            "incomplete": a.incomplete,
                            "warning": &a.warning,
                            "experts_per_layer": n,
                        })),
                    }));
                } else if !args.no_metrics {
                    eprintln!("{}", format_metrics(&metrics));
                }
                if !args.json {
                    if let Some(path) = &operator_log {
                        eprintln!(
                            "tics: {} acciones · log {}",
                            session.model.tics_actions(),
                            path.display()
                        );
                    }
                }
                save_session_memory(&session, memory_path.as_deref());
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::from(2)
            }
        }
    } else {
        repl(
            &mut session,
            &opts,
            args.json,
            args.no_metrics,
            operator_log.as_deref(),
            router.as_ref(),
            memory_path.as_deref(),
        )
    }
}

fn repl(
    session: &mut ChatSession,
    opts: &GenOptions,
    json: bool,
    no_metrics: bool,
    operator_log: Option<&Path>,
    router: Option<&ChatRouter>,
    memory_path: Option<&Path>,
) -> ExitCode {
    println!("Cabrita · escribe /exit para salir, /reset para reiniciar, /system <texto>");
    let stdin = io::stdin();
    loop {
        print!("tú> ");
        io::stdout().flush().ok();
        let mut line = String::new();
        match stdin.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) => {
                eprintln!("error leyendo stdin: {e}");
                return ExitCode::from(2);
            }
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line == "/exit" || line == "/quit" {
            break;
        }
        if line == "/reset" {
            session.reset();
            save_session_memory(session, memory_path);
            println!("sesión reiniciada");
            continue;
        }
        if let Some(sys) = line.strip_prefix("/system ") {
            session.set_system(Some(sys.to_string()));
            println!("system prompt actualizado");
            continue;
        }

        let mut router_info = None;
        if let Some(r) = router {
            match r.apply(session, line) {
                Ok((activation, experts)) => {
                    print_activation(&activation, experts);
                    router_info = Some((activation, experts));
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    continue;
                }
            }
        }

        print!("cabrita> ");
        io::stdout().flush().ok();
        let mut meter = LiveMeter::new(!json);
        let result = session.respond(line, opts, |piece| {
            print!("{piece}");
            io::stdout().flush().ok();
            meter.tick();
        });
        meter.finish();
        match result {
            Ok((response, metrics)) => {
                println!();
                if json {
                    print_json(&serde_json::json!({
                        "response": response,
                        "metrics": metrics,
                        "router": router_info.as_ref().map(|(a, n)| serde_json::json!({
                            "worlds": &a.worlds,
                            "incomplete": a.incomplete,
                            "warning": &a.warning,
                            "experts_per_layer": n,
                        })),
                    }));
                } else if !no_metrics {
                    eprintln!("{}", format_metrics(&metrics));
                }
                save_session_memory(session, memory_path);
            }
            Err(e) => {
                eprintln!("\nerror: {e}");
            }
        }
    }
    if let Some(path) = operator_log {
        eprintln!(
            "tics: {} acciones · log {}",
            session.model.tics_actions(),
            path.display()
        );
    }
    ExitCode::SUCCESS
}

fn cmd_loadbench(args: LoadBenchArgs) -> ExitCode {
    let mut reports = Vec::new();
    for file in &args.files {
        let mut samples = Vec::new();
        // Primer open fuera de la medida: deja hecha la caché de metadatos.
        if let Err(e) = UkjFile::open(file, false, false) {
            eprintln!("error: {}: {e}", file.display());
            return ExitCode::from(2);
        }
        for _ in 0..args.repeat.max(1) {
            let t0 = Instant::now();
            match UkjFile::open(file, false, false) {
                Ok(_) => samples.push(t0.elapsed().as_secs_f64() * 1000.0),
                Err(e) => {
                    eprintln!("error: {}: {e}", file.display());
                    return ExitCode::from(2);
                }
            }
        }
        let ukj = match UkjFile::open(file, false, false) {
            Ok(u) => u,
            Err(e) => {
                eprintln!("error: {}: {e}", file.display());
                return ExitCode::from(2);
            }
        };
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median = samples[samples.len() / 2];
        let min = *samples.first().unwrap_or(&median);

        // Latencia de la carga completa (mmap + índice de tensores + tokenizer),
        // que es lo que paga un `chat` antes de generar.
        let mut model_samples = Vec::new();
        for _ in 0..args.repeat.max(1) {
            let t0 = Instant::now();
            if let Err(e) = OlmoeModel::open(file) {
                eprintln!("error: {}: {e}", file.display());
                return ExitCode::from(2);
            }
            model_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        model_samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let model_median = model_samples[model_samples.len() / 2];

        // Coste del índice por densidad: tamaño real de cada entrada JSON y
        // tiempo de deserializarla, medidos sobre la cabecera del archivo.
        let value: serde_json::Value = match serde_json::from_slice(&ukj.container.header_bytes) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("error: {}: cabecera no parseable: {e}", file.display());
                return ExitCode::from(2);
            }
        };
        let default = ukj.header.densities.default.clone();
        let mut by_density: std::collections::BTreeMap<String, serde_json::Value> =
            std::collections::BTreeMap::new();
        let mut index_ms: std::collections::BTreeMap<String, f64> =
            std::collections::BTreeMap::new();
        if let Some(list) = value.get("tensors").and_then(|t| t.as_array()) {
            for entry in list {
                let density = entry
                    .get("density")
                    .and_then(|v| v.as_str())
                    .unwrap_or(&default)
                    .to_string();
                let bytes = serde_json::to_vec(entry).map(|v| v.len()).unwrap_or(0);
                let subs = entry
                    .get("subs")
                    .and_then(|v| v.as_array())
                    .map(|s| s.len())
                    .unwrap_or(0);
                let t0 = Instant::now();
                let _ = serde_json::from_value::<cabrita::format::Tensor>(entry.clone());
                *index_ms.entry(density.clone()).or_insert(0.0) +=
                    t0.elapsed().as_secs_f64() * 1000.0;
                let slot = by_density.entry(density).or_insert_with(
                    || serde_json::json!({"tensors": 0u64, "subs": 0u64, "index_bytes": 0u64}),
                );
                slot["tensors"] = serde_json::json!(slot["tensors"].as_u64().unwrap_or(0) + 1);
                slot["subs"] = serde_json::json!(slot["subs"].as_u64().unwrap_or(0) + subs as u64);
                slot["index_bytes"] =
                    serde_json::json!(slot["index_bytes"].as_u64().unwrap_or(0) + bytes as u64);
            }
        }
        let mut densities = serde_json::Map::new();
        for (code, mut stat) in by_density {
            stat["parse_ms"] = serde_json::json!(
                (index_ms.get(&code).copied().unwrap_or(0.0) * 1000.0).round() / 1000.0
            );
            densities.insert(code, stat);
        }
        let subtrees = ukj
            .header
            .densities
            .subtrees
            .iter()
            .map(|s| {
                serde_json::json!({
                    "id": s.id,
                    "code": s.code,
                    "roles": s.roles,
                    "tensors": s.tensors,
                    "subs": s.subs,
                    "index_bytes": s.index_bytes,
                })
            })
            .collect::<Vec<_>>();
        let arch_density = ukj
            .header
            .architecture
            .as_ref()
            .map(|a| serde_json::to_value(&a.density_by_role).unwrap_or_default())
            .unwrap_or(serde_json::Value::Null);
        reports.push(serde_json::json!({
            "file": file.display().to_string(),
            "header_bytes": ukj.container.header_bytes.len(),
            "payload_bytes": ukj.container.payload_len,
            "load_ms_median": (median * 1000.0).round() / 1000.0,
            "load_ms_min": (min * 1000.0).round() / 1000.0,
            "model_ms_median": (model_median * 1000.0).round() / 1000.0,
            "repeats": samples.len(),
            "index": densities,
            "subtrees": subtrees,
            "density_by_role": arch_density,
        }));
    }

    if args.json {
        print_json(&serde_json::json!({ "ok": true, "files": reports }));
        return ExitCode::SUCCESS;
    }
    for r in &reports {
        println!(
            "\n{} · cabecera {:.2} MB · payload {:.2} GB · carga mediana {:.3} ms",
            r["file"].as_str().unwrap_or("?"),
            r["header_bytes"].as_u64().unwrap_or(0) as f64 / 1e6,
            r["payload_bytes"].as_u64().unwrap_or(0) as f64 / 1e9,
            r["load_ms_median"].as_f64().unwrap_or(0.0),
        );
        println!(
            "  carga completa (modelo + tokenizer): {:.2} ms",
            r["model_ms_median"].as_f64().unwrap_or(0.0)
        );
        println!(
            "{:<8} {:>8} {:>8} {:>14} {:>10}",
            "densidad", "tensores", "subs", "índice (B)", "parse (ms)"
        );
        let mut rows: Vec<(u32, &String, &serde_json::Value)> = r["index"]
            .as_object()
            .map(|m| {
                m.iter()
                    .map(|(k, v)| {
                        let n = cabrita::parse_density(k).unwrap_or(999);
                        (n, k, v)
                    })
                    .collect()
            })
            .unwrap_or_default();
        rows.sort_by_key(|(n, _, _)| *n);
        for (_, code, stat) in rows {
            println!(
                "{:<8} {:>8} {:>8} {:>14} {:>10.3}",
                code,
                stat["tensors"].as_u64().unwrap_or(0),
                stat["subs"].as_u64().unwrap_or(0),
                stat["index_bytes"].as_u64().unwrap_or(0),
                stat["parse_ms"].as_f64().unwrap_or(0.0),
            );
        }
        if let Some(trees) = r["subtrees"].as_array() {
            for st in trees {
                println!(
                    "  subárbol {}: {} · {} tensores · {} subs · índice {} B",
                    st["id"].as_str().unwrap_or("?"),
                    st["code"].as_str().unwrap_or("?"),
                    st["tensors"].as_u64().unwrap_or(0),
                    st["subs"].as_u64().unwrap_or(0),
                    st["index_bytes"].as_u64().unwrap_or(0),
                );
            }
        }
    }
    ExitCode::SUCCESS
}

fn cmd_budget(args: BudgetArgs) -> ExitCode {
    let model = match OlmoeModel::open(&args.file) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    let report = budget::report(&model, args.ctx, args.expert_cache_mb, args.ram_budget_mb);
    if args.json {
        print_json(&report);
        return ExitCode::SUCCESS;
    }
    println!("modelo: {} · densidad {}", report.model, report.density);
    println!(
        "archivo: {} · tensores {}",
        budget::fmt_bytes(report.file_bytes),
        budget::fmt_bytes(report.tensor_total)
    );
    println!("por token (ctx {}):", report.ctx);
    for g in &report.groups {
        println!(
            "  {:<11} {:>10} en disco · {:>10} por token",
            g.group,
            budget::fmt_bytes(g.bytes),
            budget::fmt_bytes(g.per_token)
        );
    }
    let p = &report.per_token;
    println!(
        "  {:<11} {:>10} por token · KV {} · activaciones {}",
        "total",
        budget::fmt_bytes(p.weights_total),
        budget::fmt_bytes(p.kv_read),
        budget::fmt_bytes(p.activations)
    );
    println!(
        "  {:<11} {:>10} por token (pesos + KV + activaciones)",
        "todo",
        budget::fmt_bytes(p.total)
    );
    if let Some(arch) = &report.architecture {
        let kind = arch.get("kind").and_then(|v| v.as_str()).unwrap_or("?");
        let declared = arch
            .get("declared_bytes_per_token")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let computed = arch
            .get("computed_bytes_per_token")
            .and_then(|v| v.as_u64())
            .unwrap_or(0);
        let consistent = arch
            .get("consistent")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        println!(
            "manifiesto: {} · declara {} · calcula {} · {}",
            kind,
            budget::fmt_bytes(declared),
            budget::fmt_bytes(computed),
            if consistent {
                "coherente"
            } else {
                "INCOHERENTE"
            }
        );
    } else {
        println!("manifiesto: ausente (presupuesto desconocido)");
    }
    if let Some(plan) = &report.plan {
        println!("presupuesto:");
        println!(
            "  techo {} · residente {} = expertos {} + KV {} + activaciones {} + base {}",
            budget::fmt_bytes(plan.budget_bytes),
            budget::fmt_bytes(plan.resident_bytes),
            budget::fmt_bytes(plan.expert_cache_bytes),
            budget::fmt_bytes(plan.kv_bytes),
            budget::fmt_bytes(plan.activation_bytes),
            budget::fmt_bytes(plan.base_bytes)
        );
        if plan.fits {
            println!(
                "  cabe: residente {} de {} · page cache del archivo {}",
                budget::fmt_bytes(plan.resident_bytes),
                budget::fmt_bytes(plan.budget_bytes),
                budget::fmt_bytes(plan.file_cached_bytes)
            );
            if plan.file_streamed_bytes > 0 {
                println!(
                    "  aviso: {} del archivo no caben y se leen de disco por pasada",
                    budget::fmt_bytes(plan.file_streamed_bytes)
                );
            }
        } else {
            println!(
                "  NO cabe: faltan {} (residente {} > techo {})",
                budget::fmt_bytes(plan.shortfall_bytes),
                budget::fmt_bytes(plan.resident_bytes),
                budget::fmt_bytes(plan.budget_bytes)
            );
        }
    }
    println!(
        "page cache del sistema ahora: Cached {} · MemAvailable {}",
        budget::fmt_bytes(report.cached_bytes),
        budget::fmt_bytes(report.available_bytes)
    );
    if args.tensors {
        println!("tensores por tamaño:");
        for t in &report.tensors {
            println!(
                "  {:>10}  {:<9} {}",
                budget::fmt_bytes(t.bytes),
                t.group,
                t.name
            );
        }
    }
    ExitCode::SUCCESS
}

fn cmd_bench(args: BenchArgs) -> ExitCode {
    let start = std::time::Instant::now();
    let mut session = match open_session(&args.file, args.ctx, None, false) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    if args.backend == "vulkan" {
        match session.model.enable_vulkan(args.vulkan_cache_mb) {
            Ok(info) => eprintln!(
                "backend: Vulkan · {} · {} · caché {} MB",
                info.name, info.device_type, args.vulkan_cache_mb
            ),
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(2);
            }
        }
    }
    session.model.set_expert_cache_mb(args.expert_cache_mb);
    let tic_controls = match args.tic_controls.controls() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    let tics_configured = !tic_controls.is_empty();
    let mut tic_reports: Vec<TicReport> = Vec::new();
    let mut tic_budget: Option<cabrita::budget::TicBudget> = None;
    if tics_configured {
        match apply_tic_controls(
            &session.model,
            &tic_controls,
            args.ctx,
            args.expert_cache_mb,
            args.ram_budget_mb,
        ) {
            Ok(reports) => tic_reports = reports,
            Err(e) => {
                let code = if is_budget_error(&e) { 3 } else { 2 };
                eprintln!("error: {e}");
                return ExitCode::from(code);
            }
        }
        if args.ram_budget_mb > 0 {
            match session.model.enforce_tic_budget(
                args.ctx,
                args.expert_cache_mb,
                args.ram_budget_mb,
            ) {
                Ok(plan) => {
                    if plan.working_streamed_bytes > 0 {
                        eprintln!(
                            "aviso: el archivo no cabe entero en --ram-budget: {} en page cache, {} desde disco por pasada",
                            budget::fmt_bytes(plan.working_cached_bytes),
                            budget::fmt_bytes(plan.working_streamed_bytes),
                        );
                    }
                    tic_budget = Some(plan);
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(3);
                }
            }
        } else {
            tic_budget = session
                .model
                .current_tic_budget(args.ctx, args.expert_cache_mb, args.ram_budget_mb)
                .ok();
        }
        for report in &tic_reports {
            eprintln!("{}", report.message);
        }
    } else if args.ram_budget_mb > 0 {
        let cfg = session.model.config().clone();
        let file_bytes = session.model.payload_len();
        match budget::enforce(
            &cfg,
            file_bytes,
            args.ctx,
            args.expert_cache_mb,
            args.ram_budget_mb,
            session.model.manifest(),
        ) {
            Ok(plan) => {
                if let Some(note) = budget::thrash_note(&plan) {
                    eprintln!("aviso: {note}");
                }
            }
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(3);
            }
        }
    }
    let load_ms = start.elapsed().as_secs_f64() * 1000.0;
    if args.drop_page_cache {
        budget::debug_cache("antes del vaciado");
        if let Err(e) = session.model.drop_page_cache() {
            eprintln!("aviso: no se pudo vaciar la page cache: {e}");
        }
        budget::debug_cache("después del vaciado");
    }
    let opts = GenOptions {
        max_tokens: args.tokens,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        repetition_penalty: 1.0,
        seed: 42,
        stream: false,
    };
    let result = session.respond(&args.prompt, &opts, |_| {});
    match result {
        Ok((response, metrics)) => {
            if std::env::var("CABRITA_PROFILE").is_ok() {
                let (ns, calls, ex, at, out) = session.model.profile_matvec();
                let tokens = metrics.prompt_tokens + metrics.generated_tokens;
                eprintln!(
                    "perfil: matvec {calls} llamadas · {:.1} ms totales · {:.1} ms/token (expertos {:.1} · atención {:.1} · salida {:.1})",
                    ns as f64 / 1e6,
                    ns as f64 / 1e6 / tokens as f64,
                    ex as f64 / 1e6 / tokens as f64,
                    at as f64 / 1e6 / tokens as f64,
                    out as f64 / 1e6 / tokens as f64,
                );
                let core = session.model.profile_core_ns();
                let (norm, layer, moe) = session.model.profile_phases();
                eprintln!(
                    "perfil: núcleo {:.1} · norma {:.1} · capas {:.1} · moe {:.1} ms/token",
                    core as f64 / 1e6 / tokens as f64,
                    norm as f64 / 1e6 / tokens as f64,
                    layer as f64 / 1e6 / tokens as f64,
                    moe as f64 / 1e6 / tokens as f64
                );
            }
            let report = budget::report(
                &session.model,
                args.ctx,
                args.expert_cache_mb,
                args.ram_budget_mb,
            );
            let bytes_per_token = report.per_token.weights_total;
            let decode_gb_s = bytes_per_token as f64 * metrics.tokens_per_s / 1e9;
            let prefill_bytes =
                report.groups[..3].iter().map(|g| g.bytes).sum::<u64>() + report.per_token.shared;
            let prefill_gb_s = prefill_bytes as f64 / (metrics.prefill_ms / 1000.0).max(1e-9) / 1e9;
            if args.json {
                print_json(&serde_json::json!({
                    "load_ms": load_ms,
                    "prefetch_advised_bytes": session.model.prefetch_advised_bytes(),
                    "prefetch": {
                        "budget_bytes": session.model.prefetch_plan_bytes().0,
                        "expert_bytes": session.model.prefetch_plan_bytes().1,
                        "advised_bytes": session.model.prefetch_advised_bytes(),
                    },
                    "response": response,
                    "metrics": metrics,
                    "backend": args.backend,
                    "vulkan_cached_bytes": session.model.vulkan_cached_bytes(),
                    "bytes_per_token": bytes_per_token,
                    "decode_gb_s": decode_gb_s,
                    "prefill_gb_s": prefill_gb_s,
                    "memory": report,
                    "tic_state": session.model.tic_state(),
                    "tic_reports": &tic_reports,
                    "tic_budget": &tic_budget,
                }));
            } else {
                println!("carga: {load_ms:.0} ms");
                println!("respuesta: {response}");
                println!("{}", format_metrics(&metrics));
                println!(
                    "[memoria] pico RSS={} · Cached={} · bytes/token={} · decode {:.2} GB/s · prefill {:.2} GB/s",
                    budget::fmt_bytes((metrics.peak_rss_mb * 1e6) as u64),
                    budget::fmt_bytes(report.cached_bytes),
                    budget::fmt_bytes(bytes_per_token),
                    decode_gb_s,
                    prefill_gb_s,
                );
                if let Some(state) = tic_reports.last().map(|r| &r.state) {
                    println!(
                        "[tics] cap={:?} · congelados={} · grupos={:?}",
                        state.cap_experts,
                        state.frozen.len(),
                        state.layer_groups
                    );
                }
                if let Some(b) = &tic_budget {
                    println!(
                        "[presupuesto tics] residente {} · congelado {} · trabajo {} (page cache {} · disco {})",
                        budget::fmt_bytes(b.resident_bytes),
                        budget::fmt_bytes(b.frozen_extra_bytes),
                        budget::fmt_bytes(b.working_bytes),
                        budget::fmt_bytes(b.working_cached_bytes),
                        budget::fmt_bytes(b.working_streamed_bytes),
                    );
                }
                if let Some(arch) = &report.architecture {
                    let declared = arch
                        .get("declared_bytes_per_token")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    let computed = arch
                        .get("computed_bytes_per_token")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(0);
                    println!(
                        "[manifiesto] activos {} por token · declarados {} · {}",
                        budget::fmt_bytes(computed),
                        budget::fmt_bytes(declared),
                        if arch
                            .get("consistent")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false)
                        {
                            "coherente"
                        } else {
                            "INCOHERENTE"
                        }
                    );
                }
                if let Some(plan) = &report.plan {
                    println!(
                        "[presupuesto] techo {} · residente {} · page cache {} · disco {}",
                        budget::fmt_bytes(plan.budget_bytes),
                        budget::fmt_bytes(plan.resident_bytes),
                        budget::fmt_bytes(plan.file_cached_bytes),
                        budget::fmt_bytes(plan.file_streamed_bytes),
                    );
                }
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(2)
        }
    }
}

fn run_prompt(
    session: &mut ChatSession,
    prompt: &str,
    opts: &GenOptions,
) -> cabrita::error::Result<(String, TurnMetrics)> {
    session.reset();
    session.respond(prompt, opts, |_| {})
}

fn cmd_tics(args: TicsArgs) -> ExitCode {
    let cfg = operator_config(args.normal, args.anomalous);
    if let Err(e) = cfg.validate() {
        eprintln!("error: {e}");
        return ExitCode::from(2);
    }
    let log_path = if args.log || args.log_file.is_some() {
        Some(args.log_file.clone().unwrap_or_else(|| match &args.model {
            Some(model) => SessionLog::path_for_model(model),
            None => SessionLog::default_path(),
        }))
    } else {
        None
    };

    if let Some(model_path) = &args.model {
        let mut session = match open_session(model_path, args.ctx, None, false) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(2);
            }
        };
        if args.backend == "vulkan" {
            match session.model.enable_vulkan(args.vulkan_cache_mb) {
                Ok(info) => eprintln!(
                    "backend: Vulkan · {} · {} · caché {} MB",
                    info.name, info.device_type, args.vulkan_cache_mb
                ),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            }
        }
        session.model.set_expert_cache_mb(args.expert_cache_mb);
        let tic_controls = match args.tic_controls.controls() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(2);
            }
        };
        if let Err(e) = session.model.start_tics(cfg.clone(), log_path.clone()) {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
        let opts = GenOptions {
            max_tokens: args.max_tokens,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            seed: 42,
            stream: false,
        };
        let baseline = if args.verify_reversal {
            match run_prompt(&mut session, &args.prompt, &opts) {
                Ok(v) => Some(v),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            }
        } else {
            None
        };
        let mut tic_reports: Vec<TicReport> = Vec::new();
        if !tic_controls.is_empty() {
            match apply_tic_controls(
                &session.model,
                &tic_controls,
                args.ctx,
                args.expert_cache_mb,
                args.ram_budget_mb,
            ) {
                Ok(reports) => tic_reports = reports,
                Err(e) => {
                    let code = if is_budget_error(&e) { 3 } else { 2 };
                    eprintln!("error: {e}");
                    return ExitCode::from(code);
                }
            }
        }
        let tic_budget = if args.ram_budget_mb > 0 && !tic_controls.is_empty() {
            match session.model.enforce_tic_budget(
                args.ctx,
                args.expert_cache_mb,
                args.ram_budget_mb,
            ) {
                Ok(plan) => Some(plan),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(3);
                }
            }
        } else {
            session
                .model
                .current_tic_budget(args.ctx, args.expert_cache_mb, args.ram_budget_mb)
                .ok()
        };
        let (response, metrics) = match run_prompt(&mut session, &args.prompt, &opts) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(2);
            }
        };
        let state_with_tics = session.model.tic_state();
        let mut reversal: Option<serde_json::Value> = None;
        if let Some((base_text, _)) = &baseline {
            if let Err(e) = session.model.revert_tics() {
                eprintln!("error: {e}");
                return ExitCode::from(2);
            }
            let (reverted, _) = match run_prompt(&mut session, &args.prompt, &opts) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            };
            let reversible = *base_text == reverted;
            let tic_changed_output = *base_text != response;
            reversal = Some(serde_json::json!({
                "baseline": base_text,
                "with_tics": &response,
                "reverted": reverted,
                "reversible": reversible,
                "tic_changed_output": tic_changed_output,
                "state_after_revert": session.model.tic_state(),
            }));
        }
        let tracker = session.model.take_tics();
        let transitions = tracker.map(|t| t.into_transitions()).unwrap_or_default();
        let actions = session.model.tics_actions();
        if args.json {
            print_json(&serde_json::json!({
                "config": cfg,
                "response": response,
                "metrics": metrics,
                "actions": actions,
                "transitions": transitions,
                "tic_state": state_with_tics,
                "tic_reports": tic_reports,
                "tic_budget": tic_budget,
                "reversal": reversal,
                "log": log_path.as_ref().map(|p| p.display().to_string()),
            }));
        } else {
            println!("{response}");
            println!("{}", format_metrics(&metrics));
            println!(
                "tics: {actions} acciones · {} transiciones",
                transitions.len()
            );
            for tr in &transitions {
                println!(
                    "  capa {} {} → {} · {:.1} tics/s · {}",
                    tr.layer,
                    tr.from.as_str(),
                    tr.to.as_str(),
                    tr.tics_per_s,
                    tr.action
                );
            }
            for report in &tic_reports {
                println!("{}", report.message);
            }
            if let Some(b) = &tic_budget {
                println!(
                    "presupuesto tics: residente {} · congelado {} · trabajo {} (page cache {} · disco {})",
                    budget::fmt_bytes(b.resident_bytes),
                    budget::fmt_bytes(b.frozen_extra_bytes),
                    budget::fmt_bytes(b.working_bytes),
                    budget::fmt_bytes(b.working_cached_bytes),
                    budget::fmt_bytes(b.working_streamed_bytes),
                );
            }
            if let Some(r) = &reversal {
                println!(
                    "reversibilidad: {}",
                    if !r["reversible"].as_bool().unwrap_or(false) {
                        "FALLA"
                    } else if r["tic_changed_output"].as_bool().unwrap_or(false) {
                        "OK (revierte al baseline; con tics cambió la salida)"
                    } else {
                        "OK (idéntica sin tics)"
                    }
                );
            }
            if let Some(path) = &log_path {
                println!("log: {}", path.display());
            }
        }
        return ExitCode::SUCCESS;
    }

    if !args
        .tic_controls
        .controls()
        .map(|c| c.is_empty())
        .unwrap_or(false)
    {
        eprintln!("error: los flags --tics-* necesitan --model");
        return ExitCode::from(2);
    }

    // Demostración sintética: 1/s (normal), 8/s (histéresis), 25/s (anómalo)
    // y después inactividad para forzar el offload.
    let mut tracker = match TicsTracker::new(cfg.clone(), 1) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    let start = Instant::now();
    let mut samples = Vec::new();
    for second in 0..8u64 {
        let count = match second {
            0 | 1 => 1,
            2 | 3 => 8,
            4 | 5 => 25,
            _ => 0,
        };
        let now = start + Duration::from_secs(second);
        let transition = if count > 0 {
            tracker.record(0, count, now)
        } else {
            tracker.tick(0, now)
        };
        samples.push((second, count, tracker.rate(0, now), tracker.state(0)));
        let _ = transition;
    }
    let transitions = tracker.transitions().to_vec();
    if let Some(path) = &log_path {
        if let Err(e) = write_demo_log(path, &transitions) {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    }
    if args.json {
        print_json(&serde_json::json!({
            "config": cfg,
            "samples": samples.iter().map(|(s, c, r, st)| serde_json::json!({
                "second": s,
                "activations": c,
                "tics_per_s": r,
                "state": st.as_str(),
            })).collect::<Vec<_>>(),
            "transitions": transitions,
            "log": log_path.as_ref().map(|p| p.display().to_string()),
        }));
    } else {
        println!(
            "tics: normal {}/s · anómalo {}/s · ventana {} ms",
            cfg.tics_normal, cfg.tics_anomalous, cfg.window_ms
        );
        for (second, count, rate, state) in &samples {
            println!(
                "  t={second}s · {count:>2} activaciones · {rate:>5.1}/s · {}",
                state.as_str()
            );
        }
        println!("transiciones: {}", transitions.len());
        for tr in &transitions {
            println!(
                "  capa {} {} → {} · {:.1} tics/s · {}",
                tr.layer,
                tr.from.as_str(),
                tr.to.as_str(),
                tr.tics_per_s,
                tr.action
            );
        }
        if let Some(path) = &log_path {
            println!("log: {}", path.display());
        }
    }
    ExitCode::SUCCESS
}

fn cmd_vulkan(args: VulkanArgs) -> ExitCode {
    if args.selftest {
        match cabrita::vulkan::selftest() {
            Ok((info, rows)) => {
                if args.json {
                    print_json(&serde_json::json!({
                        "adapter": info,
                        "checks": rows,
                    }));
                } else {
                    println!(
                        "Vulkan: {} · {} · {}",
                        info.name, info.backend, info.device_type
                    );
                    for row in &rows {
                        println!(
                            "  {:<4} {}x{} · max_abs={:.3e} · max_rel={:.3e} · {}",
                            row.quant,
                            row.rows,
                            row.cols,
                            row.max_abs_diff,
                            row.max_rel_diff,
                            if row.ok { "OK" } else { "FALLA" }
                        );
                    }
                }
                if rows.iter().all(|r| r.ok) {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::from(1)
                }
            }
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::from(2)
            }
        }
    } else {
        match cabrita::vulkan::probe() {
            Ok(info) => {
                if args.json {
                    print_json(&serde_json::to_value(&info).unwrap_or_default());
                } else {
                    println!("adaptador: {}", info.name);
                    println!(
                        "backend: {} · tipo: {} · driver: {} {}",
                        info.backend, info.device_type, info.driver, info.driver_info
                    );
                    println!(
                        "límites: storage {:.1} MB · buffer {:.1} MB",
                        info.max_storage_buffer as f64 / (1024.0 * 1024.0),
                        info.max_buffer as f64 / (1024.0 * 1024.0)
                    );
                }
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::from(2)
            }
        }
    }
}

fn cmd_serve(args: ServeArgs) -> ExitCode {
    let opts = ServeOptions {
        models: args.models,
        addr: args.addr,
        ctx: args.ctx,
        worlds: args.worlds,
        api_key: args.api_key,
        verify_payload: !args.no_verify_payload,
        tls_cert: args.tls_cert,
        tls_key: args.tls_key,
        memory: args.memory,
        no_memory: args.no_memory,
    };
    match serve(opts) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(2)
        }
    }
}

fn cmd_tokenize(args: TokenizeArgs) -> ExitCode {
    let verify = !args.no_verify_payload;
    let model = match OlmoeModel::open_with_verify(&args.file, verify, verify) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    let text = match (&args.text, &args.text_file) {
        (Some(t), _) => t.clone(),
        (None, Some(p)) => match std::fs::read_to_string(p) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("error: no se puede leer {}: {e}", p.display());
                return ExitCode::from(2);
            }
        },
        (None, None) => {
            eprintln!("error: indica --text o --text-file");
            return ExitCode::from(2);
        }
    };
    let ids = model.tokenizer.encode(&text);
    if args.json {
        print_json(&serde_json::json!({
            "tokens": ids.len(),
            "ids": ids,
            "text": text,
        }));
    } else {
        println!("{} tokens", ids.len());
        for id in &ids {
            println!("{id:>7} {:?}", model.tokenizer.decode(&[*id]));
        }
    }
    ExitCode::SUCCESS
}

fn cmd_parity(args: ParityArgs) -> ExitCode {
    let verify = !args.no_verify_payload;
    let mut model = match OlmoeModel::open_with_verify(&args.file, verify, verify) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    let text = args.text.clone().unwrap_or_default();
    let report = match (&args.ids, args.max_tokens) {
        (Some(path), _) => std::fs::read_to_string(path)
            .map_err(|e| {
                cabrita::error::Error::new(format!("no se puede leer {}: {e}", path.display()))
            })
            .and_then(|raw| {
                serde_json::from_str::<Vec<u32>>(&raw).map_err(|e| {
                    cabrita::error::Error::new(format!("ids inválidos en {}: {e}", path.display()))
                })
            })
            .and_then(|ids| {
                token_probs_tokens(&mut model, ids, args.ctx, args.top_k, args.positions, "")
            }),
        (None, n) if n > 0 => greedy(&mut model, &text, args.ctx, args.top_k, n),
        (None, _) => token_probs(&mut model, &text, args.ctx, args.top_k, args.positions),
    };
    let report = match report {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    if args.json {
        print_json(&serde_json::to_value(&report).unwrap_or_default());
        return ExitCode::SUCCESS;
    }
    println!(
        "prompt: {} tokens · {}",
        report.prompt_tokens.len(),
        report.prompt_text.escape_debug()
    );
    for pos in &report.positions {
        match pos.target {
            Some(target) => println!(
                "pos {} → target {} {:?}",
                pos.position,
                target,
                model.tokenizer.decode(&[target])
            ),
            None => println!("pos {} → fin del prompt", pos.position),
        }
        for t in &pos.top {
            println!(
                "   {:>7} {:>5} {:>10.4} {:?}",
                t.id, t.id, t.logprob, t.token
            );
        }
    }
    if !report.continuation.is_empty() {
        println!("continuación:");
        for t in &report.continuation {
            println!("   {:>7} {:>10.4} {:?}", t.id, t.logprob, t.token);
        }
        println!("texto: {}", report.continuation_text.escape_debug());
    }
    ExitCode::SUCCESS
}

fn cmd_eval(args: EvalArgs) -> ExitCode {
    match args.command {
        EvalCommand::Perplexity {
            file,
            text,
            ids,
            text_bytes,
            ctx,
            skip_first,
            no_verify_payload,
            json,
        } => {
            let verify = !no_verify_payload;
            let mut model = match OlmoeModel::open_with_verify(&file, verify, verify) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            };
            let result = match (&text, &ids) {
                (Some(text), _) => match std::fs::read_to_string(text) {
                    Ok(corpus) => {
                        let bytes = if text_bytes == 0 {
                            corpus.len()
                        } else {
                            text_bytes
                        };
                        let tokens = model.tokenizer.encode(&corpus);
                        perplexity_tokens_window(&mut model, &tokens, ctx, skip_first, bytes)
                    }
                    Err(e) => {
                        eprintln!("error: no se puede leer {}: {e}", text.display());
                        return ExitCode::from(2);
                    }
                },
                (None, Some(ids_path)) => match std::fs::read_to_string(ids_path) {
                    Ok(raw) => match serde_json::from_str::<Vec<u32>>(&raw) {
                        Ok(tokens) => perplexity_tokens_window(
                            &mut model, &tokens, ctx, skip_first, text_bytes,
                        ),
                        Err(e) => {
                            eprintln!("error: ids inválidos en {}: {e}", ids_path.display());
                            return ExitCode::from(2);
                        }
                    },
                    Err(e) => {
                        eprintln!("error: no se puede leer {}: {e}", ids_path.display());
                        return ExitCode::from(2);
                    }
                },
                (None, None) => {
                    eprintln!("error: indica --text o --ids");
                    return ExitCode::from(2);
                }
            };
            match result {
                Ok(report) => {
                    if json {
                        print_json(&serde_json::to_value(&report).unwrap_or_default());
                    } else {
                        println!(
                            "perplejidad: {:.4} · {} tokens · densidad {} · {}",
                            report.perplexity, report.tokens, report.density, report.model
                        );
                        if !report.chunk_ppl.is_empty() {
                            let partes: Vec<String> = report
                                .chunk_ppl
                                .iter()
                                .enumerate()
                                .map(|(i, p)| format!("[{}]{p:.4}", i + 1))
                                .collect();
                            println!("por trozo: {}", partes.join(" "));
                        }
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::from(2)
                }
            }
        }
        EvalCommand::Qa {
            file,
            data,
            ctx,
            no_verify_payload,
            json,
        } => {
            let verify = !no_verify_payload;
            let mut model = match OlmoeModel::open_with_verify(&file, verify, verify) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            };
            let raw = match std::fs::read_to_string(&data) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("error: no se puede leer {}: {e}", data.display());
                    return ExitCode::from(2);
                }
            };
            let items: std::result::Result<Vec<QaItem>, _> = raw
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(serde_json::from_str)
                .collect();
            let items = match items {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("error: JSONL inválido en {}: {e}", data.display());
                    return ExitCode::from(2);
                }
            };
            match qa(&mut model, &items, ctx) {
                Ok(report) => {
                    if json {
                        print_json(&serde_json::to_value(&report).unwrap_or_default());
                    } else {
                        println!(
                            "QA: {}/{} ({:.1}%) · densidad {} · {}",
                            report.correct,
                            report.total,
                            report.accuracy * 100.0,
                            report.density,
                            report.model
                        );
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::from(2)
                }
            }
        }
    }
}

fn cmd_world(args: WorldArgs) -> ExitCode {
    match args.command {
        WorldCommand::Backup { worlds, out, json } => {
            match backup_worlds(&worlds, out.as_deref()) {
                Ok(info) => {
                    if json {
                        print_json(&serde_json::to_value(&info).unwrap_or_default());
                    } else {
                        println!(
                            "backup · {} · {} mundos · {} ejemplos · {}",
                            info.backup,
                            info.worlds,
                            info.examples,
                            format_bytes(info.bytes as f64)
                        );
                        println!("manifiesto: {}", info.manifest);
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::from(2)
                }
            }
        }
        WorldCommand::Restore {
            worlds,
            backup,
            checkpoint_dir,
            json,
        } => match restore_worlds(&worlds, &backup, checkpoint_dir.as_deref()) {
            Ok(info) => {
                if json {
                    print_json(&serde_json::to_value(&info).unwrap_or_default());
                } else {
                    println!(
                        "restaurado · {} · {} mundos · {} ejemplos",
                        info.target, info.worlds, info.examples
                    );
                    if let Some(cp) = &info.checkpoint {
                        println!("checkpoint: {cp}");
                    }
                }
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::from(2)
            }
        },
        WorldCommand::Retrain {
            worlds,
            out,
            eval,
            holdout_every,
            json,
        } => match retrain_worlds(&worlds, out.as_deref(), eval, holdout_every) {
            Ok(info) => {
                if json {
                    print_json(&serde_json::to_value(&info).unwrap_or_default());
                } else {
                    println!(
                        "router · {} · {} mundos · {} ejemplos · {}",
                        info.output,
                        info.worlds,
                        info.examples,
                        format_bytes(info.bytes as f64)
                    );
                    if let Some(acc) = info.accuracy {
                        println!(
                            "held-out: {:.1}% ({} train / {} test)",
                            acc * 100.0,
                            info.train_examples.unwrap_or(0),
                            info.test_examples.unwrap_or(0)
                        );
                    }
                    if let Some(cp) = &info.checkpoint {
                        println!("checkpoint: {cp}");
                    }
                }
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::from(2)
            }
        },
    }
}

fn cmd_memory(args: MemoryArgs) -> ExitCode {
    match args.command {
        MemoryCommand::Write { text, memory, json } => {
            let path = match memory::resolve_path(memory.as_deref()) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            };
            let state = match memory::write_text(&path, &text) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            };
            if json {
                print_json(&serde_json::json!({
                    "ok": true,
                    "path": path.display().to_string(),
                    "notes": state.notes.len(),
                    "messages": state.messages.len(),
                    "updated_at": state.updated_at,
                }));
            } else {
                println!(
                    "memoria: {} · {} notas · {} mensajes",
                    path.display(),
                    state.notes.len(),
                    state.messages.len()
                );
            }
            ExitCode::SUCCESS
        }
        MemoryCommand::Show { memory, json } => {
            let path = match memory::resolve_path(memory.as_deref()) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            };
            match memory::load_optional(&path) {
                Ok(state) => {
                    if json {
                        print_json(&serde_json::json!({
                            "path": path.display().to_string(),
                            "exists": path.exists(),
                            "updated_at": state.updated_at,
                            "messages": state.messages.len(),
                            "notes": state.notes.len(),
                            "system": state.system,
                        }));
                    } else if !path.exists() {
                        println!("memoria: {} (no existe)", path.display());
                    } else {
                        println!(
                            "{}",
                            memory::inspect(&path).unwrap_or_else(|e| format!("error: {e}"))
                        );
                    }
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            }
            ExitCode::SUCCESS
        }
        MemoryCommand::Clear { memory, json } => {
            let path = match memory::resolve_path(memory.as_deref()) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            };
            if let Err(e) = memory::clear(&path) {
                eprintln!("error: {e}");
                return ExitCode::from(2);
            }
            if json {
                print_json(
                    &serde_json::json!({"ok": true, "path": path.display().to_string(), "cleared": true}),
                );
            } else {
                println!("memoria borrada: {}", path.display());
            }
            ExitCode::SUCCESS
        }
        MemoryCommand::Path { memory, json } => {
            let path = match memory::resolve_path(memory.as_deref()) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            };
            if json {
                print_json(&serde_json::json!({"path": path.display().to_string()}));
            } else {
                println!("{}", path.display());
            }
            ExitCode::SUCCESS
        }
    }
}

fn cmd_route(args: RouteArgs) -> ExitCode {
    let taxonomy = match WorldTaxonomy::load(&args.worlds) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    let policy = ActivationPolicy {
        threshold: args.threshold,
        max_worlds: args.max_worlds,
        ..Default::default()
    };
    let router = match TinyRouter::train(&taxonomy) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };

    let eval = if args.eval {
        match evaluate_holdout(&taxonomy, args.holdout_every, &policy) {
            Ok(r) => Some(r),
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(2);
            }
        }
    } else {
        None
    };

    let mut activation = None;
    let mut plan_summary = None;
    let mut load_stats: Option<LoadStats> = None;
    let mut unload_stats: Option<LoadStats> = None;

    if let Some(text) = &args.text {
        let act = router.activate(&taxonomy, text, &policy);
        if args.load || args.unload {
            let model = match OlmoeModel::open(&args.file) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            };
            let full_bytes = model.payload_len();
            let plan = match build_plan(
                &taxonomy,
                &act,
                model.routes(),
                model.tensor_infos(),
                model.config().experts,
                full_bytes,
            ) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            };
            if let Some(mask) = &plan.expert_mask {
                let bits = mask.first().copied().unwrap_or(0);
                let n = (0..64).filter(|e| bits & (1u64 << e) != 0).count();
                plan_summary = Some(serde_json::json!({
                    "worlds": plan.worlds.clone(),
                    "routes": plan.routes.clone(),
                    "tensors": plan.tensors.len(),
                    "ranges": plan.ranges.len(),
                    "loaded_bytes": plan.loaded_bytes,
                    "full_bytes": plan.full_bytes,
                    "ratio": plan.ratio(),
                    "expert_mask_layers": mask.len(),
                    "experts_per_layer": n,
                    "incomplete": plan.incomplete,
                    "warning": plan.warning.clone(),
                }));
            } else {
                plan_summary = Some(serde_json::json!({
                    "worlds": plan.worlds.clone(),
                    "routes": plan.routes.clone(),
                    "tensors": plan.tensors.len(),
                    "ranges": plan.ranges.len(),
                    "loaded_bytes": plan.loaded_bytes,
                    "full_bytes": plan.full_bytes,
                    "ratio": plan.ratio(),
                    "incomplete": plan.incomplete,
                    "warning": plan.warning.clone(),
                }));
            }
            load_stats = Some(model.load_plan(&plan));
            if args.unload {
                unload_stats = Some(model.unload_plan(&plan));
            }
        }
        activation = Some(act);
    }

    if args.json {
        let value = serde_json::json!({
            "taxonomy": {
                "worlds": taxonomy.worlds.len(),
                "feature_dim": taxonomy.feature_dim,
            },
            "eval": eval,
            "activation": activation,
            "plan": plan_summary,
            "load": load_stats,
            "unload": unload_stats,
        });
        print_json(&value);
        return ExitCode::SUCCESS;
    }

    if let Some(report) = &eval {
        println!(
            "eval: {}/{} correctos ({:.1}%) · train {} · test {}",
            report.correct,
            report.test_examples,
            report.accuracy * 100.0,
            report.train_examples,
            report.test_examples
        );
        for (world, (ok, total)) in &report.per_world {
            println!("  {world:14} {ok}/{total}");
        }
        for (expected, got, text) in &report.errors {
            println!("  error: esperado {expected}, obtenido {got} · {text:?}");
        }
    }

    if let Some(act) = &activation {
        if let Some(text) = &args.text {
            println!("consulta: {text:?}");
        }
        if act.incomplete {
            println!(
                "modo incompleto: {}",
                act.warning.clone().unwrap_or_default()
            );
        } else {
            for w in &act.worlds {
                println!(
                    "mundo: {:<12} {:<14} prioridad {:>2} · p={:.1}%{}",
                    w.id,
                    w.label,
                    w.priority,
                    w.probability * 100.0,
                    if w.provisional { " · provisional" } else { "" }
                );
            }
            if let Some(w) = &act.warning {
                println!("aviso: {w}");
            }
        }
        println!(
            "candidatos: {}",
            act.probabilities
                .iter()
                .take(4)
                .map(|(id, p)| format!("{id} {:.0}%", p * 100.0))
                .collect::<Vec<_>>()
                .join(" · ")
        );
    }

    if let Some(plan) = &plan_summary {
        println!(
            "plan: {} tensores · {} rangos · {} de {} ({:.1}%){}",
            plan["tensors"],
            plan["ranges"],
            format_bytes(plan["loaded_bytes"].as_f64().unwrap_or(0.0)),
            format_bytes(plan["full_bytes"].as_f64().unwrap_or(0.0)),
            plan["ratio"].as_f64().unwrap_or(0.0) * 100.0,
            plan["experts_per_layer"]
                .as_u64()
                .map(|n| format!(" · {n} expertos por capa"))
                .unwrap_or_default()
        );
    }
    if let Some(load) = &load_stats {
        println!(
            "carga: {} · {} páginas · RSS {} → {} (Δ {}) · {:.0} ms",
            format_bytes(load.bytes as f64),
            load.pages,
            format_bytes(load.rss_before as f64),
            format_bytes(load.rss_after as f64),
            format_signed_bytes(load.rss_delta),
            load.elapsed_ms
        );
    }
    if let Some(unload) = &unload_stats {
        println!(
            "descarga: RSS {} → {} (Δ {}) · {:.0} ms",
            format_bytes(unload.rss_before as f64),
            format_bytes(unload.rss_after as f64),
            format_signed_bytes(unload.rss_delta),
            unload.elapsed_ms
        );
    }
    ExitCode::SUCCESS
}

// ──── F5.5: validador de esquema y gate de calidad ────

/// `cabrita schema`: valida el manifiesto embebido en un `.ukj` contra el
/// esquema de arquitectura (códigos estables `UKJ-SCHEMA-nnn`), con el
/// techo de RAM y el `.subs` opcionales. No verifica el payload (eso es
/// `verify`) ni ejecuta el modelo.
///
/// Códigos de salida: 0 sin errores, 1 hay errores, 2 error de uso/E-S.
fn cmd_schema(args: SchemaArgs) -> ExitCode {
    let opts = schema::Options {
        require_manifest: args.require_manifest,
        ram_budget_mb: args.ram_budget,
        subs: args.subs.clone(),
    };
    let report = match schema::validate_ukj(&args.file, &opts) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    if args.json {
        print_json(&report);
    } else {
        println!("{}", schema::summary(&report));
        for issue in &report.issues {
            println!("  {} {}: {}", issue.code, issue.path, issue.message);
        }
    }
    if report.ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

/// `cabrita gate`: puerta de calidad numérica. Tres métricas —perplejidad,
/// acuerdo top-1 con un maestro y suite QA— contra umbrales configurables.
///
/// Orden de ejecución: (1) esquema del candidato —un manifiesto inválido
/// rechaza antes de medir—, (2) corpus, (3) top-1 del maestro y descarga
/// inmediata, solo sobreviven sus ids; en 13 GB no caben dos modelos de
/// 11,6 GB a la vez—, (4) medición del candidato.
///
/// Códigos de salida: 0 ACEPTADO, 1 RECHAZADO, 2 error de uso/E-S.
fn cmd_gate(args: GateArgs) -> ExitCode {
    let thresholds = gate::Thresholds {
        perplexity_max: args.perplexity_max,
        top1_min: args.top1_min,
        qa_min: args.qa_min,
    };
    if let Err(e) = thresholds.check() {
        eprintln!("error: {e}");
        return ExitCode::from(2);
    }
    let verify = !args.no_verify_payload;
    let opts = schema::Options {
        require_manifest: false,
        ram_budget_mb: args.ram_budget,
        subs: args.subs.clone(),
    };
    let schema_report = match schema::validate_ukj(&args.file, &opts) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    let candidate = args.file.to_string_lossy().into_owned();
    let master_name = args
        .master
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned());
    // Un manifiesto inválido rechaza antes de tocar el modelo.
    if !schema_report.ok {
        let report = gate::evaluate(
            &gate::Measurements::default(),
            &thresholds,
            schema_report,
            &candidate,
            master_name.as_deref(),
            false,
        );
        if args.json {
            print_json(&report);
        } else {
            println!("{}", gate::summary(&report));
        }
        return ExitCode::from(1);
    }

    // Corpus: texto tokenizado con el tokenizador del candidato, o ids ya
    // tokenizados (JSON `Vec<u32>`), la misma tokenización del maestro.
    let mut cand = match OlmoeModel::open_with_verify(&args.file, verify, verify) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    let corpus = if let Some(text) = &args.text {
        let raw = match std::fs::read_to_string(text) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("error: no se puede leer {}: {e}", text.display());
                return ExitCode::from(2);
            }
        };
        match gate::Corpus::from_text(&cand, &raw, args.text_bytes) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(2);
            }
        }
    } else {
        let path = args.ids.as_ref().expect("clap exige --text o --ids");
        let raw = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("error: no se puede leer {}: {e}", path.display());
                return ExitCode::from(2);
            }
        };
        let ids: Vec<u32> = match serde_json::from_str(&raw) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("error: ids inválidos en {}: {e}", path.display());
                return ExitCode::from(2);
            }
        };
        match gate::Corpus::from_ids(ids, String::new(), args.text_bytes) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(2);
            }
        }
    };

    // Suite QA opcional (JSONL: prompt, choices, answer).
    let qa_items: Vec<QaItem> = if let Some(path) = &args.qa {
        let raw = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("error: no se puede leer {}: {e}", path.display());
                return ExitCode::from(2);
            }
        };
        let items: std::result::Result<Vec<QaItem>, _> = raw
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(serde_json::from_str)
            .collect();
        match items {
            Ok(v) => v,
            Err(e) => {
                eprintln!("error: JSONL inválido en {}: {e}", path.display());
                return ExitCode::from(2);
            }
        }
    } else {
        Vec::new()
    };

    // Maestro primero: su top-1 por posición y descarga inmediata. Sin
    // maestro no hay acuerdo que medir y la puerta no puede aceptar.
    let mut master_ids = Vec::new();
    if let Some(master_path) = &args.master {
        let mut master = match OlmoeModel::open_with_verify(master_path, verify, verify) {
            Ok(m) => m,
            Err(e) => {
                eprintln!(
                    "error: no se puede abrir el maestro {}: {e}",
                    master_path.display()
                );
                return ExitCode::from(2);
            }
        };
        master_ids = match gate::master_top1(&mut master, &corpus, args.ctx, None) {
            Ok(ids) => ids,
            Err(e) => {
                eprintln!("error: no se pudo calcular el top-1 del maestro: {e}");
                return ExitCode::from(2);
            }
        };
        drop(master);
    }

    // Medición del candidato (memmap: sin materializar el modelo).
    let measurements = match gate::measure(
        &mut cand,
        &corpus,
        args.ctx,
        args.skip_first,
        &master_ids,
        &qa_items,
    ) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: no se pudo medir el candidato: {e}");
            return ExitCode::from(2);
        }
    };
    let report = gate::evaluate(
        &measurements,
        &thresholds,
        schema_report,
        &candidate,
        master_name.as_deref(),
        true,
    );
    if args.json {
        print_json(&report);
    } else {
        println!("{}", gate::summary(&report));
        for m in &report.metrics {
            let estado = if m.pass { "pasa" } else { "no pasa" };
            match m.value {
                Some(v) => println!("  {}={v:.4} umbral {} · {estado}", m.name, m.threshold),
                None => println!(
                    "  {} sin medir ({}) · {estado}",
                    m.name,
                    m.note.as_deref().unwrap_or("sin nota")
                ),
            }
        }
    }
    if report.accepted() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

/// Ejecuta un subcomando de este mismo binario y devuelve su código de salida,
/// su JSON (si lo imprimió) y su stderr para diagnóstico.
fn correr_subcomando(argv: &[String]) -> (Option<i32>, Option<serde_json::Value>, String) {
    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => return (None, None, format!("no se puede resolver el binario: {e}")),
    };
    match std::process::Command::new(exe).args(argv).output() {
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
            let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
            let json = serde_json::from_str(&stdout).ok();
            (out.status.code(), json, stderr)
        }
        Err(e) => (
            None,
            None,
            format!("no se pudo ejecutar el subcomando: {e}"),
        ),
    }
}

/// Primera línea del stderr, recortada, para caber en la columna de motivos.
fn primera_linea(text: &str) -> String {
    text.lines()
        .next()
        .unwrap_or("")
        .trim()
        .chars()
        .take(120)
        .collect()
}

/// Extrae del JSON de `gate` (o de `schema`) el esquema, sus códigos y los
/// bytes activos por token declarados por la aritmética F5.1.
fn esquema_de(v: &serde_json::Value) -> (bool, Vec<String>, Option<u64>) {
    let ok = v
        .pointer("/schema/ok")
        .or_else(|| v.get("ok"))
        .and_then(|x| x.as_bool())
        .unwrap_or(false);
    let codes = v
        .pointer("/schema/issues")
        .or_else(|| v.get("issues"))
        .and_then(|a| a.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|i| i.get("code").and_then(|c| c.as_str()).map(String::from))
                .collect()
        })
        .unwrap_or_default();
    let bpt = v
        .pointer("/schema/computed_bytes_per_token")
        .or_else(|| v.pointer("/schema/declared_bytes_per_token"))
        .or_else(|| v.get("computed_bytes_per_token"))
        .and_then(|x| x.as_u64());
    (ok, codes, bpt)
}

/// Valor de una métrica con nombre en el array `metrics` de la puerta.
fn metrica(v: &serde_json::Value, nombre: &str) -> Option<f64> {
    v.get("metrics")?
        .as_array()?
        .iter()
        .find(|m| m.get("name").and_then(|n| n.as_str()) == Some(nombre))?
        .get("value")?
        .as_f64()
}

/// `cabrita banco`: banco de arquitecturas candidatas (F5.6 · ISS-42).
///
/// Toma manifiesto + pesos por candidata, construye su `.ukj` y las evalúa a
/// todas sobre el mismo corpus y el mismo hardware: tok/s (mediana de `runs`
/// corridas), RSS pico, Cached, bytes activos por token y la calidad de la
/// puerta F5.5, en una tabla y en un JSON. El esquema y la calidad no se
/// reinventan: salen de `cabrita schema`/`cabrita gate`, y la medición de
/// `cabrita bench`.
///
/// Códigos de salida: 0 todas aceptadas · 1 alguna rechazada (esquema o
/// umbrales) · 2 error de uso, E-S o construcción · 3 alguna candidata no
/// cabe en el techo de RAM.
fn cmd_banco(args: BancoArgs) -> ExitCode {
    // Candidatas: nombre=manifiesto,pesos. Los errores de spec o de lectura
    // del manifiesto son error de uso (2), no una fila de la tabla.
    let mut candidatas = Vec::new();
    for spec in &args.candidatas {
        let mut c = match bank::parse_candidate(spec) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(2);
            }
        };
        if candidatas
            .iter()
            .any(|o: &bank::Candidate| o.name == c.name)
        {
            eprintln!("error: nombre de candidata duplicado: {}", c.name);
            return ExitCode::from(2);
        }
        if let Err(e) = bank::load_manifest(&mut c) {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
        candidatas.push(c);
    }

    // Construcción: un fallo no aborta el banco, pero deja constancia en la
    // fila y en el código de salida (2).
    let mut rows: Vec<bank::Row> = Vec::new();
    let mut construidos: Vec<Option<bank::Build>> = Vec::new();
    let mut error_uso = false;
    for c in &candidatas {
        eprintln!("banco: construyendo {}…", c.name);
        match bank::build(c, &args.out_dir) {
            Ok(b) => {
                rows.push(bank::Row {
                    name: c.name.clone(),
                    ukj: Some(b.path.display().to_string()),
                    ..bank::Row::default()
                });
                construidos.push(Some(b));
            }
            Err(e) => {
                error_uso = true;
                eprintln!("banco: no se pudo construir {}: {e}", c.name);
                rows.push(bank::Row {
                    name: c.name.clone(),
                    note: Some(format!("error de construcción: {e}")),
                    ..bank::Row::default()
                });
                construidos.push(None);
            }
        }
    }

    let comando = std::env::args().collect::<Vec<_>>().join(" ");
    let (cpu, ram_total_mb) = bank::environment();

    for (i, c) in candidatas.iter().enumerate() {
        let Some(b) = &construidos[i] else {
            continue;
        };
        let ukj = b.path.to_string_lossy().into_owned();

        if args.build_only {
            let mut argv = vec!["schema".to_string(), ukj, "--json".to_string()];
            if args.ram_budget_mb > 0 {
                argv.push("--ram-budget".to_string());
                argv.push(args.ram_budget_mb.to_string());
            }
            let (code, v, err) = correr_subcomando(&argv);
            if !matches!(code, Some(0) | Some(1)) {
                error_uso = true;
            }
            match v {
                Some(v) => {
                    let (ok, codes, bpt) = esquema_de(&v);
                    rows[i].schema_ok = ok;
                    rows[i].schema_codes = codes;
                    rows[i].bytes_per_token = bpt;
                    if !ok {
                        rows[i].note = Some("rechazada por el esquema".into());
                    } else {
                        rows[i].note = Some("construida, sin medir (--build-only)".into());
                    }
                }
                None => {
                    rows[i].note = Some(format!(
                        "schema no devolvió JSON (exit {code:?}): {}",
                        primera_linea(&err)
                    ));
                }
            }
            continue;
        }

        // Puerta F5.5: esquema + perplejidad + top-1 + QA, con los mismos
        // umbrales para todas las candidatas.
        let text = args.text.as_ref().expect("clap exige --text");
        let master = args.master.as_ref().expect("clap exige --master");
        let mut argv: Vec<String> = vec![
            "gate".into(),
            ukj.clone(),
            "--text".into(),
            text.to_string_lossy().into_owned(),
            "--master".into(),
            master.to_string_lossy().into_owned(),
            "--ctx".into(),
            args.ctx.to_string(),
            "--perplexity-max".into(),
            args.perplexity_max.to_string(),
            "--top1-min".into(),
            args.top1_min.to_string(),
            "--qa-min".into(),
            args.qa_min.to_string(),
            "--json".into(),
        ];
        if let Some(qa) = &args.qa {
            argv.push("--qa".into());
            argv.push(qa.to_string_lossy().into_owned());
        }
        if args.no_verify_payload {
            argv.push("--no-verify-payload".into());
        }
        eprintln!("banco: evaluando {} en la puerta…", c.name);
        let (code, v, err) = correr_subcomando(&argv);
        if !matches!(code, Some(0) | Some(1)) {
            error_uso = true;
        }
        let Some(v) = v else {
            rows[i].note = Some(format!(
                "la puerta no devolvió JSON (exit {code:?}): {}",
                primera_linea(&err)
            ));
            continue;
        };
        let (ok, codes, bpt) = esquema_de(&v);
        rows[i].schema_ok = ok;
        rows[i].schema_codes = codes;
        rows[i].bytes_per_token = bpt;
        rows[i].accepted = Some(v.get("verdict").and_then(|x| x.as_str()) == Some("accepted"));
        rows[i].perplexity = metrica(&v, "perplexity");
        rows[i].top1 = metrica(&v, "top1");
        rows[i].qa = metrica(&v, "qa");
        if !ok {
            rows[i].note = Some("rechazada por el esquema".into());
            continue;
        }
        if code != Some(0) && code != Some(1) {
            rows[i].note = Some(format!(
                "error de la puerta (exit {code:?}): {}",
                primera_linea(&err)
            ));
            continue;
        }

        // Medición: `runs` corridas de bench con idénticos flags; la fila
        // guarda la mediana y el rango, como en F5.4.
        let mut serie: Vec<f64> = Vec::new();
        let mut rss_mb = 0.0f64;
        let mut cached_bytes: Option<u64> = None;
        let mut techo = false;
        let mut fallo: Option<String> = None;
        for _ in 0..args.runs.max(1) {
            let mut bargv: Vec<String> = vec![
                "bench".into(),
                ukj.clone(),
                "--json".into(),
                "--ctx".into(),
                args.ctx.to_string(),
                "--tokens".into(),
                args.tokens.to_string(),
                "--expert-cache-mb".into(),
                args.expert_cache_mb.to_string(),
                "--prompt".into(),
                args.prompt.clone(),
            ];
            if args.ram_budget_mb > 0 {
                bargv.push("--ram-budget".into());
                bargv.push(args.ram_budget_mb.to_string());
            }
            if args.drop_page_cache {
                bargv.push("--drop-page-cache".into());
            }
            let (bcode, bv, berr) = correr_subcomando(&bargv);
            if bcode == Some(3) {
                techo = true;
                break;
            }
            if bcode == Some(2) || bcode.is_none() {
                error_uso = true;
            }
            if bcode != Some(0) {
                fallo = Some(format!("bench exit {bcode:?}: {}", primera_linea(&berr)));
                break;
            }
            let Some(bv) = bv else {
                fallo = Some(format!("bench no devolvió JSON: {}", primera_linea(&berr)));
                break;
            };
            match bv.pointer("/metrics/tokens_per_s").and_then(|x| x.as_f64()) {
                Some(t) => serie.push(t),
                None => {
                    fallo = Some("bench sin metrics.tokens_per_s".into());
                    break;
                }
            }
            rss_mb = rss_mb.max(
                bv.pointer("/metrics/peak_rss_mb")
                    .and_then(|x| x.as_f64())
                    .unwrap_or(0.0),
            );
            cached_bytes = bv
                .pointer("/memory/cached_bytes")
                .and_then(|x| x.as_u64())
                .or(cached_bytes);
        }
        if techo {
            rows[i].note = Some(format!(
                "no cabe en el techo de RAM ({} MB)",
                args.ram_budget_mb
            ));
        } else if let Some(f) = fallo {
            rows[i].note = Some(f);
        } else {
            rows[i].tok_s = bank::stats(&serie).map(|(m, lo, hi)| [m, lo, hi]);
            rows[i].rss_mb = Some(rss_mb);
            rows[i].cached_bytes = cached_bytes;
        }
    }

    let entorno = bank::Environment {
        cpu: cpu.clone(),
        ram_total_mb,
        drop_page_cache: args.drop_page_cache,
        runs: args.runs.max(1),
        ctx: args.ctx,
        tokens: args.tokens,
    };
    println!(
        "banco: CPU {} · RAM {} MB · ctx {} · {} corrida(s) · page cache purgada: {} · {} candidata(s)",
        if cpu.is_empty() { "desconocido" } else { &cpu },
        ram_total_mb,
        args.ctx,
        entorno.runs,
        if args.drop_page_cache { "sí" } else { "no" },
        rows.len()
    );
    println!("{}", bank::table(&rows));

    let salida = serde_json::json!({
        "command": comando,
        "environment": entorno,
        "build_only": args.build_only,
        "rows": rows,
    });
    if let Some(path) = &args.json {
        let texto = serde_json::to_string_pretty(&salida).unwrap_or_default();
        if let Err(e) = std::fs::write(path, texto) {
            eprintln!("error: no se pudo escribir {}: {e}", path.display());
            return ExitCode::from(2);
        }
    }

    // Precedencia única 2 → 3 → 1 → 0, dentro de `bank::codigo_salida`.
    ExitCode::from(bank::codigo_salida(&rows, error_uso, args.build_only))
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.command {
        Command::Inspect(args) => cmd_inspect(args),
        Command::Verify(args) => cmd_verify(args),
        Command::Subs(args) => cmd_subs(args),
        Command::Chat(args) => cmd_chat(args),
        Command::Tools(args) => cmd_tools(args),
        Command::Bench(args) => cmd_bench(args),
        Command::Budget(args) => cmd_budget(args),
        Command::Loadbench(args) => cmd_loadbench(args),
        Command::Route(args) => cmd_route(args),
        Command::World(args) => cmd_world(args),
        Command::Memory(args) => cmd_memory(args),
        Command::Eval(args) => cmd_eval(args),
        Command::Schema(args) => cmd_schema(args),
        Command::Gate(args) => cmd_gate(args),
        Command::Banco(args) => cmd_banco(args),
        Command::Serve(args) => cmd_serve(args),
        Command::Tics(args) => cmd_tics(args),
        Command::Vulkan(args) => cmd_vulkan(args),
        Command::Parity(args) => cmd_parity(args),
        Command::Tokenize(args) => cmd_tokenize(args),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Taxonomía mínima válida; `layers` controla cuántas capas declara cada
    /// mundo en `experts_by_layer`.
    fn taxonomy_json(arch: &str, layers: usize) -> String {
        let by_layer: Vec<String> = (0..layers).map(|_| "[1, 2]".to_string()).collect();
        format!(
            r#"{{"version":1,"feature_dim":64,"architecture":"{arch}","worlds":[
                {{"id":"codigo","examples":["escribe una función en python","tengo un bug en rust"],
                  "experts_by_layer":[{}]}},
                {{"id":"cocina","examples":["receta de tortilla","cómo hago pan"],
                  "experts_by_layer":[{}]}}
            ]}}"#,
            by_layer.join(","),
            by_layer.join(",")
        )
    }

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("cabrita-tax-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("worlds")).unwrap();
        dir
    }

    /// gpt-oss con `worlds/olmoe.json` presente no debe cargar esa taxonomía
    /// ni abortar ni avisar: arranca con el modelo completo.
    #[test]
    fn gpt_oss_ignora_taxonomia_olmoe_por_defecto() {
        let dir = temp_dir("gpt-oss-default");
        std::fs::write(dir.join("worlds/olmoe.json"), taxonomy_json("olmoe", 16)).unwrap();

        assert!(find_taxonomy_in(&dir, "gpt-oss").is_none());
        let router = ChatRouter::load_in(&dir, None, &[], "gpt-oss", 24, 32).unwrap();
        assert!(router.is_none(), "gpt-oss no debe usar la taxonomía OLMoE");

        // OLMoE sí encuentra la suya.
        assert!(find_taxonomy_in(&dir, "olmoe").is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// La validación de capas sigue viva cuando la taxonomía se pasa a mano.
    #[test]
    fn taxonomia_explicita_incompatible_falla() {
        let dir = temp_dir("explicita");
        let olmoe = dir.join("worlds/olmoe.json");
        std::fs::write(&olmoe, taxonomy_json("olmoe", 16)).unwrap();

        let err = match ChatRouter::load_in(&dir, Some(&olmoe), &[], "gpt-oss", 24, 32) {
            Err(e) => e,
            Ok(_) => panic!("una taxonomía OLMoE no debe aceptarse para gpt-oss"),
        };
        assert!(
            err.contains("arquitectura") || err.contains("capas"),
            "mensaje inesperado: {err}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// La taxonomía embebida manda sobre `worlds/<arch>.json`: mismo modelo,
    /// distinto fichero externo, y debe ganar la del contenedor.
    #[test]
    fn taxonomia_embebida_gana_a_la_externa() {
        let dir = temp_dir("embebida");
        std::fs::write(
            dir.join("worlds/gpt-oss.json"),
            taxonomy_json("gpt-oss", 24),
        )
        .unwrap();
        let external = WorldTaxonomy::load(&dir.join("worlds/gpt-oss.json")).unwrap();
        let mut embedded = external.clone();
        embedded.worlds[0].id = "embebido".into();
        embedded.worlds[1].id = "embebido2".into();
        let value = serde_json::to_value(&embedded.worlds).unwrap();
        let entry = cabrita::format::EmbeddedWorlds {
            id: "gpt-oss".into(),
            architecture: "gpt-oss".into(),
            feature_dim: embedded.feature_dim,
            version: embedded.version,
            checksum: cabrita::format::canonical_checksum(&value).unwrap(),
            worlds: value,
        };
        let router = ChatRouter::load_in(&dir, None, &[entry], "gpt-oss", 24, 32)
            .unwrap()
            .expect("debe cargar la taxonomía embebida");
        let ids: Vec<&str> = router
            .taxonomy
            .worlds
            .iter()
            .map(|w| w.id.as_str())
            .collect();
        assert_eq!(ids, vec!["embebido", "embebido2"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Si existe worlds/<arch>.json, gpt-oss usa su propia taxonomía.
    #[test]
    fn gpt_oss_usa_su_taxonomia_cuando_existe() {
        let dir = temp_dir("gpt-oss-propia");
        std::fs::write(
            dir.join("worlds/gpt-oss.json"),
            taxonomy_json("gpt-oss", 24),
        )
        .unwrap();
        let router = ChatRouter::load_in(&dir, None, &[], "gpt-oss", 24, 32)
            .expect("la taxonomía propia es válida");
        assert!(router.is_some(), "debe cargar worlds/gpt-oss.json");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
