use std::fs;

use serde_json::{json, Value};

use crate::reader::UkjFile;
use crate::subs::SubsStatus;

fn fmt_bytes(n: u64) -> String {
    let units = ["B", "KB", "MB", "GB", "TB"];
    let mut value = n as f64;
    for u in units {
        if value < 1024.0 || u == "TB" {
            return if u == "B" {
                format!("{n} B")
            } else {
                format!("{value:.2} {u}")
            };
        }
        value /= 1024.0;
    }
    format!("{n} B")
}

fn human(n: u64) -> String {
    fmt_bytes(n)
}

pub fn inspect_report(ukj: &UkjFile, deep: bool, subs: Option<&SubsStatus>) -> Value {
    let h = &ukj.header;
    let total_parts = h.partes.unwrap_or(1);

    // Para modelos sharded, agrega conteos globales desde todas las partes.
    let (tensor_count, route_count, subs_count) = if total_parts > 1 {
        match crate::reader::discover_part_paths(ukj.path(), total_parts) {
            Ok(paths) => {
                let mut tensor_names: std::collections::HashSet<String> =
                    std::collections::HashSet::new();
                let mut route_ids: std::collections::HashSet<String> =
                    std::collections::HashSet::new();
                let mut nsubs: usize = 0;
                let mut ok_all = true;
                for p in paths {
                    match UkjFile::open(&p, false, false) {
                        Ok(part) => {
                            for t in &part.header.tensors {
                                tensor_names.insert(t.name.clone());
                                nsubs += t.subs.len();
                            }
                            for r in &part.header.routes {
                                route_ids.insert(r.id.clone());
                            }
                        }
                        Err(_) => {
                            ok_all = false;
                        }
                    }
                }
                if ok_all {
                    (tensor_names.len(), route_ids.len(), nsubs)
                } else {
                    let nsubs_primary: usize = h.tensors.iter().map(|t| t.subs.len()).sum();
                    (h.tensors.len(), h.routes.len(), nsubs_primary)
                }
            }
            Err(_) => {
                let nsubs_primary: usize = h.tensors.iter().map(|t| t.subs.len()).sum();
                (h.tensors.len(), h.routes.len(), nsubs_primary)
            }
        }
    } else {
        let nsubs_primary: usize = h.tensors.iter().map(|t| t.subs.len()).sum();
        (h.tensors.len(), h.routes.len(), nsubs_primary)
    };

    let size = fs::metadata(ukj.path()).map(|m| m.len()).unwrap_or(0);
    let ok = match subs {
        Some(s) => s.ok,
        None => true,
    };

    let mut report = serde_json::json!({
        "file": ukj.path().display().to_string(),
        "size": human(size),
        "size_bytes": size,
        "format": h.format,
        "version": h.version,
        "model_id": h.model.id,
        "partes": h.partes,
        "parte": h.parte,
        "tensor_count": tensor_count,
        "tensors_count": tensor_count,
        "route_count": route_count,
        "routes_count": route_count,
        "subs_count": subs_count,
        "subparameter_count": subs_count,
        "densities_count": h.densities.allowed.len(),
        "operators_count": h.operators.len(),
        "tensor_count": tensor_count,
        "payload_bytes": ukj.container.payload_len,
        "checks": {
            "magic": true,
            "version": true,
            "header_json": true,
            "header_sha256": true,
            "operators": true,
            "densities": true,
            "trailer": true,
            "payload_sha256": deep,
        },
        "message": if ok { "contenedor UKJ válido" } else { "el .subs no es válido" },
    });
    if let Some(s) = subs {
        report["subs"] = serde_json::to_value(s).unwrap_or(Value::Null);
    }
    report
}
pub fn verify_report(ukj: &UkjFile, deep: bool, subs: Option<&SubsStatus>) -> Value {
    let h = &ukj.header;
    let total_parts = h.partes.unwrap_or(1);
    let (tensor_count, route_count) = if total_parts > 1 {
        match crate::reader::discover_part_paths(ukj.path(), total_parts) {
            Ok(paths) => {
                let mut tensor_names: std::collections::HashSet<String> =
                    std::collections::HashSet::new();
                let mut route_ids: std::collections::HashSet<String> =
                    std::collections::HashSet::new();
                let mut ok_all = true;
                for p in paths {
                    match UkjFile::open(&p, false, false) {
                        Ok(part) => {
                            for t in &part.header.tensors {
                                tensor_names.insert(t.name.clone());
                            }
                            for r in &part.header.routes {
                                route_ids.insert(r.id.clone());
                            }
                        }
                        Err(_) => {
                            ok_all = false;
                        }
                    }
                }
                if ok_all {
                    (tensor_names.len(), route_ids.len())
                } else {
                    (h.tensors.len(), h.routes.len())
                }
            }
            Err(_) => (h.tensors.len(), h.routes.len()),
        }
    } else {
        (h.tensors.len(), h.routes.len())
    };

    let ok_subs = subs.map(|s| s.ok).unwrap_or(true);
    let ok = ok_subs;
    json!({
        "ok": ok,
        "file": ukj.path().display().to_string(),
        "model_id": h.model.id,
        "tensor_count": tensor_count,
        "route_count": route_count,
        "payload_bytes": ukj.container.payload_len,
        "checks": {
            "magic": true,
            "version": true,
            "header_json": true,
            "header_sha256": true,
            "trailer": true,
            "payload_sha256": deep,
            "subs": ok_subs,
        },
        "message": if ok { "UKJ válido" } else { "el .subs no es válido" },
    })
}

pub fn format_summary(report: &Value, show_tensors: bool) -> String {
    let mut out = String::new();
    let version = report.get("version").and_then(|v| v.as_u64()).unwrap_or(0);
    let model = report
        .get("model_id")
        .and_then(|v| v.as_str())
        .unwrap_or("?");
    let quant = report
        .get("quantization")
        .and_then(|v| v.as_str())
        .unwrap_or("?");
    let tensors = report
        .get("tensor_count")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let params = report
        .get("parameter_count")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    out.push_str(&format!(
        "UKJ v{version} · {model} · {quant} · {tensors} tensores · {params} parámetros\n"
    ));
    let payload = report
        .get("payload_bytes")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let sha = report
        .get("payload_sha256")
        .and_then(|v| v.as_str())
        .unwrap_or("?");
    out.push_str(&format!("payload {} · sha256 {sha}\n", fmt_bytes(payload)));
    if let Some(partes) = report.get("partes").and_then(|v| v.as_u64()) {
        if partes > 1 {
            let parte = report.get("parte").and_then(|v| v.as_u64()).unwrap_or(0);
            out.push_str(&format!("parte {parte}/{partes} (sharding v2)\n"));
        }
    }
    let routes = report
        .get("route_count")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let density = report
        .get("default_density")
        .and_then(|v| v.as_str())
        .unwrap_or("?");
    let nsubs = report
        .get("subparameter_count")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let ops = report
        .get("operators")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        })
        .unwrap_or_default();
    out.push_str(&format!(
        "rutas: {routes} · operadores: {ops} · densidad: {density} · subparámetros: {nsubs}\n"
    ));
    let deep = report
        .get("checks")
        .and_then(|c| c.get("payload_sha256"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    out.push_str(&format!(
        "checks: cabecera OK · trailer OK · payload {}\n",
        if deep { "OK" } else { "omitido" }
    ));

    if show_tensors {
        if let Some(list) = report
            .get("header")
            .and_then(|h| h.get("tensors"))
            .and_then(|t| t.as_array())
        {
            out.push_str(&format!(
                "\n{:<44} {:<6} {:<22} {:>12} {:>5} {:<12} densidad\n",
                "tensor", "tipo", "dims", "bytes", "subs", "ruta"
            ));
            for t in list {
                let name = t.get("name").and_then(|v| v.as_str()).unwrap_or("?");
                let ty = t.get("type").and_then(|v| v.as_str()).unwrap_or("?");
                let dims = t
                    .get("dims")
                    .and_then(|v| v.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|v| v.as_u64())
                            .map(|v| v.to_string())
                            .collect::<Vec<_>>()
                            .join("x")
                    })
                    .unwrap_or_default();
                let nbytes = t.get("nbytes").and_then(|v| v.as_u64()).unwrap_or(0);
                let nsubs = t
                    .get("subs")
                    .and_then(|v| v.as_array())
                    .map(|a| a.len())
                    .unwrap_or(0);
                let route = t.get("route").and_then(|v| v.as_str()).unwrap_or("");
                let density = t.get("density").and_then(|v| v.as_str()).unwrap_or("");
                out.push_str(&format!(
                    "{:<44} {:<6} {:<22} {:>12} {:>5} {:<12} {}\n",
                    truncate(name, 44),
                    ty,
                    truncate(&dims, 22),
                    nbytes,
                    nsubs,
                    truncate(route, 12),
                    density
                ));
            }
        }
    }

    if let Some(subs) = report.get("subs").filter(|v| v.is_object()) {
        let status = subs.get("status").and_then(|v| v.as_str()).unwrap_or("?");
        let path = subs.get("path").and_then(|v| v.as_str()).unwrap_or("");
        out.push_str(&format!("\n.subs: {status} · {path}\n"));
        if let Some(msg) = subs.get("message").and_then(|v| v.as_str()) {
            out.push_str(&format!("  {msg}\n"));
        }
    }
    out
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        s.chars().take(n.saturating_sub(1)).collect::<String>() + "…"
    }
}
