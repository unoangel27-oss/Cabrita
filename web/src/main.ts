import "./style.css";

type Density = {
  code: string;
  subsPerTensor: number;
  totalSubs: number;
  note: string;
};

const densities: Density[] = [
  { code: "p1_p", subsPerTensor: 1, totalSubs: 195, note: "Base: 1 subparámetro por tensor." },
  { code: "p2_p", subsPerTensor: 2, totalSubs: 390, note: "Más granularidad, mismo payload." },
  { code: "p3_p", subsPerTensor: 3, totalSubs: 585, note: "Buen equilibrio para pruebas." },
  { code: "p4_p", subsPerTensor: 4, totalSubs: 780, note: "Más metadatos, sin cambio de pesos." },
  { code: "p5_p", subsPerTensor: 5, totalSubs: 975, note: "Útil para partición fina." },
  { code: "p6_p", subsPerTensor: 6, totalSubs: 1170, note: "Incrementa índice de subparámetros." },
  { code: "p7_p", subsPerTensor: 7, totalSubs: 1365, note: "Límite alto de fase 1." },
  { code: "p8_p", subsPerTensor: 8, totalSubs: 1560, note: "Techo oficial por costo (D55)." },
];

const app = document.querySelector<HTMLDivElement>("#app");
if (!app) throw new Error("#app not found");

app.innerHTML = `
  <div class="bg-grid" aria-hidden="true"></div>
  <header class="site-header container">
    <a class="brand" href="#top" aria-label="Cabrita inicio">
      <span class="brand-mark">UKJ</span>
      <span class="brand-wordmark">Cabrita</span>
    </a>
    <nav class="nav" aria-label="Principal">
      <a href="#que-es">Qué es</a>
      <a href="#demo">Demo</a>
      <a href="#inicio">Inicio rápido</a>
      <a href="#estado">Estado</a>
      <a class="btn btn-small btn-ghost" href="https://github.com/unoangel27-oss/Cabrita" target="_blank" rel="noreferrer">GitHub</a>
    </nav>
  </header>

  <main id="top">
    <section class="hero container">
      <div class="hero-copy">
        <p class="eyebrow">Formato UKJ · Runtime Cabrita · Local-first</p>
        <h1>Modelos locales con <span class="accent">subparámetros</span>, mundos y control real.</h1>
        <p class="lede">
          <strong>UKJ</strong> (<code>.ukj</code>) es un contenedor de modelos con checksums, metadatos,
          sharding y densidad <code>p_p</code>. <strong>Cabrita</strong> es el runtime nativo en Rust:
          mmap, inferencia CPU/Vulkan, router de mundos, operadores auditables y API compatible con OpenAI.
        </p>
        <div class="actions">
          <a class="btn btn-primary" href="https://github.com/unoangel27-oss/Cabrita" target="_blank" rel="noreferrer">Ver repositorio</a>
          <a class="btn btn-ghost" href="#demo">Explorar demo</a>
        </div>
        <div class="stats" role="list" aria-label="Resumen">
          <div class="stat" role="listitem"><span class="stat-v">MIT</span><span class="stat-k">Licencia</span></div>
          <div class="stat" role="listitem"><span class="stat-v">CPU + Vulkan</span><span class="stat-k">Inferencia</span></div>
          <div class="stat" role="listitem"><span class="stat-v">OpenAI API</span><span class="stat-k"><code>/v1/chat/completions</code></span></div>
          <div class="stat" role="listitem"><span class="stat-v">95.8%</span><span class="stat-k">Router held-out</span></div>
        </div>
      </div>
      <div class="hero-panel" aria-label="Estructura UKJ">
        <div class="panel-card">
          <div class="panel-title">
            <span>Estructura <code>.ukj</code></span>
            <span class="pill">v1</span>
          </div>
          <div class="ukj-stack">
            <div class="ukj-block b-head"><span>Header JSON</span><small>magic · versión · checksums</small></div>
            <div class="ukj-block b-pay"><span>Payload</span><small>tensores mmap · alineación 64</small></div>
            <div class="ukj-block b-subs"><span>Subparámetros <code>p_p</code></span><small>índice estructural, sin tocar pesos</small></div>
            <div class="ukj-block b-world"><span>Rutas / Mundos</span><small>router tiny · carga lazy</small></div>
            <div class="ukj-block b-ops"><span>Operadores</span><small>tics · stop-subparameter · continue parameter</small></div>
            <div class="ukj-block b-tail"><span>Trailer</span><small>SHA-256 del archivo</small></div>
          </div>
          <p class="panel-note">Un archivo = un modelo. También soporta sharding en partes válidas <code>.part{k}of{n}.ukj</code>.</p>
        </div>
      </div>
    </section>

    <section id="que-es" class="section container">
      <div class="section-head">
        <p class="eyebrow">Concepto</p>
        <h2>Dos piezas, un mismo objetivo</h2>
        <p class="section-lede">UKJ define el formato. Cabrita lo ejecuta localmente, con integridad verificable y control operativo.</p>
      </div>
      <div class="grid two">
        <article class="card">
          <div class="card-tag">Formato</div>
          <h3>UKJ</h3>
          <p>Contenedor para modelos con parámetros, subparámetros, rutas/mundos, operadores, densidades y metadatos.</p>
          <ul class="checklist">
            <li>Cabecera y trailer con SHA-256</li>
            <li>Payload con offsets alineados a 64</li>
            <li>Subparámetros <code>.subs</code> regenerables</li>
            <li>Densidades <code>p1_p</code>…<code>p8_p</code> oficiales</li>
          </ul>
        </article>
        <article class="card">
          <div class="card-tag">Runtime</div>
          <h3>Cabrita</h3>
          <p>Runtime nativo en Rust, offline y sin telemetría. Carga por mmap y expone chat, evaluación y servidor HTTP.</p>
          <ul class="checklist">
            <li>CPU por defecto, Vulkan opcional</li>
            <li>Router de 8 mundos con fallback seguro</li>
            <li>Tics y <code>stop-subparameter</code> auditables</li>
            <li>Servidor OpenAI-compatible + GUI embebida</li>
          </ul>
        </article>
      </div>
    </section>

    <section id="demo" class="section container">
      <div class="section-head">
        <p class="eyebrow">Demo interactiva</p>
        <h2>Calculadora de densidad <code>p_p</code></h2>
        <p class="section-lede"><code>p_p</code> mide subparámetros por parámetro, no bits. En OLMoE q2_K, el payload se mantiene igual; lo que cambia es el índice de subparámetros.</p>
      </div>
      <div class="demo-grid">
        <div class="card demo-control">
          <label class="demo-label" for="density-range">Selecciona densidad</label>
          <div class="demo-value"><span id="density-code">p3_p</span><span id="density-badge" class="pill">oficial</span></div>
          <input id="density-range" type="range" min="0" max="${densities.length - 1}" value="2" step="1" aria-describedby="density-note" />
          <div class="demo-scale" aria-hidden="true"><span>p1_p</span><span>p8_p</span></div>
          <p id="density-note" class="demo-note"></p>
          <div class="demo-metrics">
            <div class="metric"><span class="metric-k">Subparámetros / tensor</span><strong id="m-subs-tensor">3</strong></div>
            <div class="metric"><span class="metric-k">Total subparámetros (195 tensores)</span><strong id="m-subs-total">585</strong></div>
            <div class="metric"><span class="metric-k">Payload</span><strong id="m-payload">igual</strong></div>
            <div class="metric"><span class="metric-k">Calidad medida (F1.2)</span><strong id="m-quality">sin caída hasta p12_p</strong></div>
          </div>
        </div>
        <div class="card demo-visual">
          <div class="visual-head">
            <span>Partición estructural</span>
            <span class="muted">ilustrativa</span>
          </div>
          <div class="tensor-row">
            <div class="tensor-name">tensor</div>
            <div id="tensor-bar" class="tensor-bar" aria-label="Subparámetros del tensor"></div>
          </div>
          <div class="visual-foot">
            <div class="foot-item"><span class="dot dot-a"></span>Pesos <code>q*</code>: no cambian</div>
            <div class="foot-item"><span class="dot dot-b"></span>Índice <code>p_p</code>: crece con la densidad</div>
          </div>
          <div class="callout">
            <strong>Decisión D55:</strong> <code>p8_p</code> es el techo oficial. <code>p9_p</code>–<code>p12_p</code> son experimentales por costo, no por pérdida de calidad medida.
          </div>
        </div>
      </div>
    </section>

    <section id="caracteristicas" class="section container">
      <div class="section-head">
        <p class="eyebrow">Capacidades</p>
        <h2>Lo que ya trae</h2>
      </div>
      <div class="grid three">
        <article class="card small"><h3>Inferencia nativa</h3><p>Prefill, decode, streaming, RoPE, GQA KV cache y MoE top-8 en CPU. Vulkan opcional.</p></article>
        <article class="card small"><h3>Router de mundos</h3><p>Selecciona mundo por prompt, enmascara expertos y carga rutas activadas. Fallback al modelo completo.</p></article>
        <article class="card small"><h3>Operadores auditables</h3><p>Tics con histéresis y <code>stop-subparameter</code> con offload caliente. Log visible en <code>inspect --log</code>.</p></article>
        <article class="card small"><h3>Integridad</h3><p>Verificación SHA-256, detección de corrupción/truncación, checkpoints atómicos y rollback.</p></article>
        <article class="card small"><h3>Benchmarks</h3><p><code>eval perplexity</code> y <code>eval qa</code> reproducibles. Experimento de degradación <code>p1_p</code>…<code>p12_p</code>.</p></article>
        <article class="card small"><h3>Servidor + GUI</h3><p>API OpenAI-compatible, GUI embebida, editor de mundos, HTTPS y API key opcional.</p></article>
      </div>
    </section>

    <section id="inicio" class="section container">
      <div class="section-head">
        <p class="eyebrow">Uso</p>
        <h2>Inicio rápido</h2>
        <p class="section-lede">Comandos tomados del flujo real del proyecto. Ajusta rutas a tu modelo local.</p>
      </div>
      <div class="code-grid">
        <article class="code-card">
          <div class="code-head"><span>Convertir GGUF → UKJ</span><button class="copy-btn" data-copy="convert" type="button">Copiar</button></div>
          <pre><code id="code-convert">./bin/ukj-convert convert model.gguf -p p3_p -o out/model-p3_p.ukj</code></pre>
        </article>
        <article class="code-card">
          <div class="code-head"><span>Inspeccionar y verificar</span><button class="copy-btn" data-copy="verify" type="button">Copiar</button></div>
          <pre><code id="code-verify">cd rust && cargo build --release
./target/release/cabrita inspect ../out/model-p3_p.ukj --tensors --subs
./target/release/cabrita verify ../out/model-p3_p.ukj</code></pre>
        </article>
        <article class="code-card">
          <div class="code-head"><span>Chat con router</span><button class="copy-btn" data-copy="chat" type="button">Copiar</button></div>
          <pre><code id="code-chat">./target/release/cabrita chat ../out/model-p1_p.ukj \\
  --prompt "Escribe una función Python que sume dos números" \\
  --max-tokens 64 --ctx 512</code></pre>
        </article>
        <article class="code-card">
          <div class="code-head"><span>Servidor OpenAI-compatible</span><button class="copy-btn" data-copy="serve" type="button">Copiar</button></div>
          <pre><code id="code-serve">./target/release/cabrita serve ../out/model-p1_p.ukj \\
  --addr 127.0.0.1:8080 --ctx 512 --worlds ../worlds/olmoe.json</code></pre>
        </article>
      </div>
    </section>

    <section id="estado" class="section container">
      <div class="section-head">
        <p class="eyebrow">Hoja de ruta</p>
        <h2>Estado del proyecto</h2>
      </div>
      <div class="timeline">
        <div class="tl-item done"><div class="tl-dot"></div><div><h3>Fase 0 · Prototipo</h3><p>Conversión GGUF→UKJ, inferencia nativa, router de 8 mundos, densidades <code>p1_p/p3_p/p5_p</code>, tics y <code>continue parameter</code>.</p></div></div>
        <div class="tl-item done"><div class="tl-dot"></div><div><h3>Fase 1 · Estabilización</h3><p>Integridad con checkpoints/rollback, benchmarks públicos, servidor OpenAI-compatible con GUI y empaquetado Linux/Windows.</p></div></div>
        <div class="tl-item active"><div class="tl-dot"></div><div><h3>Fase 2 · Maduración</h3><p>Sharding v2 (<code>partes</code>), multi-modelo en <code>serve</code>, auditoría/MkDocs/repo y web en Vercel. macOS retirado del alcance por falta de runners.</p></div></div>
        <div class="tl-item"><div class="tl-dot"></div><div><h3>Fase 3 · Producto</h3><p>Memoria persistente <code>.mem</code>, hardening de producto y experiencia lista para uso constante.</p></div></div>
      </div>
    </section>

    <section class="section container">
      <div class="cta">
        <div>
          <p class="eyebrow">Open source</p>
          <h2>Construido en público</h2>
          <p>Formato, runtime y documentación viven en el mismo repositorio. Sin telemetría, sin caja negra.</p>
        </div>
        <div class="cta-actions">
          <a class="btn btn-primary" href="https://github.com/unoangel27-oss/Cabrita" target="_blank" rel="noreferrer">Abrir GitHub</a>
          <a class="btn btn-ghost" href="https://github.com/unoangel27-oss/Cabrita/tree/main/docs" target="_blank" rel="noreferrer">Ver docs</a>
        </div>
      </div>
    </section>
  </main>

  <footer class="site-footer container">
    <span>UKJ / Cabrita · Issiax</span>
    <span>Local · OpenAI-compatible · MIT</span>
  </footer>
`;

function renderDensity(index: number) {
  const d = densities[index];
  const code = document.querySelector<HTMLSpanElement>("#density-code");
  const note = document.querySelector<HTMLParagraphElement>("#density-note");
  const subsTensor = document.querySelector<HTMLElement>("#m-subs-tensor");
  const subsTotal = document.querySelector<HTMLElement>("#m-subs-total");
  const bar = document.querySelector<HTMLDivElement>("#tensor-bar");
  if (!code || !note || !subsTensor || !subsTotal || !bar) return;

  code.textContent = d.code;
  note.textContent = d.note;
  subsTensor.textContent = String(d.subsPerTensor);
  subsTotal.textContent = String(d.totalSubs);

  bar.innerHTML = "";
  const count = d.subsPerTensor;
  for (let i = 0; i < count; i++) {
    const seg = document.createElement("span");
    seg.className = "tensor-seg";
    seg.style.animationDelay = `${i * 18}ms`;
    seg.title = `sub ${i + 1}/${count}`;
    bar.appendChild(seg);
  }
}

const range = document.querySelector<HTMLInputElement>("#density-range");
range?.addEventListener("input", () => renderDensity(Number(range.value)));
renderDensity(Number(range?.value ?? 2));

document.querySelectorAll<HTMLButtonElement>(".copy-btn").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const key = btn.dataset.copy;
    const el = key ? document.querySelector<HTMLElement>(`#code-${key}`) : null;
    const text = el?.textContent?.trim();
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      const prev = btn.textContent;
      btn.textContent = "Copiado";
      btn.classList.add("copied");
      setTimeout(() => {
        btn.textContent = prev;
        btn.classList.remove("copied");
      }, 1200);
    } catch {
      btn.textContent = "Error";
      setTimeout(() => (btn.textContent = "Copiar"), 1200);
    }
  });
});
