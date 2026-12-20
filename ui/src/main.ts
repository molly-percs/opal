import "./style.css";
import { clampEffortForModel, cleanText, frameLoop } from "./interaction";
import { OpalSphere, type SphereTheme } from "./sphere";
import {
  cmd,
  inTauri,
  on,
  type ActivityPayload,
  type DiscoveredModel,
  type EffortLevel,
  type Mode,
  type ModelCatalog,
  type ModelId,
  type ProviderCatalog,
  type QuestionPrompt,
  type StatePayload,
  type UiModePayload,
  type VoiceStatus,
} from "./tauri_bridge";

const $ = <T extends HTMLElement>(sel: string) => document.querySelector(sel) as T;
const body = document.body;

const FALLBACK_CATALOG: ModelCatalog = {
  refreshed_at_ms: 0,
  providers: [
    {
      id: "claude",
      label: "Claude",
      installed: true,
      models: [
        { id: "claude-haiku-5-5", provider: "claude", label: "Haiku 5.5", short: "Haiku 5.5", efforts: ["low", "medium", "high", "xhigh", "max"], default_effort: "low", available: true },
        { id: "claude-sonnet-5-5", provider: "claude", label: "Sonnet 5.5", short: "Sonnet 5.5", efforts: ["low", "medium", "high", "xhigh", "max"], default_effort: "medium", available: true },
        { id: "claude-opus-5-5", provider: "claude", label: "Opus 5.5", short: "Opus 5.5", efforts: ["low", "medium", "high", "xhigh", "max"], default_effort: "high", available: true },
        { id: "claude-fable-5-2", provider: "claude", label: "Fable 5.2", short: "Fable 5.2", efforts: ["low", "medium", "high", "xhigh", "max"], default_effort: "medium", available: true },
      ],
    },
    {
      id: "gemini",
      label: "Gemini",
      installed: true,
      models: [
        { id: "gemini-4-neon", provider: "gemini", label: "Neon 4", short: "Neon 4", efforts: ["low", "medium", "high", "xhigh"], default_effort: "high", available: true },
        { id: "gemini-4-carbon", provider: "gemini", label: "Carbon 4", short: "Carbon 4", efforts: ["low", "medium", "high"], default_effort: "medium", available: true },
        { id: "gemini-4-hydrogen", provider: "gemini", label: "Hydrogen 4", short: "Hydrogen 4", efforts: ["low", "medium", "high", "xhigh"], default_effort: "low", available: true },
      ],
    },
    {
      id: "codex",
      label: "Codex",
      installed: true,
      models: [
        { id: "gpt-6.3-astra", provider: "codex", label: "GPT 6.3 Astra", short: "GPT 6.3 Astra", efforts: ["low", "medium", "high", "xhigh", "max", "ultra", "persistent"], default_effort: "high", available: true },
        { id: "gpt-6.2-astra", provider: "codex", label: "GPT 6.2 Astra", short: "GPT 6.2 Astra", efforts: ["low", "medium", "high", "xhigh", "max", "ultra"], default_effort: "medium", available: true },
        { id: "gpt-6.2-sol", provider: "codex", label: "GPT 6.2 Sol", short: "GPT 6.2 Sol", efforts: ["low", "medium", "high", "xhigh", "max", "ultra"], default_effort: "medium", available: true },
        { id: "gpt-6.1-terra", provider: "codex", label: "GPT 6.1 Terra", short: "GPT 6.1 Terra", efforts: ["low", "medium", "high", "xhigh", "max", "ultra"], default_effort: "medium", available: true },
        { id: "gpt-6.1-sol", provider: "codex", label: "GPT 6.1 Sol", short: "GPT 6.1 Sol", efforts: ["low", "medium", "high", "xhigh", "max", "ultra"], default_effort: "medium", available: true },
      ],
    },
  ],
};

const EFFORT_LABELS: Record<string, string> = {
  none: "None",
  minimal: "Min",
  low: "Low",
  medium: "Med",
  med: "Med",
  high: "High",
  xhigh: "XHigh",
  max: "Max",
  ultra: "Ultra",
  persistent: "Persistent",
};

function formatEffort(e: string): string {
  const key = cleanText(e).toLowerCase();
  return EFFORT_LABELS[key] ?? (key ? key[0].toUpperCase() + key.slice(1) : "Low");
}

function formatFallbackShort(id: string): string {
  const cleaned = cleanText(id.replace(/^[^_:-]+[_:-]/, "").replace(/[_-]+/g, " "));
  return cleaned ? cleaned[0].toUpperCase() + cleaned.slice(1) : "Haiku";
}

const LEGACY_MODEL_MAP: Record<string, string> = {
  claude_haiku: "claude-haiku-5-5",
  claude_sonnet: "claude-sonnet-5-5",
  claude_opus: "claude-opus-5-5",
  gemini_neon: "gemini-4-neon",
  codex_terra: "gpt-6.1-terra",
  codex_astra: "gpt-6.3-astra",
};

function normalizeModelId(id: string): string {
  return LEGACY_MODEL_MAP[id] ?? id;
}

// ---------- state ----------
let mode: Mode = "hidden";
let commandOpenedAt = 0;
let model: ModelId = "gpt-6.1-terra";
let effort: EffortLevel = "medium";
let catalog: ModelCatalog = FALLBACK_CATALOG;
let catalogSignature = JSON.stringify(FALLBACK_CATALOG.providers);
let catalogRefreshing = false;
// A refresh that landed while the picker was open: swapped in whole once it closes, so the
// catalog and the slider ticks being dragged never disagree.
let pendingCatalog: ModelCatalog | null = null;
const target = { rms: 0, bars: [0, 0, 0, 0, 0] };
const live = { rms: 0, bars: [0, 0, 0, 0, 0] };

// ---------- mode switching ----------
const task = $<HTMLInputElement>("#task");
const choiceQ = $<HTMLParagraphElement>("#v-choice .q");
const choiceOpts = $<HTMLDivElement>("#v-choice .opts");
const textQ = $<HTMLParagraphElement>("#v-text .q");
const textIn = $<HTMLInputElement>("#v-text .field");
const handoverCard = $<HTMLDivElement>("#v-handover");
const liveDock = $<HTMLDivElement>("#v-listening");
const liveStatusEl = $<HTMLSpanElement>("#live-status");
const liveReplyEl = $<HTMLDivElement>("#live-reply");
const handQ = $<HTMLParagraphElement>("#v-handover .q");
const resume = $<HTMLButtonElement>("#resume");
const ppToggle = $<HTMLButtonElement>("#pp-toggle");
const allViews = [...document.querySelectorAll<HTMLElement>(".view")];
let leaveTimer = 0;
let playAnimTimer = 0;

function clearLeaving() {
  if (leaveTimer) {
    window.clearTimeout(leaveTimer);
    leaveTimer = 0;
  }
  for (const v of allViews) v.classList.remove("leaving");
}

function setMode(next: Mode, prompt?: QuestionPrompt) {
  const prev = mode;
  clearLeaving();
  if (playAnimTimer) {
    window.clearTimeout(playAnimTimer);
    playAnimTimer = 0;
  }
  if (prompt?.kind === "choice") {
    choiceQ.textContent = cleanText(prompt.question);
    choiceOpts.replaceChildren(
      ...prompt.options.map((o) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "btn";
        b.textContent = cleanText(o);
        b.onclick = () => cmd.answerQuestion(o);
        return b;
      }),
    );
  } else if (prompt?.kind === "text") {
    textQ.textContent = cleanText(prompt.question);
    textIn.value = "";
  } else if (prompt?.kind === "handover") {
    const raw = cleanText(prompt.reason);
    const compact = !raw || raw.toLowerCase() === "pausiert";
    handQ.textContent = raw || "Pausiert";
    handoverCard.dataset.compact = String(compact);
    handoverCard.dataset.playing = "false";
    ppToggle.setAttribute("aria-pressed", "false");
    ppToggle.setAttribute("aria-label", "Weiter");
  }
  closePop();
  if (next === "hidden" && prev !== "hidden" && !reduceMotion.matches) {
    const leavingEl = document.querySelector<HTMLElement>(`#v-${prev}`);
    if (leavingEl) {
      if (prev === "handover" && handoverCard.dataset.compact === "true") {
        handoverCard.dataset.playing = "true";
      }
      leavingEl.classList.add("leaving");
      leaveTimer = window.setTimeout(() => {
        leavingEl.classList.remove("leaving");
        leaveTimer = 0;
        wakeLoop();
      }, 195);
    }
  }
  mode = next;
  body.dataset.mode = next;
  wakeLoop();
  if (next === "command") {
    commandOpenedAt = performance.now();
    task.value = "";
    task.focus();
    void refreshCatalog();
  } else if (next === "choice") (choiceOpts.firstElementChild as HTMLElement | null)?.focus();
  else if (next === "text") textIn.focus();
  else if (next === "handover") {
    (handoverCard.dataset.compact === "true" ? ppToggle : resume).focus();
  }
}

function applyUiMode(p: UiModePayload) {
  if (typeof p === "string") return setMode(p);
  if (p.model && p.model !== "t3_active") model = normalizeModelId(p.model);
  if (p.effort) effort = p.effort;
  syncPickerUI();
  setMode(p.mode ?? p.prompt?.kind ?? "hidden", p.prompt);
  if (p.open_picker && (p.mode ?? "command") === "command") {
    openPop();
  }
}

// ---------- 2-level interruptible model accordion + Apple spring effort slider ----------
const modelBtn = $<HTMLButtonElement>("#model");
const pop = $<HTMLDivElement>("#models");
const modelNameEl = $<HTMLSpanElement>("#model-name");
const effortStackEl = $<HTMLSpanElement>("#effort-stack");
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

let openProvider: string | null = null;
let popOpen = false;
let prevBarIdx = 0;

interface ProviderNode {
  row: HTMLButtonElement;
  wrap: HTMLDivElement;
}
const provNodes = new Map<string, ProviderNode>();
const modelNodes = new Map<string, HTMLButtonElement>();
let effortValEl: HTMLSpanElement | null = null;
let sliderHit: HTMLDivElement | null = null;
let sliderRail: HTMLDivElement | null = null;
let sliderFill: HTMLDivElement | null = null;
let sliderTicks: HTMLDivElement | null = null;
let sliderThumb: HTMLDivElement | null = null;
let bumpTimer = 0;

const spring = {
  pos: 0,
  vel: 0,
  target: 0,
  dragging: false,
  thumbScale: 1,
  thumbTargetScale: 1,
  raf: 0,
  lastMs: 0,
};

function rubberband(over: number, dim = 1, c = 0.22): number {
  return (over * dim * c) / (dim + c * Math.abs(over));
}

function renderSliderVisual(): void {
  if (!sliderRail || !sliderThumb || !sliderFill) return;
  const w = sliderRail.clientWidth || 180;
  const x = spring.pos * w;
  const clampedFill = Math.max(0, Math.min(1, spring.pos));
  sliderFill.style.transform = `scaleX(${clampedFill.toFixed(4)})`;
  sliderThumb.style.transform = `translate3d(${x.toFixed(2)}px, 0, 0) scale(${spring.thumbScale.toFixed(3)})`;
}

function cancelSpring(): void {
  if (spring.raf) {
    cancelAnimationFrame(spring.raf);
    spring.raf = 0;
  }
  spring.dragging = false;
  spring.vel = 0;
  spring.thumbTargetScale = 1;
  spring.thumbScale = 1;
}

function stepSpring(now: number): void {
  spring.raf = 0;
  if (mode === "hidden" || document.hidden) {
    spring.pos = spring.target;
    spring.vel = 0;
    spring.thumbScale = spring.thumbTargetScale;
    renderSliderVisual();
    return;
  }
  const dt = Math.min(0.032, Math.max(0.004, (now - spring.lastMs) / 1000));
  spring.lastMs = now;

  // Critically damped Apple spring (dampingRatio = 1.0, response = 0.22s)
  const omega = (2 * Math.PI) / 0.22;
  if (!spring.dragging) {
    if (reduceMotion.matches) {
      spring.pos = spring.target;
      spring.vel = 0;
    } else {
      const disp = spring.pos - spring.target;
      const acc = -omega * omega * disp - 2 * omega * spring.vel;
      spring.vel += acc * dt;
      spring.pos += spring.vel * dt;
    }
  }
  spring.thumbScale += (spring.thumbTargetScale - spring.thumbScale) * Math.min(1, dt * 22);
  renderSliderVisual();

  const settled =
    !spring.dragging &&
    Math.abs(spring.pos - spring.target) < 0.0008 &&
    Math.abs(spring.vel) < 0.002 &&
    Math.abs(spring.thumbScale - spring.thumbTargetScale) < 0.004;
  if (settled) {
    spring.pos = spring.target;
    spring.vel = 0;
    spring.thumbScale = spring.thumbTargetScale;
    renderSliderVisual();
  } else {
    spring.raf = requestAnimationFrame(stepSpring);
  }
}

function wakeSpring(): void {
  if (!spring.raf && mode !== "hidden" && !document.hidden) {
    spring.lastMs = performance.now();
    spring.raf = requestAnimationFrame(stepSpring);
  }
}

function chevronSvg(): string {
  return '<svg class="chev" viewBox="0 0 12 12" fill="none" aria-hidden="true"><path d="M4.5 2.5 8 6l-3.5 3.5" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/></svg>';
}

function visibleProviders(): { provider: ProviderCatalog; models: DiscoveredModel[] }[] {
  const out: { provider: ProviderCatalog; models: DiscoveredModel[] }[] = [];
  for (const provider of catalog.providers) {
    const models = provider.models.filter((m) => m.available);
    if (models.length > 0) out.push({ provider, models });
  }
  return out;
}

function findModel(id: string): DiscoveredModel | undefined {
  return catalog.providers.flatMap((p) => p.models).find((m) => m.id === id);
}

function findProviderForModel(id: string): string | null {
  for (const { provider, models } of visibleProviders()) {
    if (models.some((m) => m.id === id)) return provider.id;
  }
  return visibleProviders()[0]?.provider.id ?? null;
}

async function refreshCatalog(): Promise<void> {
  if (catalogRefreshing) return;
  catalogRefreshing = true;
  try {
    const next = await cmd.listAvailableModels();
    if (next && Array.isArray(next.providers) && next.providers.some((p) => p.models.some((m) => m.available))) {
      if (popOpen) {
        pendingCatalog = next;
        return;
      }
      applyCatalog(next);
    }
  } finally {
    catalogRefreshing = false;
  }
}

function applyCatalog(next: ModelCatalog): void {
  pendingCatalog = null;
  const nextSig = JSON.stringify(next.providers);
  catalog = next;
  if (nextSig === catalogSignature) return;
  catalogSignature = nextSig;
  // mountMenu already synced the tree and the slider once.
  mountMenu();
  syncPickerUI(false);
}

function makeExpandRow(label: string, expanded: boolean, selected: boolean): HTMLButtonElement {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "menu-row";
  btn.setAttribute("aria-expanded", String(expanded));
  if (selected) btn.dataset.current = "true";
  const text = document.createElement("span");
  text.textContent = cleanText(label);
  btn.append(text);
  btn.insertAdjacentHTML("beforeend", chevronSvg());
  return btn;
}

function syncSliderToModel(animateToTarget: boolean): void {
  const found = findModel(model);
  const { efforts, idx, value } = clampEffortForModel(found, effort);
  effort = value;
  const count = efforts.length;
  const nextTarget = count > 1 ? idx / (count - 1) : 1;
  const formatted = formatEffort(value);

  if (effortValEl && effortValEl.textContent !== formatted) {
    effortValEl.textContent = formatted;
    if (animateToTarget && !reduceMotion.matches) {
      effortValEl.classList.add("bump");
      window.clearTimeout(bumpTimer);
      bumpTimer = window.setTimeout(() => effortValEl?.classList.remove("bump"), 140);
    }
  }
  if (sliderHit) {
    sliderHit.setAttribute("aria-valuemin", "0");
    sliderHit.setAttribute("aria-valuemax", String(Math.max(0, count - 1)));
    sliderHit.setAttribute("aria-valuenow", String(idx));
    sliderHit.setAttribute("aria-valuetext", formatted);
  }
  if (sliderTicks) {
    if (sliderTicks.children.length !== count) {
      sliderTicks.replaceChildren(...efforts.map(() => document.createElement("i")));
    }
    [...sliderTicks.children].forEach((dot, i) => dot.classList.toggle("on", i <= idx));
  }

  spring.target = nextTarget;
  if (!animateToTarget || reduceMotion.matches) {
    spring.pos = nextTarget;
    spring.vel = 0;
    renderSliderVisual();
  } else {
    wakeSpring();
  }
}

function syncTreeStates(): void {
  for (const { provider, models } of visibleProviders()) {
    const node = provNodes.get(provider.id);
    if (!node) continue;
    const isOpen = openProvider === provider.id;
    const hasSelected = models.some((m) => m.id === model);
    node.row.setAttribute("aria-expanded", String(isOpen));
    if (hasSelected && !isOpen) node.row.dataset.current = "true";
    else delete node.row.dataset.current;
    node.wrap.dataset.open = String(isOpen);
    node.wrap.inert = !isOpen;
  }
  for (const [id, row] of modelNodes.entries()) {
    row.setAttribute("aria-pressed", String(id === model));
  }
}

function mountMenu(): void {
  cancelSpring();
  const focused = pop.contains(document.activeElement)
    ? (document.activeElement as HTMLElement).dataset.key
    : undefined;
  const scroll = pop.querySelector(".menu-list")?.scrollTop ?? 0;

  provNodes.clear();
  modelNodes.clear();
  pop.replaceChildren();

  const list = document.createElement("div");
  list.className = "menu-list";

  for (const { provider, models } of visibleProviders()) {
    const provExpanded = openProvider === provider.id;
    const hasSelected = models.some((m) => m.id === model);
    const catBtn = makeExpandRow(provider.label, provExpanded, hasSelected && !provExpanded);
    catBtn.dataset.key = "provider:" + provider.id;
    catBtn.onclick = () => {
      openProvider = openProvider === provider.id ? null : provider.id;
      syncTreeStates();
    };

    const wrap = document.createElement("div");
    wrap.className = "sub-wrap";
    wrap.dataset.open = String(provExpanded);
    wrap.inert = !provExpanded;
    const inner = document.createElement("div");
    inner.className = "sub-inner";
    const sub = document.createElement("div");
    sub.className = "sub-list";

    for (const item of models) {
      const mBtn = document.createElement("button");
      mBtn.type = "button";
      mBtn.className = "menu-row";
      mBtn.dataset.key = "model:" + item.id;
      mBtn.setAttribute("aria-pressed", String(item.id === model));
      const text = document.createElement("span");
      text.textContent = cleanText(item.label);
      mBtn.append(text);
      mBtn.onclick = () => {
        model = item.id;
        const clamped = clampEffortForModel(item, effort);
        effort = clamped.value;
        syncTreeStates();
        syncPickerUI(false);
        syncSliderToModel(true);
        void cmd.setModel(model, effort);
      };
      modelNodes.set(item.id, mBtn);
      sub.append(mBtn);
    }

    inner.append(sub);
    wrap.append(inner);
    provNodes.set(provider.id, { row: catBtn, wrap });
    list.append(catBtn, wrap);
  }

  // Bottom minimalist Apple-physics Effort Slider
  const box = document.createElement("div");
  box.className = "effort-box";
  const head = document.createElement("div");
  head.className = "effort-head";
  const lbl = document.createElement("span");
  lbl.className = "effort-lbl";
  lbl.textContent = "Effort";
  effortValEl = document.createElement("span");
  effortValEl.className = "effort-val";
  head.append(lbl, effortValEl);

  sliderHit = document.createElement("div");
  sliderHit.className = "slider-hit";
  sliderHit.dataset.key = "slider";
  sliderHit.tabIndex = 0;
  sliderHit.setAttribute("role", "slider");
  sliderHit.setAttribute("aria-label", "Effort");

  sliderRail = document.createElement("div");
  sliderRail.className = "slider-rail";
  sliderFill = document.createElement("div");
  sliderFill.className = "slider-fill";
  sliderTicks = document.createElement("div");
  sliderTicks.className = "slider-ticks";
  sliderThumb = document.createElement("div");
  sliderThumb.className = "slider-thumb";
  sliderRail.append(sliderFill, sliderTicks, sliderThumb);
  sliderHit.append(sliderRail);

  let lastDragX = 0;
  let lastDragT = 0;
  let releaseVel = 0;

  const applyPointerRatio = (clientX: number, isMove: boolean) => {
    if (!sliderRail) return;
    const rect = sliderRail.getBoundingClientRect();
    const raw = (clientX - rect.left) / Math.max(1, rect.width);
    const visual = raw < 0 ? -rubberband(-raw) : raw > 1 ? 1 + rubberband(raw - 1) : raw;
    const now = performance.now();
    if (isMove && now > lastDragT) {
      const v = (visual - lastDragX) / ((now - lastDragT) / 1000);
      releaseVel = releaseVel * 0.4 + v * 0.6;
    }
    lastDragX = visual;
    lastDragT = now;

    spring.pos = visual;
    const found = findModel(model);
    const { efforts } = clampEffortForModel(found, effort);
    const count = efforts.length;
    const clamped = Math.max(0, Math.min(1, raw));
    const idx = count > 1 ? Math.round(clamped * (count - 1)) : 0;
    const nextEff = efforts[idx] ?? efforts[0];
    if (nextEff !== effort) {
      effort = nextEff;
      const formatted = formatEffort(nextEff);
      if (effortValEl) effortValEl.textContent = formatted;
      sliderHit?.setAttribute("aria-valuenow", String(idx));
      sliderHit?.setAttribute("aria-valuetext", formatted);
      if (sliderTicks) {
        [...sliderTicks.children].forEach((dot, i) => dot.classList.toggle("on", i <= idx));
      }
      syncPickerUI(false);
    }
    renderSliderVisual();
  };

  sliderHit.addEventListener("pointerdown", (e) => {
    sliderHit?.focus();
    sliderHit?.setPointerCapture(e.pointerId);
    spring.dragging = true;
    spring.thumbTargetScale = 1.22;
    releaseVel = 0;
    applyPointerRatio(e.clientX, false);
    wakeSpring();
  });
  sliderHit.addEventListener("pointermove", (e) => {
    if (!spring.dragging) return;
    applyPointerRatio(e.clientX, true);
  });
  const endDrag = () => {
    if (!spring.dragging) return;
    spring.dragging = false;
    spring.thumbTargetScale = 1;
    if (performance.now() - lastDragT > 80) {
      releaseVel = 0;
    }
    const found = findModel(model);
    const { efforts, idx } = clampEffortForModel(found, effort);
    spring.target = efforts.length > 1 ? idx / (efforts.length - 1) : 1;
    spring.vel = Math.max(-4, Math.min(4, releaseVel));
    wakeSpring();
    void cmd.setModel(model, effort);
  };
  sliderHit.addEventListener("pointerup", endDrag);
  sliderHit.addEventListener("pointercancel", endDrag);
  sliderHit.addEventListener("keydown", (e) => {
    const found = findModel(model);
    const { efforts, idx } = clampEffortForModel(found, effort);
    let nextIdx = idx;
    if (e.key === "ArrowRight" || e.key === "ArrowUp") nextIdx = Math.min(efforts.length - 1, idx + 1);
    else if (e.key === "ArrowLeft" || e.key === "ArrowDown") nextIdx = Math.max(0, idx - 1);
    else if (e.key === "Home") nextIdx = 0;
    else if (e.key === "End") nextIdx = efforts.length - 1;
    else return;
    e.preventDefault();
    if (nextIdx !== idx) {
      effort = efforts[nextIdx];
      syncPickerUI(false);
      syncSliderToModel(true);
      void cmd.setModel(model, effort);
    }
  });

  box.append(head, sliderHit);
  pop.append(list, box);
  list.scrollTop = scroll;
  syncTreeStates();
  syncSliderToModel(false);

  if (focused) {
    const next = [...pop.querySelectorAll<HTMLElement>("[data-key]")].find((el) => el.dataset.key === focused);
    (next ?? modelBtn).focus();
  }
}

function syncPickerUI(syncMenu = true) {
  const found = findModel(model);
  const displayName = cleanText(found?.short ?? found?.label ?? formatFallbackShort(model));
  modelNameEl.textContent = displayName;

  const { efforts, idx, value } = clampEffortForModel(found, effort);
  effort = value;
  const count = efforts.length;
  if (effortStackEl.children.length !== count) {
    effortStackEl.replaceChildren(...efforts.map(() => document.createElement("i")));
  }
  const rising = idx >= prevBarIdx;
  [...effortStackEl.children].forEach((bar, i) => {
    const order = rising ? i : count - 1 - i;
    (bar as HTMLElement).style.setProperty("--d", `${order * 18}ms`);
    bar.classList.toggle("on", i <= idx);
  });
  prevBarIdx = idx;

  modelBtn.setAttribute("aria-label", `${displayName} ${formatEffort(value)}`);
  if (syncMenu) {
    syncTreeStates();
    syncSliderToModel(popOpen);
  }
}

function openPop() {
  openProvider = findProviderForModel(model);
  if (provNodes.size === 0) mountMenu();
  syncTreeStates();
  syncSliderToModel(false);
  popOpen = true;
  pop.dataset.open = "true";
  pop.setAttribute("aria-hidden", "false");
  pop.inert = false;
  modelBtn.setAttribute("aria-expanded", "true");
  requestAnimationFrame(() => renderSliderVisual());
  pop.querySelector<HTMLElement>('[aria-pressed="true"], .menu-row[aria-expanded="true"]')?.focus();
}

function closePop() {
  popOpen = false;
  cancelSpring();
  pop.dataset.open = "false";
  pop.setAttribute("aria-hidden", "true");
  pop.inert = true;
  modelBtn.setAttribute("aria-expanded", "false");
  if (pendingCatalog) applyCatalog(pendingCatalog);
}

modelBtn.onclick = () => (popOpen ? closePop() : openPop());
mountMenu();
syncPickerUI(false);
void refreshCatalog();

// ---------- forms ----------
$<HTMLFormElement>("#v-command").onsubmit = (e) => {
  e.preventDefault();
  const t = task.value.trim();
  if (t) void cmd.submitCommand(t, model, effort);
};
$<HTMLFormElement>("#v-text").onsubmit = (e) => {
  e.preventDefault();
  const t = textIn.value.trim();
  if (t) void cmd.answerQuestion(t);
};
function triggerCompactPlay() {
  if (handoverCard.dataset.playing === "true") return;
  handoverCard.dataset.playing = "true";
  ppToggle.setAttribute("aria-pressed", "true");
  ppToggle.setAttribute("aria-label", "Aktiv");
  const delay = reduceMotion.matches ? 0 : 210;
  playAnimTimer = window.setTimeout(() => {
    playAnimTimer = 0;
    void cmd.resumeTask();
    if (!inTauri) setMode("hidden");
  }, delay);
}
resume.onclick = () => cmd.resumeTask();
ppToggle.onclick = triggerCompactPlay;

// ---------- keyboard ----------
function moveFocus(list: HTMLElement[], dir: number) {
  const i = list.indexOf(document.activeElement as HTMLElement);
  list[(i + dir + list.length) % list.length]?.focus();
}
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    if (popOpen) return closePop(), modelBtn.focus();
    void cmd.exitOpal();
    if (!inTauri) setMode("hidden");
    return;
  }
  if (mode === "command" && !popOpen && e.target === modelBtn && e.key === "ArrowDown") {
    e.preventDefault();
    openPop();
    return;
  }
  if (popOpen && e.target instanceof HTMLButtonElement && pop.contains(e.target)) {
    const rows = [...pop.querySelectorAll<HTMLElement>(".menu-row")].filter(
      (r) => !r.closest(".sub-wrap[data-open='false']"),
    );
    if (["ArrowDown", "ArrowUp", "Home", "End"].includes(e.key)) {
      e.preventDefault();
      if (e.key === "Home") rows[0]?.focus();
      else if (e.key === "End") rows.at(-1)?.focus();
      else moveFocus(rows, e.key === "ArrowDown" ? 1 : -1);
      return;
    }
  }
  if (mode === "choice" && /^Arrow(Left|Right|Up|Down)$/.test(e.key)) {
    e.preventDefault();
    moveFocus([...choiceOpts.children] as HTMLElement[], e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : -1);
  }
});
document.addEventListener("pointerdown", (e) => {
  const el = e.target as Element;
  if (popOpen && !el.closest(".model-wrap")) {
    closePop();
    return;
  }
  if (mode === "command" && !el.closest(".view")) {
    void cmd.dismissOverlay();
    if (!inTauri) setMode("hidden");
  }
});

window.addEventListener("focus", () => {
  if (mode === "command" && !popOpen && document.activeElement !== task) {
    task.focus();
  } else if (mode === "text" && document.activeElement !== textIn) {
    textIn.focus();
  }
});

window.addEventListener("blur", () => {
  if (inTauri && mode === "command" && performance.now() - commandOpenedAt > 350) {
    closePop();
    void cmd.dismissOverlay();
  }
});

// ---------- voice + plasma wave spheres (0% CPU when hidden) ----------
const spheres = [...document.querySelectorAll<HTMLCanvasElement>("canvas.sphere")].map(
  (c) => new OpalSphere(c, (c.dataset.theme as SphereTheme) || "prism", Number(c.dataset.size) || 28),
);
const barEls = [...document.querySelectorAll<HTMLElement>(".bars > i")];
document.querySelectorAll<HTMLElement>(".bars").forEach((el) => {
  el.onclick = () => {
    void cmd.toggleMute();
    if (!inTauri) body.classList.toggle("muted");
  };
});

let lastFrameMs = 0;

const schedule = frameLoop(frame);
function wakeLoop() {
  const visible = (mode !== "hidden" || leaveTimer !== 0) && !document.hidden;
  if (!visible) lastFrameMs = 0;
  schedule(visible);
}
document.addEventListener("visibilitychange", wakeLoop);
reduceMotion.addEventListener("change", wakeLoop);

function applyVoice(v: VoiceStatus) {
  body.classList.toggle("muted", v.muted);
  for (const button of document.querySelectorAll(".bars")) {
    button.setAttribute("aria-pressed", String(v.muted));
  }
  const on = !v.muted && (v.listening || v.speaking);
  target.rms = on ? v.rms : 0;
  for (let i = 0; i < 5; i++) target.bars[i] = on ? (v.bars[i] ?? 0) : 0;
  wakeLoop();
}

function frame(now: number) {
  if ((mode === "hidden" && leaveTimer === 0) || document.hidden) return;
  if (!lastFrameMs) lastFrameMs = now;
  const dt = Math.min(0.05, Math.max(0.008, (now - lastFrameMs) / 1000));
  lastFrameMs = now;

  live.rms += (target.rms - live.rms) * 0.25;
  const sphereScale = `scale(${(1 + live.rms * 0.12).toFixed(4)})`;
  for (const sp of spheres) {
    const isVisible = sp.canvas.offsetParent !== null;
    if (!isVisible) continue;
    sp.step(reduceMotion.matches ? 0 : dt, sp.theme === "prism" ? live.rms : 0.12);
    if (!reduceMotion.matches && sp.theme === "prism") {
      sp.canvas.style.transform = sphereScale;
    }
  }

  for (let i = 0; i < 5; i++) {
    live.bars[i] += (target.bars[i] - live.bars[i]) * 0.35;
    const s = (0.14 + live.bars[i] * 0.86).toFixed(3);
    if (barEls[i]) barEls[i].style.transform = `scaleY(${s})`;
    if (barEls[i + 5]) barEls[i + 5].style.transform = `scaleY(${s})`;
  }
  if (!reduceMotion.matches) wakeLoop();
}

// ---------- live dictation into open command bar ----------
let dictationBase: string | null = null;

function joinDictation(base: string, spoken: string): string {
  const b = base.trimEnd();
  const s = spoken.trim();
  if (!s) return b;
  return b ? `${b} ${s}` : s;
}

task.addEventListener("input", () => {
  dictationBase = null;
});

function applyDictation(p: { text: string; is_final: boolean }) {
  if (mode !== "command") {
    dictationBase = null;
    return;
  }
  if (dictationBase === null) dictationBase = task.value;
  task.value = joinDictation(dictationBase, p.text);
  task.focus();
  const end = task.value.length;
  task.setSelectionRange(end, end);
  if (p.is_final) dictationBase = null;
}

function applyActivity(p: ActivityPayload) {
  const phase = p.phase === "idle" ? "listening" : p.phase;
  liveDock.dataset.phase = phase;
  liveStatusEl.textContent = cleanText(p.text);
  const replyText = p.reply ? cleanText(p.reply) : "";
  liveReplyEl.textContent = replyText;
  liveDock.dataset.hasReply = String(Boolean(replyText));
  wakeLoop();
}

// ---------- wiring ----------
void Promise.all([
  on<UiModePayload>("opal:ui_mode", (p) => {
    dictationBase = null;
    applyUiMode(p);
  }),
  on<VoiceStatus>("opal:voice_status", applyVoice),
  on<{ text: string; is_final: boolean }>("opal:dictation_text", applyDictation),
  on<ActivityPayload>("opal:activity", applyActivity),
  on<StatePayload>("opal:state", (p) => {
    const s = typeof p.state === "string" ? p.state : p.state.state;
    body.dataset.state = s;
    if (popOpen) return; // Local selection owns the open picker, including keyboard repeats.
    if ("model" in p && p.model && p.model !== "t3_active") model = normalizeModelId(p.model);
    if ("effort" in p && p.effort) effort = p.effort;
    syncPickerUI();
  }),
]).then(() => {
  if (inTauri) void cmd.uiReady();
});

// ---------- demo harness ----------
if (!inTauri || new URLSearchParams(location.search).has("demo")) {
  body.classList.add("demo");
  const demos: Record<string, () => void> = {
    "1": () => setMode("command"),
    "2": () => setMode("listening"),
    "3": () => setMode("choice", { kind: "choice", question: "Welcher Standort?", options: ["München", "Frankfurt", "Alle DACH"] }),
    "4": () => setMode("text", { kind: "text", question: "Empfehlender für das Freitextfeld" }),
    "5": () => setMode("handover", { kind: "handover", reason: "" }),
    "0": () => setMode("hidden"),
  };
  document.addEventListener("keydown", (e) => {
    const typing = document.activeElement instanceof HTMLInputElement;
    if ((!typing || e.altKey) && demos[e.key]) {
      e.preventDefault();
      demos[e.key]();
    }
  });
  let t = 0;
  setInterval(() => {
    t += 1 / 30;
    const speech = Math.max(0, Math.sin(t * 1.3)) * (0.55 + 0.45 * Math.sin(t * 7.1));
    const bars = [0, 1, 2, 3, 4].map((i) => Math.min(1, Math.abs(speech * (0.6 + 0.4 * Math.sin(t * 9 + i * 1.7)) + Math.random() * 0.08)));
    applyVoice({ listening: true, hands_free: true, muted: body.classList.contains("muted"), speaking: speech > 0.1, rms: speech, bars: bars as VoiceStatus["bars"], model_ready: true });
  }, 1000 / 30);
  const start = new URLSearchParams(location.search).get("mode");
  (demos[start ?? ""] ?? demos["1"])();
}
