//! Dynamic CLI model discovery for account-authenticated local brains (Claude, Gemini / `agy`, Codex).
//!
//! Reads real on-disk CLI caches without spawning slow processes whenever possible:
//! - Codex: `%CODEX_HOME%\models_cache.json` (default `%USERPROFILE%\.codex\models_cache.json`) + `config.toml`
//! - Claude: `%USERPROFILE%\.claude\cache\model-catalog\*-cc.json` + `%USERPROFILE%\.claude\settings.json`
//! - Gemini (`agy`): runs `%LOCALAPPDATA%\agy\bin\agy.exe models` with a 1.5 s timeout (`CREATE_NO_WINDOW`)
//!   and falls back cleanly to the known Antigravity catalog when signed out, missing, or timed out.
//!
//! All three checks run concurrently via [`tokio::join!`] in [`discover_all`], and the result is cached
//! in memory for instant repeat reads via [`cached_catalog`] / [`peek_cached_catalog`].

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{OnceLock, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use opal_core::ModelId;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Short subprocess timeout for `agy.exe models` so discovery never stalls startup or UI refreshes.
pub const AGY_MODELS_TIMEOUT: Duration = Duration::from_millis(1500);

/// Default in-memory cache lifetime used by [`cached_catalog`].
pub const DEFAULT_CACHE_TTL: Duration = Duration::from_secs(60);

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Canonical ordering for reasoning effort levels across all providers.
const EFFORT_ORDER: &[&str] = &[
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
    "ultra",
    "persistent",
];

/// Supported local CLI brain providers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderId {
    Claude,
    Gemini,
    Codex,
}

impl ProviderId {
    pub const ALL: [ProviderId; 3] = [ProviderId::Claude, ProviderId::Gemini, ProviderId::Codex];

    pub fn as_str(self) -> &'static str {
        match self {
            ProviderId::Claude => "claude",
            ProviderId::Gemini => "gemini",
            ProviderId::Codex => "codex",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ProviderId::Claude => "Claude",
            ProviderId::Gemini => "Gemini",
            ProviderId::Codex => "Codex",
        }
    }

    /// Parses a provider identifier or common alias (`anthropic`, `agy`, `antigravity`, `openai`, `gpt`).
    pub fn parse_loose(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "claude" | "anthropic" => Some(ProviderId::Claude),
            "gemini" | "agy" | "antigravity" | "google" => Some(ProviderId::Gemini),
            "codex" | "openai" | "gpt" => Some(ProviderId::Codex),
            _ => None,
        }
    }

    /// Infers the provider from a raw model ID when the caller omitted or passed an unknown provider string.
    pub fn infer_from_model_id(model_id: &str) -> Option<Self> {
        let lower = model_id.trim().to_ascii_lowercase();
        if lower.starts_with("claude") || lower.contains("haiku") || lower.contains("sonnet") || lower.contains("opus") || lower.contains("fable") {
            Some(ProviderId::Claude)
        } else if lower.starts_with("gemini") || lower.contains("neon") || lower.contains("carbon") || lower.contains("hydrogen") {
            Some(ProviderId::Gemini)
        } else if lower.starts_with("gpt") || lower.starts_with("codex") || lower.starts_with("o1") || lower.starts_with("o3") || lower.starts_with("o4") {
            Some(ProviderId::Codex)
        } else {
            None
        }
    }
}

impl fmt::Display for ProviderId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One discovered model entry, serialized directly to the frontend picker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveredModel {
    pub id: String,
    pub provider: String,
    pub label: String,
    pub short: String,
    pub efforts: Vec<String>,
    pub default_effort: String,
    pub available: bool,
}

/// Discovered catalog for one CLI provider.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderCatalog {
    pub id: String,
    pub label: String,
    pub installed: bool,
    pub models: Vec<DiscoveredModel>,
}

/// Combined live catalog across all providers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelCatalog {
    pub providers: Vec<ProviderCatalog>,
    pub refreshed_at_ms: u64,
}

/// Ordered cross-provider fallback candidates `(provider, model_id, effort, short_label)` for
/// automatic dynamic model choosing whenever the active provider hits a quota/rate-limit or auth error.
///
/// Prefers fast, capable computer-use models (`Codex` -> `Claude` -> `Gemini`) and skips providers
/// listed in `exclude_providers` or marked unavailable/uninstalled in `catalog`.
pub fn preferred_fallback_candidates(
    catalog: Option<&ModelCatalog>,
    exclude_providers: &[ProviderId],
) -> Vec<(ProviderId, String, String, String)> {
    const PROVIDER_ORDER: [ProviderId; 3] = [ProviderId::Codex, ProviderId::Claude, ProviderId::Gemini];
    let mut out = Vec::new();
    for provider in PROVIDER_ORDER {
        if exclude_providers.contains(&provider) {
            continue;
        }
        let prefs: &[(&str, &str, &str)] = match provider {
            ProviderId::Codex => &[
                ("gpt-6.1-terra", "medium", "GPT 6.1 Terra"),
                ("gpt-6.1-sol", "low", "GPT 6.1 Sol"),
                ("gpt-6.3-astra", "low", "GPT 6.3 Astra"),
            ],
            ProviderId::Claude => &[
                ("claude-haiku-5-5", "low", "Haiku 5.5"),
                ("claude-sonnet-5-5", "low", "Sonnet 5.5"),
                ("claude-opus-5-5", "low", "Opus 5.5"),
            ],
            ProviderId::Gemini => &[
                ("gemini-4-neon", "low", "Gemini 4 Neon"),
                ("gemini-4-carbon", "low", "Gemini 4 Carbon"),
            ],
        };
        if let Some(cat) = catalog {
            let Some(pcat) = cat
                .providers
                .iter()
                .find(|p| ProviderId::parse_loose(&p.id) == Some(provider))
            else {
                continue;
            };
            if !pcat.installed {
                continue;
            }
            let avail: Vec<&DiscoveredModel> = pcat.models.iter().filter(|m| m.available).collect();
            if avail.is_empty() {
                continue;
            }
            let picked = prefs
                .iter()
                .find_map(|(pref_id, pref_eff, _)| {
                    avail
                        .iter()
                        .find(|m| m.id.eq_ignore_ascii_case(pref_id))
                        .map(|m| {
                            let eff = if m.efforts.iter().any(|e| e.eq_ignore_ascii_case(pref_eff)) {
                                (*pref_eff).to_string()
                            } else if !m.default_effort.is_empty() {
                                m.default_effort.clone()
                            } else {
                                "low".to_string()
                            };
                            (provider, m.id.clone(), eff, m.short.clone())
                        })
                })
                .unwrap_or_else(|| {
                    let m = avail[0];
                    let eff = if m.efforts.iter().any(|e| e == "low") {
                        "low".to_string()
                    } else if !m.default_effort.is_empty() {
                        m.default_effort.clone()
                    } else {
                        "low".to_string()
                    };
                    (provider, m.id.clone(), eff, m.short.clone())
                });
            out.push(picked);
        } else if let Some(&(id, eff, short)) = prefs.first() {
            out.push((provider, id.to_string(), eff.to_string(), short.to_string()));
        }
    }
    out
}

/// CLI-ready model identifier and effort flags returned by [`resolve_raw_model`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedCliModel {
    pub provider: ProviderId,
    /// Exact value to pass to the CLI's `--model` flag.
    pub cli_model: String,
    /// Normalized effort level, or empty if no effort was requested.
    pub effort: String,
    /// Provider-specific CLI flags needed to apply `effort`, e.g. `["--effort", "high"]` for Claude
    /// or `["-c", "model_reasoning_effort=high"]` for Codex.
    pub extra_args: Vec<String>,
}

#[derive(Debug, Clone)]
struct CachedCatalog {
    captured_at: Instant,
    catalog: ModelCatalog,
}

fn catalog_cache() -> &'static RwLock<Option<CachedCatalog>> {
    static CACHE: OnceLock<RwLock<Option<CachedCatalog>>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(None))
}

/// Returns the cached catalog if already populated in memory, without triggering I/O.
pub fn peek_cached_catalog() -> Option<ModelCatalog> {
    catalog_cache()
        .read()
        .ok()
        .and_then(|guard| guard.as_ref().map(|entry| entry.catalog.clone()))
}

/// Clears the in-memory catalog cache so the next [`cached_catalog`] call performs fresh discovery.
pub fn invalidate_cache() {
    if let Ok(mut guard) = catalog_cache().write() {
        *guard = None;
    }
}

/// Returns a fresh cached catalog if within [`DEFAULT_CACHE_TTL`], otherwise runs [`discover_all`].
pub async fn cached_catalog() -> ModelCatalog {
    cached_catalog_with_ttl(DEFAULT_CACHE_TTL).await
}

/// Returns a cached catalog if younger than `ttl`, otherwise runs [`discover_all`].
pub async fn cached_catalog_with_ttl(ttl: Duration) -> ModelCatalog {
    if let Ok(guard) = catalog_cache().read()
        && let Some(entry) = guard.as_ref()
        && entry.captured_at.elapsed() < ttl
    {
        return entry.catalog.clone();
    }
    discover_all().await
}

/// Runs Claude, Gemini (`agy`), and Codex discovery concurrently and updates the in-memory cache.
pub async fn discover_all() -> ModelCatalog {
    let (claude, gemini, codex) = tokio::join!(
        discover_claude_models(),
        discover_gemini_models(),
        discover_codex_models(),
    );

    let catalog = ModelCatalog {
        providers: vec![claude, gemini, codex],
        refreshed_at_ms: now_epoch_ms(),
    };

    if let Ok(mut guard) = catalog_cache().write() {
        *guard = Some(CachedCatalog {
            captured_at: Instant::now(),
            catalog: catalog.clone(),
        });
    }

    catalog
}

/// Discovers Codex models from `%CODEX_HOME%\models_cache.json` (or `%USERPROFILE%\.codex\models_cache.json`)
/// and overlays any custom model configured in `config.toml`. Falls back cleanly if the cache is absent.
pub async fn discover_codex_models() -> ProviderCatalog {
    tokio::task::spawn_blocking(discover_codex_models_sync)
        .await
        .unwrap_or_else(|_| {
            let installed = resolve_codex_bin().is_some();
            ProviderCatalog {
                id: ProviderId::Codex.as_str().into(),
                label: ProviderId::Codex.label().into(),
                installed,
                models: fallback_codex_models(installed),
            }
        })
}

fn discover_codex_models_sync() -> ProviderCatalog {
    let installed = resolve_codex_bin().is_some();
    let codex_dir = codex_home_dir();

    let mut models = codex_dir
        .as_ref()
        .map(|dir| dir.join("models_cache.json"))
        .and_then(|path| std::fs::read_to_string(path).ok())
        .and_then(|raw| parse_codex_cache_json(&raw, installed))
        .unwrap_or_else(|| fallback_codex_models(installed));

    if let Some(dir) = codex_dir
        && let Ok(cfg_raw) = std::fs::read_to_string(dir.join("config.toml"))
    {
        merge_codex_config_toml(&cfg_raw, installed, &mut models);
    }

    disambiguate_short_labels(ProviderId::Codex, &mut models);

    ProviderCatalog {
        id: ProviderId::Codex.as_str().into(),
        label: ProviderId::Codex.label().into(),
        installed,
        models,
    }
}

/// Discovers Antigravity / Gemini models by running `%LOCALAPPDATA%\agy\bin\agy.exe models`
/// with [`AGY_MODELS_TIMEOUT`] and `CREATE_NO_WINDOW`. Falls back cleanly to the known catalog
/// when `agy` is missing, signed out, or times out, while reporting `installed` accurately.
pub async fn discover_gemini_models() -> ProviderCatalog {
    let agy_bin = resolve_agy_bin();
    let installed = agy_bin.is_some();

    let mut models = match agy_bin {
        Some(bin) => match run_agy_models(&bin, AGY_MODELS_TIMEOUT).await {
            Some(output) => gemini_models_from_agy_output(&output),
            // A timeout says nothing about sign-in, so keep the models selectable.
            None => fallback_gemini_models(true),
        },
        None => fallback_gemini_models(false),
    };

    disambiguate_short_labels(ProviderId::Gemini, &mut models);

    ProviderCatalog {
        id: ProviderId::Gemini.as_str().into(),
        label: ProviderId::Gemini.label().into(),
        installed,
        models,
    }
}

/// Discovers Claude models from `%USERPROFILE%\.claude\cache\model-catalog\*-cc.json`
/// and `%USERPROFILE%\.claude\settings.json`, falling back cleanly when no local cache is present.
pub async fn discover_claude_models() -> ProviderCatalog {
    tokio::task::spawn_blocking(discover_claude_models_sync)
        .await
        .unwrap_or_else(|_| {
            let installed = resolve_claude_bin().is_some();
            ProviderCatalog {
                id: ProviderId::Claude.as_str().into(),
                label: ProviderId::Claude.label().into(),
                installed,
                models: fallback_claude_models(installed),
            }
        })
}

fn discover_claude_models_sync() -> ProviderCatalog {
    let installed = resolve_claude_bin().is_some();
    let claude_dir = user_home_dir().map(|h| h.join(".claude"));

    let mut models = claude_dir
        .as_ref()
        .and_then(|dir| find_latest_claude_catalog_file(&dir.join("cache").join("model-catalog")))
        .and_then(|path| std::fs::read_to_string(path).ok())
        .and_then(|raw| parse_claude_catalog_json(&raw, installed))
        .unwrap_or_else(|| fallback_claude_models(installed));

    if let Some(dir) = claude_dir
        && let Ok(settings_raw) = std::fs::read_to_string(dir.join("settings.json"))
    {
        merge_claude_settings_json(&settings_raw, installed, &mut models);
    }

    disambiguate_short_labels(ProviderId::Claude, &mut models);

    ProviderCatalog {
        id: ProviderId::Claude.as_str().into(),
        label: ProviderId::Claude.label().into(),
        installed,
        models,
    }
}

/// Resolves any provider + model ID + effort into CLI-ready arguments so future models work
/// directly without adding hardcoded enum variants.
pub fn resolve_raw_model(provider: &str, model_id: &str, effort: &str) -> ResolvedCliModel {
    let resolved_provider = ProviderId::parse_loose(provider)
        .or_else(|| ProviderId::infer_from_model_id(model_id))
        .unwrap_or(ProviderId::Claude);

    let raw_id = model_id.trim();
    let norm_effort = normalize_effort(effort);

    match resolved_provider {
        ProviderId::Gemini => {
            let (base_id, embedded_effort) = split_effort_suffix(raw_id);
            let final_effort = if !norm_effort.is_empty() {
                norm_effort
            } else {
                embedded_effort.unwrap_or_default()
            };
            let cli_model = if final_effort.is_empty() {
                base_id.to_string()
            } else {
                format!("{base_id}-{final_effort}")
            };
            ResolvedCliModel {
                provider: ProviderId::Gemini,
                cli_model,
                effort: final_effort,
                extra_args: Vec::new(),
            }
        }
        ProviderId::Claude => {
            let extra_args = if norm_effort.is_empty() {
                Vec::new()
            } else {
                vec!["--effort".into(), norm_effort.clone()]
            };
            ResolvedCliModel {
                provider: ProviderId::Claude,
                cli_model: raw_id.to_string(),
                effort: norm_effort,
                extra_args,
            }
        }
        ProviderId::Codex => {
            let extra_args = if norm_effort.is_empty() {
                Vec::new()
            } else {
                vec!["-c".into(), format!("model_reasoning_effort={norm_effort}")]
            };
            ResolvedCliModel {
                provider: ProviderId::Codex,
                cli_model: raw_id.to_string(),
                effort: norm_effort,
                extra_args,
            }
        }
    }
}

/// Bridges legacy [`opal_core::ModelId`] selections into [`ResolvedCliModel`]. Returns `None` for `T3Active`.
pub fn resolve_legacy_model(model: ModelId, deep: bool) -> Option<ResolvedCliModel> {
    match model {
        ModelId::ClaudeHaiku => Some(resolve_raw_model(
            "claude",
            "claude-haiku-5-5",
            if deep { "high" } else { "low" },
        )),
        ModelId::ClaudeOpus => Some(resolve_raw_model(
            "claude",
            "claude-opus-5-5",
            if deep { "high" } else { "medium" },
        )),
        ModelId::GeminiNeon => Some(resolve_raw_model(
            "gemini",
            "gemini-4-neon",
            if deep { "high" } else { "low" },
        )),
        ModelId::CodexTerra => Some(resolve_raw_model(
            "codex",
            "gpt-6.1-terra",
            if deep { "high" } else { "low" },
        )),
        ModelId::CodexAstra => Some(resolve_raw_model(
            "codex",
            "gpt-6.3-astra",
            if deep { "high" } else { "low" },
        )),
        ModelId::T3Active => None,
    }
}

// ---------------------------------------------------------------------------
// Codex cache parser & fallback
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct CodexModelsCache {
    #[serde(default)]
    models: Vec<CodexCacheEntry>,
}

#[derive(Debug, Deserialize)]
struct CodexCacheEntry {
    slug: String,
    #[serde(default)]
    display_name: Option<String>,
    #[serde(default)]
    default_reasoning_level: Option<String>,
    #[serde(default)]
    supported_reasoning_levels: Vec<CodexEffortItem>,
    #[serde(default)]
    visibility: Option<String>,
    #[serde(default)]
    supported_in_api: Option<bool>,
    #[serde(default)]
    priority: Option<u32>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum CodexEffortItem {
    Plain(String),
    Detailed { effort: String },
}

impl CodexEffortItem {
    fn as_str(&self) -> &str {
        match self {
            CodexEffortItem::Plain(s) => s.as_str(),
            CodexEffortItem::Detailed { effort } => effort.as_str(),
        }
    }
}

/// Parses Codex's `models_cache.json` payload into visible [`DiscoveredModel`] entries sorted by priority.
pub fn parse_codex_cache_json(json: &str, installed: bool) -> Option<Vec<DiscoveredModel>> {
    let cache: CodexModelsCache = serde_json::from_str(json).ok()?;
    if cache.models.is_empty() {
        return None;
    }

    let mut entries: Vec<(u32, usize, CodexCacheEntry)> = cache
        .models
        .into_iter()
        .enumerate()
        .filter(|(_, m)| {
            !m.slug.trim().is_empty()
                && !matches!(m.visibility.as_deref(), Some("hide") | Some("hidden"))
                && m.supported_in_api != Some(false)
        })
        .map(|(idx, m)| (m.priority.unwrap_or(u32::MAX), idx, m))
        .collect();

    if entries.is_empty() {
        return None;
    }

    entries.sort_by_key(|(prio, idx, _)| (*prio, *idx));

    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(entries.len());

    for (_, _, entry) in entries {
        let id = entry.slug.trim().to_string();
        if !seen.insert(id.to_ascii_lowercase()) {
            continue;
        }

        let mut efforts = normalize_effort_list(
            entry
                .supported_reasoning_levels
                .iter()
                .map(CodexEffortItem::as_str),
        );
        if efforts.is_empty() {
            efforts = vec!["low".into(), "medium".into(), "high".into()];
        }

        let default_effort = pick_default_effort(
            entry.default_reasoning_level.as_deref(),
            &efforts,
            "medium",
        );

        let (label, short) = format_model_labels(
            ProviderId::Codex,
            &id,
            entry.display_name.as_deref(),
        );

        out.push(DiscoveredModel {
            id,
            provider: ProviderId::Codex.as_str().into(),
            label,
            short,
            efforts,
            default_effort,
            available: installed,
        });
    }

    if out.is_empty() {
        None
    } else {
        disambiguate_short_labels(ProviderId::Codex, &mut out);
        Some(out)
    }
}

fn merge_codex_config_toml(toml_raw: &str, installed: bool, models: &mut Vec<DiscoveredModel>) {
    let mut configured_model: Option<String> = None;
    let mut configured_effort: Option<String> = None;

    for raw_line in toml_raw.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        // Only read top-level keys before the first `[section]` header.
        if line.starts_with('[') {
            break;
        }
        if let Some((key, val)) = line.split_once('=') {
            let key = key.trim();
            let val = strip_toml_string(val);
            if key == "model" && !val.is_empty() {
                configured_model = Some(val);
            } else if key == "model_reasoning_effort" && !val.is_empty() {
                configured_effort = Some(normalize_effort(&val));
            }
        }
    }

    if let Some(model_id) = configured_model {
        let already_exists = models
            .iter()
            .any(|m| m.id.eq_ignore_ascii_case(&model_id));
        if !already_exists {
            let efforts = vec![
                "low".into(),
                "medium".into(),
                "high".into(),
                "xhigh".into(),
                "max".into(),
            ];
            let default_effort =
                pick_default_effort(configured_effort.as_deref(), &efforts, "medium");
            let (label, short) = format_model_labels(ProviderId::Codex, &model_id, None);
            models.push(DiscoveredModel {
                id: model_id,
                provider: ProviderId::Codex.as_str().into(),
                label,
                short,
                efforts,
                default_effort,
                available: installed,
            });
        }
    }
}

fn strip_toml_string(raw: &str) -> String {
    let without_comment = raw.split('#').next().unwrap_or(raw).trim();
    without_comment
        .trim_matches('"')
        .trim_matches('\'')
        .trim()
        .to_string()
}

/// Clean fallback Codex catalog used when `models_cache.json` is missing or unreadable.
pub fn fallback_codex_models(installed: bool) -> Vec<DiscoveredModel> {
    let specs: &[(&str, &str, &str, &[&str])] = &[
        (
            "gpt-6.3-astra",
            "GPT-6.3 Astra",
            "low",
            &["low", "medium", "high", "xhigh", "max", "ultra", "persistent"],
        ),
        (
            "gpt-6.2-astra",
            "GPT-6.2 Astra",
            "low",
            &["low", "medium", "high", "xhigh", "max", "ultra"],
        ),
        (
            "gpt-6.2-sol",
            "GPT-6.2 Sol",
            "low",
            &["low", "medium", "high", "xhigh", "max", "ultra"],
        ),
        (
            "gpt-6.1-terra",
            "GPT-6.1 Terra",
            "low",
            &["low", "medium", "high", "xhigh", "max", "ultra"],
        ),
        (
            "gpt-6.1-sol",
            "GPT-6.1 Sol",
            "low",
            &["low", "medium", "high", "xhigh", "max", "ultra"],
        ),
        (
            "gpt-6-astra",
            "GPT-6 Astra",
            "low",
            &["low", "medium", "high", "xhigh", "max", "ultra"],
        ),
        (
            "gpt-6-luna",
            "GPT-6 Luna",
            "medium",
            &["low", "medium", "high", "xhigh", "max"],
        ),
    ];

    let mut out: Vec<DiscoveredModel> = specs
        .iter()
        .map(|(id, display, default_effort, efforts)| {
            let (label, short) = format_model_labels(ProviderId::Codex, id, Some(display));
            DiscoveredModel {
                id: (*id).into(),
                provider: ProviderId::Codex.as_str().into(),
                label,
                short,
                efforts: efforts.iter().map(|e| (*e).into()).collect(),
                default_effort: (*default_effort).into(),
                available: installed,
            }
        })
        .collect();
    disambiguate_short_labels(ProviderId::Codex, &mut out);
    out
}

// ---------------------------------------------------------------------------
// Claude cache & settings parser + fallback
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct ClaudeCatalogFile {
    catalog: Option<ClaudeCatalogBody>,
}

#[derive(Debug, Deserialize)]
struct ClaudeCatalogBody {
    config: Option<ClaudeCatalogConfig>,
}

#[derive(Debug, Deserialize)]
struct ClaudeCatalogConfig {
    #[serde(default)]
    models: Vec<ClaudeCatalogEntry>,
}

#[derive(Debug, Deserialize)]
struct ClaudeCatalogEntry {
    id: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    section: Option<String>,
    #[serde(default)]
    quick_select: Option<bool>,
    #[serde(default)]
    runtime: Option<ClaudeRuntimeSpec>,
    #[serde(default)]
    thinking: Option<ClaudeThinkingSpec>,
}

#[derive(Debug, Deserialize)]
struct ClaudeRuntimeSpec {
    #[serde(default)]
    effort_levels: Vec<String>,
    #[serde(default)]
    default_effort: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ClaudeThinkingSpec {
    #[serde(default)]
    effort_options: Vec<ClaudeEffortOption>,
}

#[derive(Debug, Deserialize)]
struct ClaudeEffortOption {
    id: String,
}

fn find_latest_claude_catalog_file(dir: &Path) -> Option<PathBuf> {
    let entries = std::fs::read_dir(dir).ok()?;
    let mut primary: Vec<(SystemTime, PathBuf)> = Vec::new();
    let mut secondary: Vec<(SystemTime, PathBuf)> = Vec::new();

    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.ends_with(".json") || name.ends_with(".badges.json") {
            continue;
        }
        let mtime = entry
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(UNIX_EPOCH);
        if name.ends_with("-cc.json") {
            primary.push((mtime, path));
        } else {
            secondary.push((mtime, path));
        }
    }

    primary.sort_by_key(|(t, _)| *t);
    if let Some((_, p)) = primary.pop() {
        return Some(p);
    }
    secondary.sort_by_key(|(t, _)| *t);
    secondary.pop().map(|(_, p)| p)
}

/// Parses Claude Code's local `model-catalog/*-cc.json` file into current [`DiscoveredModel`] entries.
pub fn parse_claude_catalog_json(json: &str, installed: bool) -> Option<Vec<DiscoveredModel>> {
    let parsed: ClaudeCatalogFile = serde_json::from_str(json).ok()?;
    let entries = parsed.catalog?.config?.models;
    if entries.is_empty() {
        return None;
    }

    let has_main = entries
        .iter()
        .any(|m| m.section.as_deref() == Some("main") || m.quick_select == Some(true));

    let mut seen = HashSet::new();
    let mut out = Vec::new();

    for entry in entries {
        let id = entry.id.trim().to_string();
        if id.is_empty() {
            continue;
        }
        if has_main
            && entry.section.as_deref() == Some("overflow")
            && entry.quick_select != Some(true)
        {
            continue;
        }
        if !seen.insert(id.to_ascii_lowercase()) {
            continue;
        }

        let mut efforts = entry
            .runtime
            .as_ref()
            .map(|rt| normalize_effort_list(rt.effort_levels.iter().map(String::as_str)))
            .unwrap_or_default();

        if efforts.is_empty()
            && let Some(thinking) = &entry.thinking
        {
            efforts = normalize_effort_list(thinking.effort_options.iter().map(|o| o.id.as_str()));
        }

        if efforts.is_empty() {
            efforts = default_claude_efforts();
        }

        let default_effort = pick_default_effort(
            entry
                .runtime
                .as_ref()
                .and_then(|rt| rt.default_effort.as_deref()),
            &efforts,
            "medium",
        );

        let (label, short) = format_model_labels(ProviderId::Claude, &id, entry.name.as_deref());

        out.push(DiscoveredModel {
            id,
            provider: ProviderId::Claude.as_str().into(),
            label,
            short,
            efforts,
            default_effort,
            available: installed,
        });
    }

    if out.is_empty() {
        None
    } else {
        disambiguate_short_labels(ProviderId::Claude, &mut out);
        Some(out)
    }
}

fn merge_claude_settings_json(
    settings_raw: &str,
    installed: bool,
    models: &mut Vec<DiscoveredModel>,
) {
    let Ok(val) = serde_json::from_str::<Value>(settings_raw) else {
        return;
    };
    let Some(obj) = val.as_object() else {
        return;
    };

    // 1. Honor per-model `modelSettings` (adds any custom model IDs and respects configured effortLevel).
    if let Some(ms_obj) = obj.get("modelSettings").and_then(Value::as_object) {
        for (model_id, cfg) in ms_obj {
            let trimmed = model_id.trim();
            if !is_concrete_claude_model_id(trimmed) {
                continue;
            }
            let pref_effort = cfg
                .get("effortLevel")
                .and_then(Value::as_str)
                .map(normalize_effort)
                .filter(|e| !e.is_empty());

            if let Some(existing) = models.iter_mut().find(|m| m.id.eq_ignore_ascii_case(trimmed)) {
                if let Some(eff) = pref_effort
                    && existing.efforts.iter().any(|e| e == &eff)
                {
                    existing.default_effort = eff;
                }
            } else {
                let efforts = default_claude_efforts();
                let default_effort = pick_default_effort(pref_effort.as_deref(), &efforts, "medium");
                let (label, short) = format_model_labels(ProviderId::Claude, trimmed, None);
                models.push(DiscoveredModel {
                    id: trimmed.to_string(),
                    provider: ProviderId::Claude.as_str().into(),
                    label,
                    short,
                    efforts,
                    default_effort,
                    available: installed,
                });
            }
        }
    }

    // 2. Include any concrete model IDs listed in `availableModels` or `model`.
    let mut extras: Vec<String> = Vec::new();
    if let Some(arr) = obj.get("availableModels").and_then(Value::as_array) {
        for item in arr {
            if let Some(s) = item.as_str() {
                extras.push(s.trim().to_string());
            }
        }
    }
    if let Some(m) = obj.get("model").and_then(Value::as_str) {
        extras.push(m.trim().to_string());
    }

    for extra_id in extras {
        if !is_concrete_claude_model_id(&extra_id) {
            continue;
        }
        if models.iter().any(|m| m.id.eq_ignore_ascii_case(&extra_id)) {
            continue;
        }
        let efforts = default_claude_efforts();
        let (label, short) = format_model_labels(ProviderId::Claude, &extra_id, None);
        models.push(DiscoveredModel {
            id: extra_id,
            provider: ProviderId::Claude.as_str().into(),
            label,
            short,
            efforts,
            default_effort: "medium".into(),
            available: installed,
        });
    }
}

fn is_concrete_claude_model_id(id: &str) -> bool {
    let lower = id.to_ascii_lowercase();
    lower.starts_with("claude-") && lower.len() > "claude-".len()
}

fn default_claude_efforts() -> Vec<String> {
    vec![
        "low".into(),
        "medium".into(),
        "high".into(),
        "xhigh".into(),
        "max".into(),
    ]
}

/// Clean fallback Claude catalog used when the local Claude model-catalog cache is absent.
pub fn fallback_claude_models(installed: bool) -> Vec<DiscoveredModel> {
    let specs: &[(&str, &str)] = &[
        ("claude-haiku-5-5", "Haiku 5.5"),
        ("claude-sonnet-5-5", "Sonnet 5.5"),
        ("claude-opus-5-5", "Opus 5.5"),
        ("claude-fable-5-2", "Fable 5.2"),
    ];

    let mut out: Vec<DiscoveredModel> = specs
        .iter()
        .map(|(id, display)| {
            let (label, short) = format_model_labels(ProviderId::Claude, id, Some(display));
            DiscoveredModel {
                id: (*id).into(),
                provider: ProviderId::Claude.as_str().into(),
                label,
                short,
                efforts: default_claude_efforts(),
                default_effort: "medium".into(),
                available: installed,
            }
        })
        .collect();
    disambiguate_short_labels(ProviderId::Claude, &mut out);
    out
}

// ---------------------------------------------------------------------------
// Gemini / Antigravity (`agy models`) runner, parser & fallback
// ---------------------------------------------------------------------------

async fn run_agy_models(bin: &Path, timeout: Duration) -> Option<String> {
    let mut cmd = crate::subscription_command(bin);
    cmd.arg("models")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let child = cmd.spawn().ok()?;
    let output = match tokio::time::timeout(timeout, child.wait_with_output()).await {
        Ok(Ok(out)) => out,
        Ok(Err(err)) => {
            tracing::debug!(error = %err, "agy models wait failed");
            return None;
        }
        Err(_) => {
            tracing::debug!(timeout_ms = timeout.as_millis(), "agy models timed out");
            return None;
        }
    };

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let combined = if stdout.trim().is_empty() {
        stderr.into_owned()
    } else if stderr.trim().is_empty() {
        stdout.into_owned()
    } else {
        format!("{stdout}\n{stderr}")
    };

    Some(combined)
}

/// Parsed `agy models` output, or the fallback catalog: unavailable when `agy` is signed out,
/// so the picker never offers a model that fails on every turn.
pub(crate) fn gemini_models_from_agy_output(output: &str) -> Vec<DiscoveredModel> {
    parse_agy_models_output(output, true)
        .unwrap_or_else(|| fallback_gemini_models(!looks_like_agy_auth_error(output)))
}

fn looks_like_agy_auth_error(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("please sign in")
        || lower.contains("sign in to")
        || lower.contains("not signed in")
        || lower.contains("not logged in")
        || lower.contains("login required")
        || lower.contains("authentication required")
        || lower.contains("unauthorized")
}

/// Parses output from `agy models` (plain lines, bulleted tables, suffixed effort variants, or JSON)
/// into grouped [`DiscoveredModel`] entries. Returns `None` when signed out or no models were found.
pub fn parse_agy_models_output(output: &str, installed: bool) -> Option<Vec<DiscoveredModel>> {
    let cleaned = strip_ansi(output);
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return None;
    }

    // 1. JSON array/envelope support if a future `agy models` outputs structured JSON.
    if (trimmed.starts_with('{') || trimmed.starts_with('['))
        && let Ok(val) = serde_json::from_str::<Value>(trimmed)
        && let Some(models) = parse_agy_models_json(&val, installed)
    {
        return Some(models);
    }

    // 2. Line-oriented CLI output parser.
    struct Acc {
        id: String,
        display_name: Option<String>,
        efforts: Vec<String>,
        default_effort: Option<String>,
    }

    let mut order: Vec<String> = Vec::new();
    let mut by_base: HashMap<String, Acc> = HashMap::new();

    for raw_line in cleaned.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let lower = line.to_ascii_lowercase();
        if lower.starts_with("fetching ")
            || lower.starts_with("available models")
            || lower.starts_with("error:")
            || lower.starts_with("usage:")
            || lower.contains("please sign in")
            || lower.starts_with("model ")
            || lower.chars().all(|c| matches!(c, '-' | '=' | '_' | ' '))
        {
            continue;
        }

        let stripped = line
            .trim_start_matches(['-', '*', '•', '>', ' ', '\t'])
            .trim();
        if stripped.is_empty() {
            continue;
        }

        let mut parts = stripped.splitn(2, char::is_whitespace);
        let first_token = parts.next().unwrap_or("").trim_end_matches(&[':', ','][..]);
        let rest = parts.next().unwrap_or("").trim();

        if !looks_like_agy_model_slug(first_token) {
            continue;
        }

        let slug = first_token.to_ascii_lowercase();
        let (base_raw, suffix_effort) = split_effort_suffix(&slug);
        let base_id = base_raw.to_string();
        let is_default_line = lower.contains("default") || line.starts_with('*');

        let entry = by_base.entry(base_id.clone()).or_insert_with(|| {
            order.push(base_id.clone());
            Acc {
                id: base_id,
                display_name: None,
                efforts: Vec::new(),
                default_effort: None,
            }
        });

        if let Some(eff) = suffix_effort {
            if !entry.efforts.iter().any(|e| e == &eff) {
                entry.efforts.push(eff.clone());
            }
            if is_default_line && entry.default_effort.is_none() {
                entry.default_effort = Some(eff);
            }
        } else {
            let inline_efforts = extract_inline_efforts(rest);
            for eff in inline_efforts {
                if !entry.efforts.iter().any(|e| e == &eff) {
                    entry.efforts.push(eff);
                }
            }
        }

        if entry.display_name.is_none()
            && let Some(label_candidate) = extract_agy_display_label(rest)
        {
            entry.display_name = Some(label_candidate);
        }
    }

    if order.is_empty() {
        return None;
    }

    let mut out = Vec::with_capacity(order.len());
    for base_id in order {
        let Some(acc) = by_base.remove(&base_id) else {
            continue;
        };
        let mut efforts = normalize_effort_list(acc.efforts.iter().map(String::as_str));
        if efforts.is_empty() {
            efforts = vec!["low".into(), "medium".into(), "high".into()];
        }
        let fallback_default = if acc.id.contains("neon") || acc.id.contains("hydrogen") {
            "low"
        } else {
            "medium"
        };
        let default_effort =
            pick_default_effort(acc.default_effort.as_deref(), &efforts, fallback_default);
        let (label, short) =
            format_model_labels(ProviderId::Gemini, &acc.id, acc.display_name.as_deref());

        out.push(DiscoveredModel {
            id: acc.id,
            provider: ProviderId::Gemini.as_str().into(),
            label,
            short,
            efforts,
            default_effort,
            available: installed,
        });
    }

    disambiguate_short_labels(ProviderId::Gemini, &mut out);
    Some(out)
}

fn parse_agy_models_json(val: &Value, installed: bool) -> Option<Vec<DiscoveredModel>> {
    let items = match val {
        Value::Array(arr) => arr.as_slice(),
        Value::Object(map) => map.get("models").and_then(Value::as_array)?.as_slice(),
        _ => return None,
    };

    let mut synthetic_lines = String::new();
    let mut direct_models: Vec<DiscoveredModel> = Vec::new();
    let mut seen = HashSet::new();

    for item in items {
        match item {
            Value::String(s) => {
                synthetic_lines.push_str(s);
                synthetic_lines.push('\n');
            }
            Value::Object(map) => {
                let Some(raw_id) = map
                    .get("id")
                    .or_else(|| map.get("model"))
                    .or_else(|| map.get("slug"))
                    .and_then(Value::as_str)
                else {
                    continue;
                };
                let normalized_id = raw_id.trim().to_ascii_lowercase();
                let (base_id, suffix_effort) = split_effort_suffix(&normalized_id);
                let name = map
                    .get("label")
                    .or_else(|| map.get("name"))
                    .or_else(|| map.get("display_name"))
                    .and_then(Value::as_str);
                let mut efforts: Vec<String> = map
                    .get("efforts")
                    .or_else(|| map.get("effort_levels"))
                    .and_then(Value::as_array)
                    .map(|arr| {
                        normalize_effort_list(arr.iter().filter_map(Value::as_str))
                    })
                    .unwrap_or_default();
                if let Some(se) = suffix_effort
                    && !efforts.iter().any(|e| e == &se)
                {
                    efforts.push(se);
                }

                if let Some(existing) = direct_models.iter_mut().find(|m| m.id == base_id) {
                    for e in efforts {
                        if !existing.efforts.iter().any(|x| x == &e) {
                            existing.efforts.push(e);
                        }
                    }
                    existing.efforts =
                        normalize_effort_list(existing.efforts.iter().map(String::as_str));
                    continue;
                }

                if !seen.insert(base_id.to_string()) {
                    continue;
                }
                if efforts.is_empty() {
                    efforts = vec!["low".into(), "medium".into(), "high".into()];
                }
                let default_effort = pick_default_effort(
                    map.get("default_effort").and_then(Value::as_str),
                    &efforts,
                    "low",
                );
                let (label, short) = format_model_labels(ProviderId::Gemini, base_id, name);
                direct_models.push(DiscoveredModel {
                    id: base_id.to_string(),
                    provider: ProviderId::Gemini.as_str().into(),
                    label,
                    short,
                    efforts,
                    default_effort,
                    available: installed,
                });
            }
            _ => {}
        }
    }

    if !direct_models.is_empty() {
        disambiguate_short_labels(ProviderId::Gemini, &mut direct_models);
        return Some(direct_models);
    }
    if !synthetic_lines.is_empty() {
        return parse_agy_models_output(&synthetic_lines, installed);
    }
    None
}

fn looks_like_agy_model_slug(token: &str) -> bool {
    if token.len() < 4 || !token.contains('-') {
        return false;
    }
    let valid_chars = token
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '.' | '_'));
    if !valid_chars {
        return false;
    }
    let lower = token.to_ascii_lowercase();
    let starts_valid = lower
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic());
    if !starts_valid {
        return false;
    }
    // Reject CLI flags or error tokens that happen to contain hyphens.
    if lower.starts_with('-') || lower.ends_with('-') {
        return false;
    }
    lower.starts_with("gemini-")
        || lower.starts_with("agy-")
        || lower.contains("-neon")
        || lower.contains("-carbon")
        || lower.contains("-hydrogen")
        || lower.chars().any(|c| c.is_ascii_digit())
}

fn extract_inline_efforts(rest: &str) -> Vec<String> {
    if rest.is_empty() {
        return Vec::new();
    }
    let lower = rest.to_ascii_lowercase();
    let candidate_slice = if let Some(idx) = lower.find("efforts:") {
        &lower[idx + "efforts:".len()..]
    } else if let Some(idx) = lower.find("effort:") {
        &lower[idx + "effort:".len()..]
    } else if let (Some(open), Some(close)) = (lower.find('['), lower.rfind(']'))
        && close > open
    {
        &lower[open + 1..close]
    } else {
        return Vec::new();
    };

    let found: Vec<&str> = candidate_slice
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|tok| is_known_effort(tok))
        .collect();
    normalize_effort_list(found.into_iter())
}

fn extract_agy_display_label(rest: &str) -> Option<String> {
    if rest.is_empty() {
        return None;
    }
    let mut cleaned = rest.to_string();
    // Drop `[efforts]` brackets and `efforts: ...` annotations before building display label.
    if let Some(idx) = cleaned.to_ascii_lowercase().find("efforts:") {
        cleaned.truncate(idx);
    }
    if let Some(idx) = cleaned.to_ascii_lowercase().find("effort:") {
        cleaned.truncate(idx);
    }
    if let Some(open) = cleaned.find('[')
        && let Some(close) = cleaned[open..].find(']')
    {
        cleaned.replace_range(open..=open + close, " ");
    }
    // Strip parenthesized qualifiers like `(Low)`, `(High)`, `(default)`, `(efforts: ...)`.
    while let Some(open) = cleaned.find('(') {
        if let Some(close_rel) = cleaned[open..].find(')') {
            let inner = cleaned[open + 1..open + close_rel].trim().to_ascii_lowercase();
            let drop_inner = inner.is_empty()
                || inner == "default"
                || inner.contains("effort")
                || is_known_effort(&inner);
            if drop_inner {
                cleaned.replace_range(open..=open + close_rel, " ");
            } else {
                // Keep meaningful words without parentheses.
                let replacement = format!(" {} ", &cleaned[open + 1..open + close_rel]);
                cleaned.replace_range(open..=open + close_rel, &replacement);
            }
        } else {
            break;
        }
    }

    let sanitized = sanitize_label(&cleaned);
    // Strip a trailing bare effort word if the line was e.g. `Gemini 4 Neon High`.
    let words: Vec<&str> = sanitized.split_whitespace().collect();
    let trimmed_words = if words.len() >= 3
        && words
            .last()
            .is_some_and(|w| is_known_effort(&w.to_ascii_lowercase()))
    {
        &words[..words.len() - 1]
    } else {
        &words[..]
    };

    let result = trimmed_words.join(" ");
    if result.is_empty() {
        None
    } else {
        Some(result)
    }
}

/// Clean fallback Antigravity / Gemini catalog used when `agy` is signed out, missing, or timed out.
pub fn fallback_gemini_models(installed: bool) -> Vec<DiscoveredModel> {
    let specs: &[(&str, &str, &str)] = &[
        ("gemini-4-neon", "Gemini 4 Neon", "low"),
        ("gemini-4-carbon", "Gemini 4 Carbon", "medium"),
        ("gemini-4-hydrogen", "Gemini 4 Hydrogen", "low"),
    ];

    let mut out: Vec<DiscoveredModel> = specs
        .iter()
        .map(|(id, display, default_effort)| {
            let (label, short) = format_model_labels(ProviderId::Gemini, id, Some(display));
            DiscoveredModel {
                id: (*id).into(),
                provider: ProviderId::Gemini.as_str().into(),
                label,
                short,
                efforts: vec!["low".into(), "medium".into(), "high".into()],
                default_effort: (*default_effort).into(),
                available: installed,
            }
        })
        .collect();
    disambiguate_short_labels(ProviderId::Gemini, &mut out);
    out
}

// ---------------------------------------------------------------------------
// Label formatting, effort normalization & typography sanitization
// ---------------------------------------------------------------------------

/// Removes parentheses and em/en dashes from UI labels and collapses repeated whitespace.
pub fn sanitize_label(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '(' | ')' | '\u{2014}' | '\u{2013}' => out.push(' '),
            _ => out.push(ch),
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Formats a clean `(label, short)` pair for any discovered model with zero parentheses and zero em dashes.
pub fn format_model_labels(
    provider: ProviderId,
    id: &str,
    display_name: Option<&str>,
) -> (String, String) {
    let cleaned_display = display_name
        .map(sanitize_label)
        .filter(|s| !s.is_empty());

    match provider {
        ProviderId::Codex => {
            let label = match cleaned_display {
                Some(disp) => normalize_gpt_spacing(&disp),
                None => humanize_codex_slug(id),
            };
            let short = short_codex_label(&label);
            (sanitize_label(&label), sanitize_label(&short))
        }
        ProviderId::Claude => {
            let base = match cleaned_display {
                Some(disp) => disp,
                None => humanize_claude_slug(id),
            };
            let label = if base.to_ascii_lowercase().starts_with("claude ") {
                base.clone()
            } else {
                format!("Claude {base}")
            };
            let short = label
                .strip_prefix("Claude ")
                .unwrap_or(&label)
                .to_string();
            (sanitize_label(&label), sanitize_label(&short))
        }
        ProviderId::Gemini => {
            let label = match cleaned_display {
                Some(disp) => {
                    if disp.to_ascii_lowercase().starts_with("gemini ") {
                        disp
                    } else {
                        format!("Gemini {disp}")
                    }
                }
                None => humanize_gemini_slug(id),
            };
            let short = short_gemini_label(&label);
            (sanitize_label(&label), sanitize_label(&short))
        }
    }
}

/// Replaces `GPT-6.3-Astra` with `GPT-6.3 Astra` while preserving `GPT-6.3`.
fn normalize_gpt_spacing(display: &str) -> String {
    let parts: Vec<&str> = display.split('-').collect();
    if parts.len() >= 3 && parts[0].eq_ignore_ascii_case("gpt") {
        let mut out = format!("GPT-{}", parts[1]);
        for part in &parts[2..] {
            if !part.is_empty() {
                out.push(' ');
                out.push_str(part);
            }
        }
        return out;
    }
    display.to_string()
}

fn humanize_codex_slug(id: &str) -> String {
    let parts: Vec<&str> = id.split('-').filter(|p| !p.is_empty()).collect();
    if parts.is_empty() {
        return "Codex".into();
    }
    if parts[0].eq_ignore_ascii_case("gpt") && parts.len() >= 2 {
        let mut out = format!("GPT-{}", parts[1]);
        for p in &parts[2..] {
            out.push(' ');
            out.push_str(&title_case_token(p));
        }
        return out;
    }
    parts
        .iter()
        .map(|p| title_case_token(p))
        .collect::<Vec<_>>()
        .join(" ")
}

fn short_codex_label(label: &str) -> String {
    if let Some(rest) = label
        .strip_prefix("GPT-")
        .or_else(|| label.strip_prefix("gpt-"))
    {
        return rest.replace('-', " ");
    }
    label.to_string()
}

fn humanize_claude_slug(id: &str) -> String {
    let mut parts: Vec<&str> = id.split('-').filter(|p| !p.is_empty()).collect();
    if parts
        .first()
        .is_some_and(|p| p.eq_ignore_ascii_case("claude"))
    {
        parts.remove(0);
    }
    // Strip 8-digit build date suffix like `20251001`.
    if parts
        .last()
        .is_some_and(|p| p.len() == 8 && p.chars().all(|c| c.is_ascii_digit()))
    {
        parts.pop();
    }
    if parts.is_empty() {
        return "Claude".into();
    }

    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < parts.len() {
        let cur = parts[i];
        if i + 1 < parts.len()
            && cur.chars().all(|c| c.is_ascii_digit())
            && parts[i + 1].chars().all(|c| c.is_ascii_digit())
        {
            out.push(format!("{cur}.{}", parts[i + 1]));
            i += 2;
        } else {
            out.push(title_case_token(cur));
            i += 1;
        }
    }
    out.join(" ")
}

fn humanize_gemini_slug(id: &str) -> String {
    let parts: Vec<&str> = id.split('-').filter(|p| !p.is_empty()).collect();
    if parts.is_empty() {
        return "Gemini".into();
    }
    parts
        .iter()
        .map(|p| title_case_token(p))
        .collect::<Vec<_>>()
        .join(" ")
}

fn short_gemini_label(label: &str) -> String {
    let rest = label
        .strip_prefix("Gemini ")
        .or_else(|| label.strip_prefix("gemini "))
        .unwrap_or(label);
    // Keep the version even when only one generation is installed.
    rest.to_string()
}

/// Ensures no two models within a provider collide on `short` (e.g., `gemini-4-neon` + `gemini-5-neon`
/// become `"4 Neon"` and `"5 Neon"` automatically).
fn disambiguate_short_labels(provider: ProviderId, models: &mut [DiscoveredModel]) {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for m in models.iter() {
        *counts.entry(m.short.to_ascii_lowercase()).or_insert(0) += 1;
    }

    for m in models.iter_mut() {
        if counts.get(&m.short.to_ascii_lowercase()).copied().unwrap_or(0) > 1 {
            let expanded = match provider {
                ProviderId::Gemini => m
                    .label
                    .strip_prefix("Gemini ")
                    .unwrap_or(&m.label)
                    .to_string(),
                ProviderId::Claude => m
                    .label
                    .strip_prefix("Claude ")
                    .unwrap_or(&m.label)
                    .to_string(),
                ProviderId::Codex => short_codex_label(&m.label),
            };
            m.short = sanitize_label(&expanded);
        }
    }
}

fn title_case_token(tok: &str) -> String {
    let mut chars = tok.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut out = String::with_capacity(tok.len());
    out.extend(first.to_uppercase());
    out.push_str(chars.as_str());
    out
}

fn is_known_effort(raw: &str) -> bool {
    let lower = raw.trim().to_ascii_lowercase();
    EFFORT_ORDER.contains(&lower.as_str())
}

fn normalize_effort(raw: &str) -> String {
    raw.trim().to_ascii_lowercase()
}

fn split_effort_suffix(id: &str) -> (&str, Option<String>) {
    if let Some((prefix, suffix)) = id.rsplit_once('-')
        && !prefix.is_empty()
        && is_known_effort(suffix)
    {
        return (prefix, Some(suffix.to_ascii_lowercase()));
    }
    (id, None)
}

fn normalize_effort_list<'a>(items: impl Iterator<Item = &'a str>) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out: Vec<String> = Vec::new();
    for item in items {
        let norm = normalize_effort(item);
        if norm.is_empty() {
            continue;
        }
        if seen.insert(norm.clone()) {
            out.push(norm);
        }
    }
    out.sort_by_key(|e| {
        EFFORT_ORDER
            .iter()
            .position(|known| *known == e.as_str())
            .unwrap_or(EFFORT_ORDER.len())
    });
    out
}

fn pick_default_effort(candidate: Option<&str>, efforts: &[String], preferred: &str) -> String {
    if let Some(cand) = candidate.map(normalize_effort)
        && !cand.is_empty()
        && efforts.iter().any(|e| e == &cand)
    {
        return cand;
    }
    if efforts.iter().any(|e| e == preferred) {
        return preferred.to_string();
    }
    if efforts.iter().any(|e| e == "medium") {
        return "medium".to_string();
    }
    if efforts.iter().any(|e| e == "low") {
        return "low".to_string();
    }
    efforts.first().cloned().unwrap_or_else(|| "medium".into())
}

fn strip_ansi(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for c in chars.by_ref() {
                if c.is_ascii_alphabetic() {
                    break;
                }
            }
            continue;
        }
        out.push(ch);
    }
    out
}

// ---------------------------------------------------------------------------
// Local environment & CLI binary resolution
// ---------------------------------------------------------------------------

fn user_home_dir() -> Option<PathBuf> {
    std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
}

fn codex_home_dir() -> Option<PathBuf> {
    std::env::var_os("CODEX_HOME")
        .map(PathBuf::from)
        .or_else(|| user_home_dir().map(|h| h.join(".codex")))
}

fn resolve_claude_bin() -> Option<PathBuf> {
    if let Some(appdata) = std::env::var_os("APPDATA") {
        let native = PathBuf::from(&appdata)
            .join("npm")
            .join("node_modules")
            .join("@anthropic-ai")
            .join("claude-code")
            .join("bin")
            .join("claude.exe");
        if native.is_file() {
            return Some(native);
        }
        let shim = PathBuf::from(appdata).join("npm").join("claude.cmd");
        if shim.is_file() {
            return Some(shim);
        }
    }
    if let Some(home) = user_home_dir() {
        let local = home.join(".local").join("bin").join("claude.exe");
        if local.is_file() {
            return Some(local);
        }
    }
    find_in_path(&["claude.exe", "claude.cmd", "claude.ps1", "claude"])
}

fn resolve_agy_bin() -> Option<PathBuf> {
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        let candidate = PathBuf::from(local).join("agy").join("bin").join("agy.exe");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    find_in_path(&["agy.exe", "agy.cmd", "agy"])
}

fn resolve_codex_bin() -> Option<PathBuf> {
    if let Some(p) = find_in_path(&["codex.exe", "codex.cmd", "codex.ps1", "codex"]) {
        return Some(p);
    }
    if let Some(appdata) = std::env::var_os("APPDATA") {
        for name in ["codex.exe", "codex.cmd", "codex.ps1"] {
            let candidate = PathBuf::from(&appdata).join("npm").join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn find_in_path(names: &[&str]) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        for name in names {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis().min(u64::MAX as u128) as u64)
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_clean_typography(model: &DiscoveredModel) {
        for text in [&model.label, &model.short] {
            assert!(!text.contains('('), "unexpected '(' in {text:?}");
            assert!(!text.contains(')'), "unexpected ')' in {text:?}");
            assert!(!text.contains('\u{2014}'), "unexpected em dash in {text:?}");
            assert!(!text.contains('\u{2013}'), "unexpected en dash in {text:?}");
            assert!(!text.trim().is_empty(), "empty label for {}", model.id);
        }
    }

    #[test]
    fn parse_real_codex_models_cache_sample() {
        let sample = r#"{
            "fetched_at": "2026-12-16T00:00:00Z",
            "models": [
                {
                    "slug": "gpt-6.1-terra",
                    "display_name": "GPT-6.1 Terra",
                    "default_reasoning_level": "low",
                    "supported_reasoning_levels": [
                        {"effort": "low", "description": "Fast"},
                        {"effort": "medium", "description": "Balanced"},
                        {"effort": "high", "description": "Deep"},
                        {"effort": "xhigh", "description": "Extra"},
                        {"effort": "max", "description": "Maximum"},
                        {"effort": "ultra", "description": "Ultra"}
                    ],
                    "visibility": "list",
                    "supported_in_api": true,
                    "priority": 5
                },
                {
                    "slug": "gpt-6.3-astra",
                    "display_name": "GPT-6.3-Astra",
                    "default_reasoning_level": "low",
                    "supported_reasoning_levels": [
                        {"effort": "low", "description": "Fast"},
                        {"effort": "medium", "description": "Balanced"},
                        {"effort": "high", "description": "Deep"},
                        {"effort": "xhigh", "description": "Extra"},
                        {"effort": "max", "description": "Maximum"},
                        {"effort": "ultra", "description": "Ultra"},
                        {"effort": "persistent", "description": "Persistent"}
                    ],
                    "visibility": "list",
                    "supported_in_api": true,
                    "priority": 1
                },
                {
                    "slug": "gpt-reserve",
                    "display_name": "GPT-Reserve",
                    "default_reasoning_level": "medium",
                    "supported_reasoning_levels": [{"effort": "medium"}],
                    "visibility": "hide",
                    "supported_in_api": true,
                    "priority": 4
                },
                {
                    "slug": "gpt-7.0-nova",
                    "display_name": "GPT-7.0-Nova (Preview) — Fast",
                    "default_reasoning_level": "high",
                    "supported_reasoning_levels": ["low", "high", "max"],
                    "visibility": "list",
                    "supported_in_api": true,
                    "priority": 2
                }
            ]
        }"#;

        let models = parse_codex_cache_json(sample, true).expect("should parse codex cache");
        assert_eq!(models.len(), 3, "hidden gpt-reserve must be excluded");

        // Sorted by priority: 1 (gpt-6.3-astra), 2 (gpt-7.0-nova), 5 (gpt-6.1-terra).
        assert_eq!(models[0].id, "gpt-6.3-astra");
        assert_eq!(models[0].provider, "codex");
        assert_eq!(models[0].label, "GPT-6.3 Astra");
        assert_eq!(models[0].short, "6.3 Astra");
        assert_eq!(models[0].default_effort, "low");
        assert_eq!(
            models[0].efforts,
            vec!["low", "medium", "high", "xhigh", "max", "ultra", "persistent"]
        );
        assert!(models[0].available);

        // Future model with string-only reasoning levels + dirty label gets sanitized cleanly.
        assert_eq!(models[1].id, "gpt-7.0-nova");
        assert_eq!(models[1].label, "GPT-7.0 Nova Preview Fast");
        assert_eq!(models[1].default_effort, "high");
        assert_eq!(models[1].efforts, vec!["low", "high", "max"]);

        assert_eq!(models[2].id, "gpt-6.1-terra");
        assert_eq!(models[2].short, "6.1 Terra");

        for m in &models {
            assert_clean_typography(m);
        }
    }

    #[test]
    fn parse_real_claude_catalog_and_settings_overlay() {
        let catalog_json = r#"{
            "version": 2,
            "fetchedAt": 1797377812014,
            "catalog": {
                "surface": "cc",
                "config": {
                    "id": "cc",
                    "models": [
                        {
                            "id": "claude-opus-5-5",
                            "name": "Opus 5.5",
                            "short_name": "Opus",
                            "section": "main",
                            "quick_select": true,
                            "runtime": {
                                "effort_levels": ["low", "medium", "high", "xhigh", "max"],
                                "default_effort": "medium"
                            }
                        },
                        {
                            "id": "claude-sonnet-5-5",
                            "name": "Sonnet 5.5",
                            "section": "main",
                            "quick_select": true,
                            "runtime": {
                                "effort_levels": ["low", "medium", "high", "xhigh", "max"],
                                "default_effort": "medium"
                            }
                        },
                        {
                            "id": "claude-fable-5-2",
                            "name": "Fable 5.2",
                            "section": "main",
                            "quick_select": true,
                            "runtime": {
                                "effort_levels": ["low", "medium", "high", "xhigh", "max"],
                                "default_effort": "medium"
                            }
                        },
                        {
                            "id": "claude-haiku-5-5",
                            "name": "Haiku 5.5",
                            "section": "main",
                            "quick_select": true,
                            "runtime": {
                                "effort_levels": ["low", "medium", "high", "xhigh", "max"],
                                "default_effort": "medium"
                            }
                        },
                        {
                            "id": "claude-opus-4-6",
                            "name": "Opus 4.6",
                            "section": "overflow",
                            "runtime": {
                                "effort_levels": ["low", "medium", "high", "max"],
                                "default_effort": "high"
                            }
                        }
                    ]
                }
            }
        }"#;

        let mut models = parse_claude_catalog_json(catalog_json, true).expect("parse claude catalog");
        assert_eq!(models.len(), 4, "overflow models excluded when main models exist");
        assert_eq!(models[0].id, "claude-opus-5-5");
        assert_eq!(models[0].label, "Claude Opus 5.5");
        assert_eq!(models[0].short, "Opus 5.5");
        assert_eq!(models[0].default_effort, "medium");

        let settings = r#"{
            "model": "opus",
            "modelSettings": {
                "claude-opus-5-5": { "effortLevel": "high" },
                "claude-sonnet-6-0": { "effortLevel": "xhigh" }
            }
        }"#;
        merge_claude_settings_json(settings, true, &mut models);

        assert_eq!(models[0].default_effort, "high");
        assert_eq!(models.len(), 5, "custom model from settings.json added");
        assert_eq!(models[4].id, "claude-sonnet-6-0");
        assert_eq!(models[4].label, "Claude Sonnet 6.0");
        assert_eq!(models[4].short, "Sonnet 6.0");
        assert_eq!(models[4].default_effort, "xhigh");

        for m in &models {
            assert_clean_typography(m);
        }
    }

    #[test]
    fn parse_agy_models_output_groups_efforts_and_handles_sign_in_error() {
        let output = "\
Fetching available models...\n\
Available models:\n\
  \x1b[32mgemini-4-neon-low\x1b[0m       Gemini 4 Neon (Low)\n\
  * gemini-4-neon-medium    Gemini 4 Neon (Medium) (default)\n\
  gemini-4-neon-high        Gemini 4 Neon (High)\n\
  - gemini-4-carbon-low     Gemini 4 Carbon (Low)\n\
  - gemini-4-carbon-high    Gemini 4 Carbon (High)\n\
  - gemini-4-hydrogen       Gemini 4 Hydrogen — Fast\n\
  - gemini-5-neon-high      Gemini 5 Neon (High)\n";

        let models = parse_agy_models_output(output, true).expect("should parse agy output");
        assert_eq!(models.len(), 4);

        assert_eq!(models[0].id, "gemini-4-neon");
        assert_eq!(models[0].label, "Gemini 4 Neon");
        // Disambiguated automatically because gemini-5-neon is also present.
        assert_eq!(models[0].short, "4 Neon");
        assert_eq!(models[0].efforts, vec!["low", "medium", "high"]);
        assert_eq!(models[0].default_effort, "medium");

        assert_eq!(models[1].id, "gemini-4-carbon");
        assert_eq!(models[1].short, "4 Carbon");
        assert_eq!(models[1].efforts, vec!["low", "high"]);

        assert_eq!(models[2].id, "gemini-4-hydrogen");
        assert_eq!(models[2].label, "Gemini 4 Hydrogen Fast");
        assert_eq!(models[2].short, "4 Hydrogen Fast");
        assert_eq!(models[2].efforts, vec!["low", "medium", "high"]);

        assert_eq!(models[3].id, "gemini-5-neon");
        assert_eq!(models[3].short, "5 Neon");
        assert_eq!(models[3].efforts, vec!["high"]);

        for m in &models {
            assert_clean_typography(m);
        }

        // Exact real signed-out output from `agy.exe models` returns None so fallback is used.
        let signed_out = "Fetching available models...\nError: Please sign in to view available models. Launch the CLI without arguments to sign in.\n";
        assert!(parse_agy_models_output(signed_out, true).is_none());
        let fallback = gemini_models_from_agy_output(signed_out);
        assert_eq!(fallback.len(), 3);
        assert!(fallback.iter().all(|m| !m.available), "signed-out agy models must not be selectable");
        assert!(gemini_models_from_agy_output("Fetching available models...\n").iter().all(|m| m.available));
        assert!(gemini_models_from_agy_output(output).iter().all(|m| m.available));
    }

    #[test]
    fn fallback_catalogs_mark_unavailable_when_cli_missing_and_have_clean_labels() {
        let claude = fallback_claude_models(false);
        assert_eq!(claude.len(), 4);
        assert!(claude.iter().all(|m| !m.available));

        let gemini = fallback_gemini_models(false);
        assert_eq!(
            gemini.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
            vec!["gemini-4-neon", "gemini-4-carbon", "gemini-4-hydrogen"]
        );
        assert_eq!(
            gemini.iter().map(|m| m.short.as_str()).collect::<Vec<_>>(),
            vec!["4 Neon", "4 Carbon", "4 Hydrogen"]
        );
        assert!(gemini.iter().all(|m| !m.available));

        let codex = fallback_codex_models(true);
        assert!(codex.len() >= 7);
        assert!(codex.iter().all(|m| m.available));

        for m in claude.iter().chain(&gemini).chain(&codex) {
            assert_clean_typography(m);
        }
    }

    #[test]
    fn resolve_raw_model_handles_future_models_for_all_providers() {
        let g = resolve_raw_model("gemini", "gemini-4-neon", "high");
        assert_eq!(g.provider, ProviderId::Gemini);
        assert_eq!(g.cli_model, "gemini-4-neon-high");
        assert_eq!(g.effort, "high");
        assert!(g.extra_args.is_empty());

        // Replaces existing effort suffix rather than doubling it.
        let g2 = resolve_raw_model("gemini", "gemini-5-cobalt-low", "max");
        assert_eq!(g2.cli_model, "gemini-5-cobalt-max");

        let c = resolve_raw_model("claude", "claude-fable-6-0", "xhigh");
        assert_eq!(c.provider, ProviderId::Claude);
        assert_eq!(c.cli_model, "claude-fable-6-0");
        assert_eq!(c.extra_args, vec!["--effort", "xhigh"]);

        let x = resolve_raw_model("codex", "gpt-7.1-orbit", "ultra");
        assert_eq!(x.provider, ProviderId::Codex);
        assert_eq!(x.cli_model, "gpt-7.1-orbit");
        assert_eq!(x.extra_args, vec!["-c", "model_reasoning_effort=ultra"]);

        // Legacy bridge matches runner::cli_model_name.
        let neon_fast = resolve_legacy_model(ModelId::GeminiNeon, false).unwrap();
        assert_eq!(neon_fast.cli_model, "gemini-4-neon-low");
        let neon_deep = resolve_legacy_model(ModelId::GeminiNeon, true).unwrap();
        assert_eq!(neon_deep.cli_model, "gemini-4-neon-high");
        assert!(resolve_legacy_model(ModelId::T3Active, false).is_none());
    }

    #[test]
    fn model_catalog_json_shape_matches_frontend_contract() {
        let catalog = ModelCatalog {
            providers: vec![ProviderCatalog {
                id: "gemini".into(),
                label: "Gemini".into(),
                installed: true,
                models: fallback_gemini_models(true),
            }],
            refreshed_at_ms: 1_797_377_812_014,
        };

        let val: Value = serde_json::to_value(&catalog).expect("serialize ModelCatalog");
        assert_eq!(val["refreshed_at_ms"], 1_797_377_812_014u64);
        assert_eq!(val["providers"][0]["id"], "gemini");
        assert_eq!(val["providers"][0]["label"], "Gemini");
        assert_eq!(val["providers"][0]["installed"], true);
        assert_eq!(val["providers"][0]["models"][0]["id"], "gemini-4-neon");
        assert_eq!(val["providers"][0]["models"][0]["provider"], "gemini");
        assert_eq!(val["providers"][0]["models"][0]["label"], "Gemini 4 Neon");
        assert_eq!(val["providers"][0]["models"][0]["short"], "4 Neon");
        assert_eq!(val["providers"][0]["models"][0]["default_effort"], "low");
        assert_eq!(val["providers"][0]["models"][0]["available"], true);
    }

    #[tokio::test]
    async fn discover_all_runs_fast_and_populates_in_memory_cache() {
        invalidate_cache();
        assert!(peek_cached_catalog().is_none());

        let catalog = discover_all().await;
        assert_eq!(catalog.providers.len(), 3);
        assert!(catalog.refreshed_at_ms > 0);
        assert_eq!(catalog.providers[0].id, "claude");
        assert_eq!(catalog.providers[1].id, "gemini");
        assert_eq!(catalog.providers[2].id, "codex");

        for p in &catalog.providers {
            assert!(!p.models.is_empty(), "provider {} should have models", p.id);
            for m in &p.models {
                assert_clean_typography(m);
            }
        }

        let cached = peek_cached_catalog().expect("cache populated");
        assert_eq!(cached.refreshed_at_ms, catalog.refreshed_at_ms);

        let fast_hit = cached_catalog().await;
        assert_eq!(fast_hit.refreshed_at_ms, catalog.refreshed_at_ms);
    }
}
