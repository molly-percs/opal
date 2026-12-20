//! Opal brain: dynamic CLI model catalog, Gemini Decision 2 fast reflex layer, lean bilingual
//! batch-planning prompt, account-authenticated CLI runners (Claude, Gemini Neon, Codex, T3 delegation),
//! and the autonomous [`TaskOrchestrator`] loop.

pub mod catalog;
pub mod claude_session;
pub mod codex_session;
pub mod decision2;
pub mod orchestrator;
pub mod prompt;
pub mod runner;

pub use catalog::{
    AGY_MODELS_TIMEOUT, DEFAULT_CACHE_TTL, DiscoveredModel, ModelCatalog, ProviderCatalog,
    ProviderId, ResolvedCliModel, cached_catalog, cached_catalog_with_ttl, discover_all,
    discover_claude_models, discover_codex_models, discover_gemini_models, fallback_claude_models,
    fallback_codex_models, fallback_gemini_models, format_model_labels, invalidate_cache,
    parse_agy_models_output, parse_claude_catalog_json, parse_codex_cache_json,
    peek_cached_catalog, preferred_fallback_candidates, resolve_legacy_model, resolve_raw_model,
    sanitize_label,
};
pub use claude_session::{ClaudeSessionManager, ClaudeTurnOutput};
pub use codex_session::{CodexSessionManager, CodexTurnOutput};
pub use decision2::{
    Answer, DECISIONS_URL, DecisionClient, DecisionError, DirectReflex, GeminiDecision2,
    MAX_CHOICES, Question, SPEECH_TIMEOUT, STEP_TIMEOUT, SpeechGateResult, SpokenQuestionDecision,
    StepAssessment, StepCheck, check_choices, heuristic_speech_gate, speculative_head_start,
};
pub use orchestrator::{
    DesktopBridge, OrchestratorConfig, OrchestratorOutcome, RICH_UIA_MIN_ELEMENTS,
    TaskOrchestrator, VoiceInjectionOutcome, has_rich_uia, is_pure_stop_command,
    task_needs_visual_context,
};
pub use prompt::{
    MAX_HISTORY_TURNS, MAX_PROMPT_ELEMENTS, SYSTEM_PROMPT, TurnContext, TurnSummary,
    format_turn_prompt, is_clean_user_text, sanitize_action_batch, sanitize_question_prompt,
    sanitize_user_text, system_prompt,
};
pub use runner::{
    BrainError, BrainPlanner, CliBrainRunner, CommandSpec, DEFAULT_PLAN_TIMEOUT, PlanRequest,
    RunnerConfig, T3Delegation, TempFileGuard, cli_model_name, cli_model_name_for_effort,
    extract_action_batch, is_unavailable_error,
};

const CLI_KEYS: &[&str] = &["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"];

fn subscription_command(program: &std::path::Path) -> tokio::process::Command {
    let mut cmd = tokio::process::Command::new(program);
    for key in CLI_KEYS {
        cmd.env_remove(key);
    }
    cmd
}

#[test]
fn discovery_and_planning_remove_all_frontier_keys() {
    let cmd = subscription_command(std::path::Path::new("unused"));
    for key in ["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"] {
        assert!(cmd.as_std().get_envs().any(|(name, value)| name == key && value.is_none()));
    }
}
