//! Gemini Decision 2 reflex layer: calibrated yes/no (`noul`) and single-choice (`choice`) scoring in one pass.
//! It is the only service Opal calls with an API key. The key is never logged, printed or serialized.
//! Live API: `POST https://generativelanguage.googleapis.com/v1beta/decisions`, header `x-goog-api-key`.

use std::collections::{BTreeMap, HashMap};
use std::fmt::{self, Write as _};
use std::future::Future;
use std::path::PathBuf;
use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use base64::Engine;
use opal_core::{Decision2Config, ScreenObservation, UiElement};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Published endpoint for Google AI Studio keys.
pub const DECISIONS_URL: &str = "https://generativelanguage.googleapis.com/v1beta/decisions";
/// Maximum options supported by a single `choice` question.
pub const MAX_CHOICES: usize = 255;
/// Hands-free speech gate, question resolution, and reflex budget. Past it, local fallback decides.
pub const SPEECH_TIMEOUT: Duration = Duration::from_millis(900);
pub const STEP_TIMEOUT: Duration = Duration::from_millis(1500);
const WARM_UP_TIMEOUT: Duration = Duration::from_secs(2);

/// Minimum calibrated Decision 2 confidence for confirming a simple open command.
const SIMPLE_OPEN_THRESHOLD: f32 = 0.65;
/// Minimum calibrated Decision 2 confidence for natural-language reflex classification.
const REFLEX_KIND_THRESHOLD: f32 = 0.85;
pub(crate) const MIN_CLICK_CONFIDENCE: f32 = 0.90;

const SPEECH_QUESTION: &str = "The user turned on Voice Mode on purpose, so lean strongly toward yes. \
Is this German or English utterance a request, question, correction or answer for desktop assistant Opal? \
Yes for ANY plausible command, question, navigation or correction without a wake word, even short colloquial ones \
like weiter, stopp, nochmal, mach größer, klick da, such mal, scroll runter, geh weiter, mach das zu or öffne Chrome. \
Yes for instructions refining the active task, including which file, language or option to use, and answers to Opal. \
No ONLY for unmistakable background chatter, phone calls, TV, music lyrics, lone filler like ähm, hm or okay, \
or speech clearly addressed to another person in the room.";
const PROGRESS_QUESTION: &str = "Does the screen show that the last steps advanced or completed the goal?";
const NEEDS_USER_QUESTION: &str = "Does the screen need something only the user can provide right now, such as a password they must type, \
a 2FA code, a captcha or a personal decision?";
const SIMPLE_OPEN_QUESTION: &str = "Is this German or English utterance ONLY a simple command to open or navigate to a single app or website, \
with no additional steps, searches, clicks, form filling, or follow-up actions requested afterwards?";
const SPOKEN_QUESTION_INTENT_INSTRUCTIONS: &str = "Opal is currently showing a question or handover prompt on screen. \
How should Opal treat this German or English spoken utterance?";
const SPOKEN_QUESTION_OPTION_INSTRUCTIONS: &str = "If the user is choosing one of the listed options (by exact name, \
German or English paraphrase, or position such as first/second), which exact option matches best?";
const REFLEX_KIND_INSTRUCTIONS: &str = "Classify this short German or English command. Pick a direct single-step reflex ONLY if \
the user asks exclusively for that single action with no typing, searching, form filling, window fullscreen/resizing, \
closing a whole window, opening an app/URL, or multi-step work; otherwise pick needs_planner.";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecisionError {
    NoApiKey,
    Timeout,
    TooManyChoices(usize),
    Api(String),
}

impl fmt::Display for DecisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecisionError::NoApiKey => f.write_str("Gemini Decision 2 API key is not configured"),
            DecisionError::Timeout => f.write_str("Gemini Decision 2 request timed out"),
            DecisionError::TooManyChoices(n) => {
                write!(f, "too many choices ({n}); Gemini Decision 2 allows at most {MAX_CHOICES}")
            }
            DecisionError::Api(msg) => write!(f, "Gemini Decision 2 API error: {msg}"),
        }
    }
}

impl std::error::Error for DecisionError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepCheck {
    Done,
    NoEffect,
    Popup,
    Captcha,
}

/// Validates that `elements` fits within the API choice ceiling.
pub fn check_choices(elements: &[UiElement]) -> Result<(), DecisionError> {
    if elements.len() > MAX_CHOICES {
        return Err(DecisionError::TooManyChoices(elements.len()));
    }
    Ok(())
}

/// Trait for callers that want explicit error propagation rather than heuristic fallbacks.
pub trait DecisionClient: Send + Sync {
    fn is_speech_for_opal(
        &self,
        transcript: &str,
        active_goal: Option<&str>,
    ) -> impl Future<Output = Result<bool, DecisionError>> + Send;

    fn pick_ui_element(
        &self,
        screenshot_jpeg: &[u8],
        elements: &[UiElement],
        intent: &str,
    ) -> impl Future<Output = Result<Option<(u32, f32)>, DecisionError>> + Send;

    fn verify_step(
        &self,
        screenshot_jpeg: &[u8],
        expected_effect: &str,
    ) -> impl Future<Output = Result<StepCheck, DecisionError>> + Send;
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Question {
    /// Calibrated yes/no question.
    Noul { instructions: String },
    /// Single choice over 2 to 255 criteria entries: option key to description.
    Choice {
        instructions: String,
        criteria: BTreeMap<String, String>,
    },
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Answer {
    /// `noul` is P(yes); `confidence` is max(p, 1 - p).
    Noul { noul: f32, confidence: f32 },
    /// `choice` is the top option key; `confidence` its probability.
    Choice {
        choice: String,
        #[serde(default)]
        probabilities: HashMap<String, f32>,
        confidence: f32,
    },
    #[serde(other)]
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeechGateResult {
    pub for_opal: bool,
    pub confidence: f32,
    /// False when the local heuristic decided: no key, timeout or API error.
    pub via_model: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepAssessment {
    /// P(the batch advanced the goal).
    pub progressed: f32,
    /// P(the screen needs something only the user can give).
    pub needs_user: f32,
}

/// Resolution of a spoken utterance while Opal displays a question or handover card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpokenQuestionDecision {
    /// Exact matched choice option (for Choice cards) or spoken text answer.
    Answer(String),
    /// User wants to abort or ignore the open question and cancel or do something else.
    CancelOrNewTask(String),
    /// Unrelated private side chatter not directed at Opal.
    Ignore,
}

/// Fast single-step reflex classified without invoking a multi-second CLI planner.
#[derive(Debug, Clone, PartialEq)]
pub enum DirectReflex {
    /// Simple open-app or open-URL command (e.g. `"Öffne Chrome"`, `"Geh auf play2048.co"`).
    OpenTarget { target: String, label: String },
    /// Single-element click picked by Decision 2.
    ClickElement { element_id: u32, confidence: f32 },
    /// Pure scroll reflex (`dy > 0` scrolls down, `dy < 0` scrolls up).
    Scroll { dx: i32, dy: i32, summary: String },
    /// Pure navigation or browser shortcut chord.
    PressKeys { keys: Vec<String>, summary: String },
    /// Complex, multi-step, or low-confidence command that must be planned by `BrainPlanner`.
    NeedsPlanner,
}

/// Builds a request matching the verified live `/v1beta/decisions` contract.
/// Text-only calls use `"input": "..."`; multimodal calls pass text + inline JPEG parts.
pub fn build_request(
    model: &str,
    text: &str,
    jpeg_b64: Option<&str>,
    questions: &BTreeMap<&str, Question>,
) -> Value {
    let input = match jpeg_b64.filter(|s| !s.is_empty()) {
        Some(data) => json!([
            { "type": "text", "text": text },
            { "type": "image", "data": data, "mime_type": "image/jpeg" }
        ]),
        None => json!(text),
    };
    json!({
        "model": model,
        "input": input,
        "questions": questions,
    })
}

pub fn parse_answers(body: Value) -> Result<HashMap<String, Answer>, DecisionError> {
    #[derive(Deserialize)]
    struct Body {
        answers: HashMap<String, Answer>,
    }
    serde_json::from_value::<Body>(body)
        .map(|b| b.answers)
        .map_err(|_| DecisionError::Api("unexpected response".into()))
}

fn has_spoken_content(transcript: &str) -> bool {
    let lower = transcript.to_lowercase();
    let mut words = lower.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty());
    match words.next() {
        None => false,
        Some("äh" | "ähm" | "hm" | "hmm" | "uh" | "um") => words.next().is_some(),
        Some(_) => true,
    }
}

/// Conservative local gate when Decision 2 has explicitly been disabled.
pub fn heuristic_speech_gate(transcript: &str, active_task: Option<&str>) -> bool {
    let lower = transcript.to_lowercase();
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    if words.contains(&"opal") {
        return true;
    }
    if active_task.is_none() || words.is_empty() || words.len() > 12 {
        return false;
    }
    const OPENERS: &[&str] = &[
        "stopp", "stop", "halt", "warte", "wait", "nein", "no", "nicht", "don", "abbrechen",
        "cancel", "pause", "weiter", "continue", "zurück", "back", "lieber", "nimm", "take",
        "use", "ja", "yes", "doch", "genau", "okay", "ok", "klick", "click",
    ];
    const ANYWHERE: &[&str] = &["stattdessen", "instead", "abbrechen", "cancel", "stopp"];
    OPENERS.contains(&words[0]) || words.iter().any(|w| ANYWHERE.contains(w))
}

pub struct GeminiDecision2 {
    cfg: Decision2Config,
    enabled: AtomicBool,
    key: RwLock<Option<String>>,
    http: reqwest::Client,
}

impl fmt::Debug for GeminiDecision2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GeminiDecision2")
            .field("model", &self.cfg.model)
            .field("endpoint", &self.endpoint())
            .field("enabled", &self.is_enabled())
            .field("has_key", &self.has_key())
            .finish()
    }
}

fn build_http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .pool_idle_timeout(Duration::from_secs(90))
        .pool_max_idle_per_host(4)
        .tcp_nodelay(true)
        .build()
        .expect("initialize Decision 2 HTTP client")
}

fn log_decision_failure(op: &'static str, err: &DecisionError, elapsed_ms: u64) {
    match err {
        DecisionError::NoApiKey => {}
        DecisionError::Timeout => {
            tracing::warn!(op, kind = "timeout", elapsed_ms, "decision2 request timed out");
        }
        DecisionError::TooManyChoices(count) => {
            tracing::warn!(op, kind = "too_many_choices", count, "decision2 choice ceiling exceeded");
        }
        DecisionError::Api(reason) => {
            let status = reason
                .strip_prefix("HTTP ")
                .and_then(|s| s.split_whitespace().next())
                .unwrap_or(match reason.as_str() {
                    "connect" => "connect",
                    "body" => "body",
                    "transport" => "transport",
                    "unexpected response" => "unexpected_response",
                    "answer missing in response" => "missing_answer",
                    _ => "api_error",
                });
            tracing::warn!(op, kind = "api", status, elapsed_ms, "decision2 request failed");
        }
    }
}

impl GeminiDecision2 {
    /// Reads key from `cfg.api_key_env` (process env or Windows User/Machine env), falling back to
    /// `gemini_api_key` in `%LOCALAPPDATA%\Opal\config.json` when using the default `GEMINI_API_KEY`.
    pub fn new(cfg: Decision2Config) -> Self {
        let enabled = cfg.enabled;
        let key = if enabled { load_api_key(&cfg.api_key_env) } else { None };
        Self {
            cfg,
            enabled: AtomicBool::new(enabled),
            key: RwLock::new(key),
            http: build_http_client(),
        }
    }

    /// Explicit disabled/offline instance that always uses local fallbacks.
    pub fn disabled() -> Self {
        Self::new(Decision2Config { enabled: false, ..Default::default() })
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Relaxed)
    }

    /// Toggles Decision 2 at runtime. Enabling lazily loads the API key if not loaded yet.
    pub fn set_enabled(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::Relaxed);
        if enabled && !self.has_key() {
            let loaded = load_api_key(&self.cfg.api_key_env);
            *self.key.write().unwrap_or_else(|e| e.into_inner()) = loaded;
        }
    }

    fn has_key(&self) -> bool {
        self.key.read().unwrap_or_else(|e| e.into_inner()).is_some()
    }

    fn active_key(&self) -> Option<String> {
        if !self.is_enabled() {
            return None;
        }
        self.key.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn is_available(&self) -> bool {
        self.is_enabled() && self.has_key()
    }

    pub fn endpoint(&self) -> &str {
        if self.cfg.endpoint.ends_with(":decide") || self.cfg.endpoint.trim().is_empty() {
            DECISIONS_URL
        } else {
            &self.cfg.endpoint
        }
    }

    /// Lightweight non-blocking TLS/socket pool warm-up (no-op when disabled or without API key).
    /// Call when Voice Mode activates so the first live gate reuses a warm keep-alive connection.
    pub async fn warm_up(&self) {
        if !self.is_available() {
            return;
        }
        let t0 = Instant::now();
        match self.http.head(self.endpoint()).timeout(WARM_UP_TIMEOUT).send().await {
            Ok(resp) => {
                let status = resp.status().as_u16();
                let _ = resp.bytes().await;
                tracing::debug!(
                    status,
                    elapsed_ms = t0.elapsed().as_millis() as u64,
                    "decision2 connection warmed"
                );
            }
            Err(e) => {
                let kind = if e.is_timeout() {
                    "timeout"
                } else if e.is_connect() {
                    "connect"
                } else {
                    "transport"
                };
                tracing::warn!(
                    op = "warm_up",
                    kind,
                    elapsed_ms = t0.elapsed().as_millis() as u64,
                    "decision2 warm-up failed"
                );
            }
        }
    }

    /// One scoring pass: shared text and optional inline JPEG, any number of questions.
    /// If multimodal input returns HTTP 400, retries cleanly with text-only `"input": "..."`.
    pub async fn decide(
        &self,
        text: &str,
        jpeg_b64: Option<&str>,
        questions: &BTreeMap<&str, Question>,
        timeout: Duration,
    ) -> Result<HashMap<String, Answer>, DecisionError> {
        self.decide_op("decide", text, jpeg_b64, questions, timeout).await
    }

    async fn decide_op(
        &self,
        op: &'static str,
        text: &str,
        jpeg_b64: Option<&str>,
        questions: &BTreeMap<&str, Question>,
        timeout: Duration,
    ) -> Result<HashMap<String, Answer>, DecisionError> {
        let key = self.active_key().ok_or(DecisionError::NoApiKey)?;
        let t0 = Instant::now();
        let result = self.decide_inner(&key, text, jpeg_b64, questions, timeout).await;
        if let Err(ref err) = result {
            log_decision_failure(op, err, t0.elapsed().as_millis() as u64);
        }
        result
    }

    async fn decide_inner(
        &self,
        key: &str,
        text: &str,
        jpeg_b64: Option<&str>,
        questions: &BTreeMap<&str, Question>,
        timeout: Duration,
    ) -> Result<HashMap<String, Answer>, DecisionError> {
        let has_image = jpeg_b64.is_some_and(|s| !s.is_empty());
        let payload = build_request(&self.cfg.model, text, jpeg_b64, questions);
        let (status, raw_body) = self.post_json(key, &payload, timeout).await?;

        let (status, raw_body) = if status == reqwest::StatusCode::BAD_REQUEST && has_image {
            tracing::debug!("decision2 multimodal request returned 400, retrying text-only");
            let text_payload = build_request(&self.cfg.model, text, None, questions);
            self.post_json(key, &text_payload, timeout).await?
        } else {
            (status, raw_body)
        };

        if !status.is_success() {
            // Provider and proxy error bodies may echo submitted credentials.
            return Err(DecisionError::Api(format!("HTTP {}", status.as_u16())));
        }
        let body: Value = serde_json::from_str(&raw_body)
            .map_err(|_| DecisionError::Api("unexpected response".into()))?;
        parse_answers(body)
    }

    async fn post_json(
        &self,
        key: &str,
        payload: &Value,
        timeout: Duration,
    ) -> Result<(reqwest::StatusCode, String), DecisionError> {
        let net = |e: reqwest::Error| {
            if e.is_timeout() {
                DecisionError::Timeout
            } else if e.is_connect() {
                DecisionError::Api("connect".into())
            } else if e.is_body() || e.is_decode() {
                DecisionError::Api("body".into())
            } else if let Some(st) = e.status() {
                DecisionError::Api(format!("HTTP {}", st.as_u16()))
            } else {
                DecisionError::Api("transport".into())
            }
        };
        let resp = self
            .http
            .post(self.endpoint())
            .header("x-goog-api-key", key)
            .json(payload)
            .timeout(timeout)
            .send()
            .await
            .map_err(net)?;
        let status = resp.status();
        let text = resp.text().await.map_err(net)?;
        Ok((status, text))
    }

    /// Hands-free gate. Preserve commands during outages while Decision 2 is enabled.
    pub async fn is_speech_for_opal(&self, transcript: &str, active_task: Option<&str>) -> SpeechGateResult {
        match self.speech_model(transcript, active_task).await {
            Ok((p, confidence)) => SpeechGateResult { for_opal: p >= 0.5, confidence, via_model: true },
            Err(_) => SpeechGateResult {
                for_opal: if self.is_enabled() {
                    has_spoken_content(transcript)
                } else {
                    heuristic_speech_gate(transcript, active_task)
                },
                confidence: 0.5,
                via_model: false,
            },
        }
    }

    /// Resolves a spoken utterance while an `AskUser` or `Handover` prompt is visible.
    /// Uses one batched Gemini Decision 2 call (`intent` + optional `option` match) with clean offline fallback.
    pub async fn resolve_spoken_question(
        &self,
        transcript: &str,
        question: &str,
        options: &[String],
    ) -> SpokenQuestionDecision {
        let trimmed = transcript.trim();
        if trimmed.is_empty() {
            return SpokenQuestionDecision::Ignore;
        }
        // The runtime encodes a handover as Weiter and Abbrechen. Never let a
        // forced-choice response turn ambiguous speech into permission to resume.
        if is_handover(options) || !self.is_available() {
            return offline_resolve_spoken_question(trimmed, options);
        }

        let capped = &options[..options.len().min(MAX_CHOICES)];
        let intent_criteria = BTreeMap::from([
            (
                "answer".to_string(),
                "The user is answering Opal's on-screen question, choosing an option, confirming, or telling Opal to continue.".to_string(),
            ),
            (
                "cancel_or_new_task".to_string(),
                "The user wants to cancel, abort, stop, or dismiss the question/task, or switch to a completely different computer command instead.".to_string(),
            ),
            (
                "ignore".to_string(),
                "Unrelated private side conversation with another person, phone call, or background media audio not meant for Opal.".to_string(),
            ),
        ]);
        let mut questions = BTreeMap::from([(
            "intent",
            Question::Choice {
                instructions: SPOKEN_QUESTION_INTENT_INSTRUCTIONS.into(),
                criteria: intent_criteria,
            },
        )]);

        if capped.len() >= 2 {
            let opt_criteria: BTreeMap<String, String> = capped
                .iter()
                .enumerate()
                .map(|(i, opt)| (format!("o{i}"), format!("Option {}: {opt}", i + 1)))
                .collect();
            questions.insert(
                "option",
                Question::Choice {
                    instructions: SPOKEN_QUESTION_OPTION_INSTRUCTIONS.into(),
                    criteria: opt_criteria,
                },
            );
        }

        let mut input = format!("On-screen question: {question}\n");
        if !capped.is_empty() {
            input.push_str("Options:\n");
            for (i, opt) in capped.iter().enumerate() {
                let _ = writeln!(input, "{}. {opt}", i + 1);
            }
        }
        let _ = write!(input, "Spoken utterance: {trimmed}");

        let answers = match self
            .decide_op("resolve_spoken_question", &input, None, &questions, SPEECH_TIMEOUT)
            .await
        {
            Ok(a) => a,
            Err(_) => return offline_resolve_spoken_question(trimmed, options),
        };

        match answers.get("intent") {
            Some(Answer::Choice { choice, .. }) => match choice.as_str() {
                "ignore" => SpokenQuestionDecision::Ignore,
                "cancel_or_new_task" => SpokenQuestionDecision::CancelOrNewTask(trimmed.to_string()),
                "answer" => {
                    if capped.len() >= 2 {
                        if let Some(Answer::Choice { choice: opt_key, .. }) = answers.get("option")
                            && let Some(idx) = opt_key.strip_prefix('o').and_then(|n| n.parse::<usize>().ok())
                            && let Some(matched) = capped.get(idx)
                        {
                            return SpokenQuestionDecision::Answer(matched.clone());
                        }
                        if let Some(matched) = match_option_locally(trimmed, capped) {
                            return SpokenQuestionDecision::Answer(matched);
                        }
                    } else if capped.len() == 1
                        && (match_option_locally(trimmed, capped).is_some() || is_short_affirmation(trimmed))
                    {
                        return SpokenQuestionDecision::Answer(capped[0].clone());
                    }
                    SpokenQuestionDecision::Answer(trimmed.to_string())
                }
                _ => offline_resolve_spoken_question(trimmed, options),
            },
            _ => offline_resolve_spoken_question(trimmed, options),
        }
    }

    /// Only commands that need neither UIA nor an inference request.
    pub(crate) fn screenless_reflex(&self, utterance: &str) -> Option<DirectReflex> {
        if !self.is_enabled() {
            return None;
        }
        parse_direct_nav_reflex(utterance).or_else(|| {
            let (target, label) = parse_simple_open_candidate(utterance)?;
            (normalized_reflex_phrase(utterance).split_whitespace().count() <= 5)
                .then_some(DirectReflex::OpenTarget { target, label })
        })
    }

    /// Classifies whether `utterance` can run immediately as a fast single-step reflex
    /// (open URL/app, scroll/navigation shortcut, or single UI element click) without spawning a CLI planner.
    pub async fn classify_direct_reflex(
        &self,
        utterance: &str,
        obs: &ScreenObservation,
        pick_confidence: f32,
    ) -> DirectReflex {
        if !self.is_enabled() {
            return DirectReflex::NeedsPlanner;
        }
        if obs.blocked.or_else(|| opal_core::safety::gate_observation(obs)).is_some() {
            return DirectReflex::NeedsPlanner;
        }
        let trimmed = utterance.trim();
        if trimmed.is_empty() || looks_multi_step(trimmed) {
            return DirectReflex::NeedsPlanner;
        }

        let click_threshold = pick_confidence.max(MIN_CLICK_CONFIDENCE);
        if let Some(reflex) = self.screenless_reflex(trimmed) {
            return reflex;
        }

        // Longer single-target phrasings still need confirmation.
        if let Some((target, label)) = parse_simple_open_candidate(trimmed) {
            if self.is_available() {
                let questions = BTreeMap::from([(
                    "is_simple_open",
                    Question::Noul { instructions: SIMPLE_OPEN_QUESTION.into() },
                )]);
                let input = format!("Utterance: {trimmed}\nCandidate target: {label} ({target})");
                if let Ok(answers) = self.decide_op("classify_reflex", &input, None, &questions, SPEECH_TIMEOUT).await
                    && let Some((p, _)) = noul(&answers, "is_simple_open")
                    && p >= SIMPLE_OPEN_THRESHOLD
                {
                    return DirectReflex::OpenTarget { target, label };
                }
            }
            return DirectReflex::NeedsPlanner;
        }

        // 3. Explicit single-element click intent ("Klick auf Weiter", "Drück Senden", "Click New Game").
        if is_explicit_click_intent(trimmed) {
            if click_threshold <= 1.0 && let Some(element_id) = unique_click_target(trimmed, obs, false) {
                return DirectReflex::ClickElement { element_id, confidence: 1.0 };
            }
            if self.is_available()
                && obs.elements.len() >= 2
                && obs.elements.len() <= MAX_CHOICES
                && let Some((element_id, confidence)) = self.pick_ui_element(obs, trimmed).await
                && (click_threshold..=1.0).contains(&confidence)
                && matches_click_target(trimmed, obs, element_id)
            {
                return DirectReflex::ClickElement { element_id, confidence };
            }
            return DirectReflex::NeedsPlanner;
        }

        // A forced choice among UI elements is not evidence that the speaker requested a click.
        // Only ask for a pick on a named button paraphrase, never on a typing/search command.
        let norm = normalized_reflex_phrase(trimmed);
        let named_button = (norm.starts_with("nimm ") || norm.starts_with("use "))
            && norm.ends_with(" button");
        let can_pick = named_button && (2..=MAX_CHOICES).contains(&obs.elements.len());
        let expected = if can_pick {
            "click_element"
        } else if let Some(kind) = navigation_paraphrase(&norm) {
            kind
        } else {
            return DirectReflex::NeedsPlanner;
        };
        if !self.is_available() {
            return DirectReflex::NeedsPlanner;
        }

        let kind_criteria = BTreeMap::from([
            ("scroll_down".to_string(), "ONLY scroll down the current view.".to_string()),
            ("scroll_up".to_string(), "ONLY scroll up the current view.".to_string()),
            ("nav_back".to_string(), "ONLY go back one page in the browser or app.".to_string()),
            ("nav_forward".to_string(), "ONLY go forward one page in the browser or app.".to_string()),
            ("new_tab".to_string(), "ONLY open a blank new browser tab.".to_string()),
            ("close_tab".to_string(), "ONLY close the current browser tab (NOT a whole window or app).".to_string()),
            ("reload".to_string(), "ONLY reload or refresh the current page.".to_string()),
            (
                "click_element".to_string(),
                "ONLY click or press one visible UI button/link on the current screen, with no typing or follow-up steps.".to_string(),
            ),
            (
                "needs_planner".to_string(),
                "Any multi-step task, typing, searching, form filling, opening an app/URL, fullscreen/maximize/resizing, closing a window, or ambiguous request.".to_string(),
            ),
        ]);
        let mut questions = BTreeMap::from([(
            "kind",
            Question::Choice {
                instructions: REFLEX_KIND_INSTRUCTIONS.into(),
                criteria: kind_criteria,
            },
        )]);
        if can_pick {
            let elem_criteria: BTreeMap<String, String> =
                obs.elements.iter().map(|e| (format!("e{}", e.id), describe(e))).collect();
            questions.insert(
                "element",
                Question::Choice {
                    instructions: format!("Which UI element should be clicked for: {trimmed}"),
                    criteria: elem_criteria,
                },
            );
        }

        let mut input = format!("Command: {trimmed}");
        if let Some(w) = obs.window.as_ref().filter(|w| !w.title.is_empty()) {
            let _ = write!(input, "\nWindow: {}", w.title);
        }
        if let Some(u) = obs.url.as_deref().filter(|u| !u.is_empty()) {
            let _ = write!(input, "\nURL: {u}");
        }

        let answers = match self
            .decide_op("classify_reflex", &input, None, &questions, SPEECH_TIMEOUT)
            .await
        {
            Ok(a) => a,
            Err(_) => return DirectReflex::NeedsPlanner,
        };

        let Some(Answer::Choice { choice, confidence, .. }) = answers.get("kind") else {
            return DirectReflex::NeedsPlanner;
        };
        if !(REFLEX_KIND_THRESHOLD..=1.0).contains(confidence) || choice != expected {
            return DirectReflex::NeedsPlanner;
        }
        match choice.as_str() {
            "scroll_down" => DirectReflex::Scroll { dx: 0, dy: 5, summary: "Nach unten gescrollt.".into() },
            "scroll_up" => DirectReflex::Scroll { dx: 0, dy: -5, summary: "Nach oben gescrollt.".into() },
            "nav_back" => DirectReflex::PressKeys {
                keys: vec!["alt".into(), "left".into()],
                summary: "Eine Seite zurück navigiert.".into(),
            },
            "nav_forward" => DirectReflex::PressKeys {
                keys: vec!["alt".into(), "right".into()],
                summary: "Eine Seite vorwärts navigiert.".into(),
            },
            "new_tab" => DirectReflex::PressKeys {
                keys: vec!["ctrl".into(), "t".into()],
                summary: "Neuen Tab geöffnet.".into(),
            },
            "close_tab" => DirectReflex::PressKeys {
                keys: vec!["ctrl".into(), "w".into()],
                summary: "Tab geschlossen.".into(),
            },
            "reload" => DirectReflex::PressKeys {
                keys: vec!["f5".into()],
                summary: "Seite aktualisiert.".into(),
            },
            "click_element" if can_pick && *confidence >= click_threshold => match answers.get("element") {
                Some(Answer::Choice { choice: el_key, confidence: el_conf, .. })
                    if (click_threshold..=1.0).contains(el_conf) =>
                {
                    el_key
                        .strip_prefix('e')
                        .and_then(|n| n.parse::<u32>().ok())
                        .filter(|&id| matches_click_target(trimmed, obs, id))
                        .map_or(DirectReflex::NeedsPlanner, |element_id| DirectReflex::ClickElement {
                            element_id,
                            confidence: *el_conf,
                        })
                }
                _ => DirectReflex::NeedsPlanner,
            },
            _ => DirectReflex::NeedsPlanner,
        }
    }

    /// Element for `intent` with calibrated confidence. `None` without key, on error, or with fewer than two elements.
    pub async fn pick_ui_element(&self, obs: &ScreenObservation, intent: &str) -> Option<(u32, f32)> {
        if obs.blocked.or_else(|| opal_core::safety::gate_observation(obs)).is_some() {
            return None;
        }
        let shot = obs
            .screenshot
            .as_ref()
            .filter(|s| s.mime == "image/jpeg" && !s.base64.is_empty())
            .map(|s| s.base64.as_str());
        let window = obs.window.as_ref().map(|w| w.title.as_str());
        self.pick(shot, window, obs.url.as_deref(), &obs.elements, intent)
            .await
            .ok()
            .flatten()
    }

    /// Did the last batch move toward `goal`, and does the screen need the user? `None` without key or on error.
    pub async fn verify_after_batch(&self, obs: &ScreenObservation, goal: &str) -> Option<StepAssessment> {
        let window = obs.window.as_ref().map_or("none", |w| w.title.as_str());
        let summary = summarize_elements(&obs.elements, 30);
        let text = format!(
            "Goal: {goal}\nWindow: {window}\nURL: {}\nElements: {summary}",
            obs.url.as_deref().unwrap_or("none")
        );
        if obs.blocked.or_else(|| opal_core::safety::gate_observation(obs)).is_some() {
            return None;
        }
        let shot = obs
            .screenshot
            .as_ref()
            .filter(|s| s.mime == "image/jpeg" && !s.base64.is_empty())
            .map(|s| s.base64.as_str());
        let questions = BTreeMap::from([
            ("progressed", Question::Noul { instructions: PROGRESS_QUESTION.into() }),
            ("needs_user", Question::Noul { instructions: NEEDS_USER_QUESTION.into() }),
        ]);
        let answers = self
            .decide_op("verify_after_batch", &text, shot, &questions, STEP_TIMEOUT)
            .await
            .ok()?;
        Some(StepAssessment {
            progressed: noul(&answers, "progressed")?.0,
            needs_user: noul(&answers, "needs_user")?.0,
        })
    }

    async fn speech_model(&self, transcript: &str, active_task: Option<&str>) -> Result<(f32, f32), DecisionError> {
        let text = format!("Active task: {}\nUtterance: {transcript}", active_task.unwrap_or("none"));
        let questions = BTreeMap::from([("for_opal", Question::Noul { instructions: SPEECH_QUESTION.into() })]);
        let answers = self.decide_op("speech_gate", &text, None, &questions, SPEECH_TIMEOUT).await?;
        noul(&answers, "for_opal").ok_or_else(missing)
    }

    async fn pick(
        &self,
        jpeg_b64: Option<&str>,
        window: Option<&str>,
        url: Option<&str>,
        elements: &[UiElement],
        intent: &str,
    ) -> Result<Option<(u32, f32)>, DecisionError> {
        check_choices(elements)?;
        if elements.len() < 2 {
            return Ok(None); // the API requires 2 to 255 options
        }
        let criteria: BTreeMap<String, String> =
            elements.iter().map(|e| (format!("e{}", e.id), describe(e))).collect();
        let instructions = format!("Which UI element should be used to: {intent}");
        let questions = BTreeMap::from([("element", Question::Choice { instructions, criteria })]);
        let mut input = format!("Intent: {intent}");
        if let Some(w) = window.filter(|w| !w.is_empty()) {
            input.push_str(&format!("\nWindow: {w}"));
        }
        if let Some(u) = url.filter(|u| !u.is_empty()) {
            input.push_str(&format!("\nURL: {u}"));
        }
        let answers = self.decide_op("pick_ui_element", &input, jpeg_b64, &questions, STEP_TIMEOUT).await?;
        match answers.get("element") {
            Some(Answer::Choice { choice, confidence, .. }) => Ok(choice
                .strip_prefix('e')
                .and_then(|n| n.parse().ok())
                .filter(|id| elements.iter().any(|e| e.id == *id && e.enabled))
                .map(|id| (id, *confidence))),
            _ => Err(missing()),
        }
    }

    async fn step_check(&self, jpeg_b64: Option<&str>, expected_effect: &str) -> Result<StepCheck, DecisionError> {
        let criteria = BTreeMap::from([
            ("done".to_string(), "The expected effect is visible.".to_string()),
            ("no_effect".to_string(), "Nothing changed.".to_string()),
            ("popup".to_string(), "A dialog, popup or cookie banner is in the way.".to_string()),
            ("captcha".to_string(), "A captcha or anti-bot challenge is shown.".to_string()),
        ]);
        let instructions = format!("After the last action, what does the screen show? Expected effect: {expected_effect}");
        let questions = BTreeMap::from([("step", Question::Choice { instructions, criteria })]);
        let answers = self
            .decide_op(
                "step_check",
                &format!("Expected effect: {expected_effect}"),
                jpeg_b64,
                &questions,
                STEP_TIMEOUT,
            )
            .await?;
        match answers.get("step") {
            Some(Answer::Choice { choice, .. }) => {
                serde_json::from_value(Value::String(choice.clone())).map_err(|_| missing())
            }
            _ => Err(missing()),
        }
    }
}

impl DecisionClient for GeminiDecision2 {
    async fn is_speech_for_opal(&self, transcript: &str, active_goal: Option<&str>) -> Result<bool, DecisionError> {
        self.speech_model(transcript, active_goal).await.map(|(p, _)| p >= 0.5)
    }

    async fn pick_ui_element(
        &self,
        screenshot_jpeg: &[u8],
        elements: &[UiElement],
        intent: &str,
    ) -> Result<Option<(u32, f32)>, DecisionError> {
        let b64 = (!screenshot_jpeg.is_empty())
            .then(|| base64::engine::general_purpose::STANDARD.encode(screenshot_jpeg));
        self.pick(b64.as_deref(), None, None, elements, intent).await
    }

    async fn verify_step(&self, screenshot_jpeg: &[u8], expected_effect: &str) -> Result<StepCheck, DecisionError> {
        let b64 = (!screenshot_jpeg.is_empty())
            .then(|| base64::engine::general_purpose::STANDARD.encode(screenshot_jpeg));
        self.step_check(b64.as_deref(), expected_effect).await
    }
}

fn missing() -> DecisionError {
    DecisionError::Api("answer missing in response".into())
}

fn noul(answers: &HashMap<String, Answer>, key: &str) -> Option<(f32, f32)> {
    match answers.get(key)? {
        Answer::Noul { noul, confidence }
            if (0.0..=1.0).contains(noul) && (0.0..=1.0).contains(confidence) => Some((*noul, *confidence)),
        _ => None,
    }
}

fn describe(e: &UiElement) -> String {
    let mut s = format!("{} \"{}\"", e.control_type, e.name);
    if let Some(v) = e.value.as_deref().filter(|v| !v.is_empty()) {
        s.push_str(&format!(" value \"{}\"", v.chars().take(60).collect::<String>()));
    }
    if !e.enabled {
        s.push_str(" disabled");
    }
    s
}

fn summarize_elements(elements: &[UiElement], limit: usize) -> String {
    if elements.is_empty() {
        return "none".into();
    }
    elements
        .iter()
        .take(limit)
        .map(|e| format!("[{}] {}", e.id, describe(e)))
        .collect::<Vec<_>>()
        .join("; ")
}

fn is_handover(options: &[String]) -> bool {
    matches!(options, [resume] | [resume, _] if resume.trim().eq_ignore_ascii_case("weiter"))
        && options.get(1).is_none_or(|cancel| cancel.trim().eq_ignore_ascii_case("abbrechen"))
}

fn resolve_handover(transcript: &str, resume: &str) -> SpokenQuestionDecision {
    let lower = transcript.to_lowercase();
    let words: Vec<_> = lower.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !matches!(*w, "" | "opal" | "bitte" | "please"))
        .collect();
    if is_question_cancel_utterance(transcript)
        || words.iter().any(|w| matches!(*w, "nein" | "nee" | "no" | "nicht" | "kein" | "keine"
            | "not" | "never" | "abbrechen" | "stopp" | "stop" | "cancel"))
        || words.windows(2).any(|pair| pair == ["lass", "es"])
    {
        // Canonical cancellation cannot be mistaken for a new task by the runtime.
        return SpokenQuestionDecision::CancelOrNewTask("Abbrechen".into());
    }
    match words.as_slice() {
        ["weiter" | "fertig" | "erledigt" | "ok" | "okay" | "ja" | "done" | "continue" | "ready"]
        | ["mach", "weiter"] | ["go", "on"]
        | ["fertig" | "erledigt" | "ok" | "okay" | "ja", "weiter"]
        | ["fertig" | "erledigt" | "ok" | "okay" | "ja", "mach", "weiter"] => {
            SpokenQuestionDecision::Answer(resume.to_owned())
        }
        _ => SpokenQuestionDecision::Ignore,
    }
}

fn offline_resolve_spoken_question(transcript: &str, options: &[String]) -> SpokenQuestionDecision {
    if is_handover(options) {
        return resolve_handover(transcript, &options[0]);
    }
    if is_question_cancel_utterance(transcript) {
        return SpokenQuestionDecision::CancelOrNewTask(transcript.to_string());
    }
    if let Some(matched) = match_option_locally(transcript, options) {
        return SpokenQuestionDecision::Answer(matched);
    }
    if options.len() == 1 && is_short_affirmation(transcript) {
        return SpokenQuestionDecision::Answer(options[0].clone());
    }
    if options.is_empty() {
        SpokenQuestionDecision::Answer(transcript.to_string())
    } else {
        SpokenQuestionDecision::Ignore
    }
}

fn is_question_cancel_utterance(transcript: &str) -> bool {
    let lower = transcript.to_lowercase();
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty() && *w != "opal" && *w != "bitte" && *w != "please")
        .collect();
    if words.is_empty() {
        return false;
    }
    const CANCEL_FIRST: &[&str] = &[
        "stopp", "stop", "halt", "abbrechen", "cancel", "aufhören", "aufhoeren", "schließen", "schliessen",
    ];
    if CANCEL_FIRST.contains(&words[0]) {
        return true;
    }
    let joined = words.join(" ");
    const CANCEL_PHRASES: &[&str] = &[
        "brich ab",
        "hör auf",
        "hoer auf",
        "vergiss es",
        "lass es",
        "lass gut sein",
        "never mind",
        "nevermind",
        "forget it",
        "abort",
    ];
    CANCEL_PHRASES.iter().any(|p| joined == *p || joined.starts_with(&format!("{p} ")))
}

fn is_short_affirmation(transcript: &str) -> bool {
    let lower = transcript.to_lowercase();
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty() && *w != "opal" && *w != "bitte" && *w != "please")
        .collect();
    if words.is_empty() || words.len() > 3 {
        return false;
    }
    let joined = words.join(" ");
    matches!(
        joined.as_str(),
        "ja" | "yes" | "ok" | "okay" | "genau" | "fertig" | "done" | "weiter" | "mach weiter" | "continue" | "passt"
    )
}

fn match_option_locally(transcript: &str, options: &[String]) -> Option<String> {
    if options.is_empty() {
        return None;
    }
    let lower = transcript.to_lowercase();
    let t_words: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();

    // 1. Longest full option substring inside transcript (e.g. "nimm München" -> "München").
    if let Some(best) = options
        .iter()
        .filter(|o| {
            let ol = o.trim().to_lowercase();
            !ol.is_empty() && lower.contains(&ol)
        })
        .max_by_key(|o| o.len())
    {
        return Some(best.clone());
    }

    // 2. Unique option containing a meaningful transcript token or word overlap.
    let mut best_overlap: Option<(&String, usize)> = None;
    let mut tied = false;
    for opt in options {
        let opt_lower = opt.to_lowercase();
        let score = opt_lower
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.chars().count() >= 3)
            .filter(|w| {
                t_words.iter().any(|tw| {
                    tw == w
                        || (tw.chars().count() >= 4 && (tw.starts_with(w) || w.starts_with(tw)))
                })
            })
            .count();
        if score == 0 {
            continue;
        }
        match best_overlap {
            Some((_, prev)) if score > prev => {
                best_overlap = Some((opt, score));
                tied = false;
            }
            Some((_, prev)) if score == prev => tied = true,
            None => best_overlap = Some((opt, score)),
            _ => {}
        }
    }
    if let Some((opt, _)) = best_overlap
        && !tied
    {
        return Some(opt.clone());
    }

    // 3. Ordinal selection ("das erste", "Nummer 2", "second").
    if options.len() >= 2 {
        let ordinal_idx = if t_words.iter().any(|w| matches!(*w, "erste" | "ersten" | "erstes" | "first" | "1" | "eins")) {
            Some(0)
        } else if t_words.iter().any(|w| matches!(*w, "zweite" | "zweiten" | "zweites" | "second" | "2" | "zwei")) {
            Some(1)
        } else if t_words.iter().any(|w| matches!(*w, "dritte" | "dritten" | "drittes" | "third" | "3" | "drei")) {
            Some(2)
        } else {
            None
        };
        if let Some(opt) = ordinal_idx.and_then(|i| options.get(i)) {
            return Some(opt.clone());
        }
    }
    None
}

/// Strips wake words, polite wrappers, and outer punctuation for reflex pattern matching.
fn normalized_reflex_phrase(raw: &str) -> String {
    let mut s = raw
        .trim()
        .trim_end_matches(['.', '!', '?', ',', ';'])
        .trim()
        .to_lowercase();

    const LEADING: &[&str] = &[
        "hey opal,", "hey opal ", "hallo opal,", "hallo opal ", "opal,", "opal ",
        "kannst du bitte ", "könntest du bitte ", "kannst du mal ", "könntest du mal ",
        "kannst du ", "könntest du ", "can you please ", "could you please ",
        "can you ", "could you ", "bitte ", "please ", "mal ", "kurz ",
    ];
    loop {
        let before = s.len();
        for prefix in LEADING {
            if let Some(rest) = s.strip_prefix(prefix) {
                s = rest.trim_start().to_string();
            }
        }
        if s.len() == before {
            break;
        }
    }

    const TRAILING: &[&str] = &[", bitte", ", please", " bitte", " please", " mal", " kurz"];
    loop {
        let before = s.len();
        for suffix in TRAILING {
            if let Some(rest) = s.strip_suffix(suffix) {
                s = rest.trim_end().to_string();
            }
        }
        if s.len() == before {
            break;
        }
    }
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Detects multi-step instructions so the reflex layer never swallows chained tasks.
pub(crate) fn looks_multi_step(raw: &str) -> bool {
    let norm = normalized_reflex_phrase(raw);
    if norm.is_empty()
        || raw.split_whitespace().count() > 7
        || raw.trim().contains(['\r', '\n'])
        || norm.contains([',', ';', '!', '?', '—', '–', '&'])
        || norm.contains(". ")
        || norm.contains(": ")
    {
        return true;
    }
    const CONNECTORS: &[&str] = &[
        "und", "dann", "danach", "anschließend", "anschliessend", "außerdem", "ausserdem",
        "sowie", "damit", "sobald", "nachdem", "also", "stattdessen", "and", "then",
        "after", "afterwards", "before", "instead", "followed", "plus",
        "bevor", "daraufhin", "zuerst", "zugleich", "während", "while",
        "dabei", "oder", "or", "but", "aber", "nicht", "not", "never", "don", "ohne", "without",
    ];
    norm.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .any(|w| CONNECTORS.contains(&w))
}

/// Pure local parser for unambiguous single-step scroll, navigation, and tab shortcuts.
pub(crate) fn parse_direct_nav_reflex(raw: &str) -> Option<DirectReflex> {
    if looks_multi_step(raw) {
        return None;
    }
    let norm = normalized_reflex_phrase(raw);
    // Strip filler words inside short German nav phrases ("scroll mal weiter runter" -> "scroll weiter runter").
    let compact = norm
        .split_whitespace()
        .filter(|w| !matches!(*w, "mal" | "bitte" | "please" | "kurz" | "einen" | "eine" | "ein" | "den" | "die" | "das"))
        .collect::<Vec<_>>()
        .join(" ");

    match compact.as_str() {
        "scroll runter" | "scrolle runter" | "runterscrollen" | "runter scrollen"
        | "nach unten scrollen" | "scroll nach unten" | "scrolle nach unten"
        | "weiter runter" | "weiter nach unten" | "scroll weiter runter"
        | "scroll down" | "scroll down more" => Some(DirectReflex::Scroll {
            dx: 0,
            dy: 5,
            summary: "Nach unten gescrollt.".into(),
        }),
        "scroll hoch" | "scrolle hoch" | "scroll rauf" | "scrolle rauf"
        | "hochscrollen" | "hoch scrollen" | "nach oben scrollen" | "scroll nach oben"
        | "scrolle nach oben" | "weiter hoch" | "weiter nach oben" | "scroll weiter hoch"
        | "scroll up" => Some(DirectReflex::Scroll {
            dx: 0,
            dy: -5,
            summary: "Nach oben gescrollt.".into(),
        }),
        "ganz nach oben" | "scroll to top" => Some(DirectReflex::PressKeys {
            keys: vec!["ctrl".into(), "home".into()],
            summary: "Zum Anfang gescrollt.".into(),
        }),
        "ganz nach unten" | "scroll to bottom" => Some(DirectReflex::PressKeys {
            keys: vec!["ctrl".into(), "end".into()],
            summary: "Zum Ende gescrollt.".into(),
        }),
        "adresszeile" | "address bar" => Some(DirectReflex::PressKeys {
            keys: vec!["ctrl".into(), "l".into()],
            summary: "Adresszeile ausgewählt.".into(),
        }),
        "fenster wechseln" | "nächstes fenster" | "switch window" | "alt tab" => Some(DirectReflex::PressKeys {
            keys: vec!["alt".into(), "tab".into()],
            summary: "Fenster gewechselt.".into(),
        }),
        "minimieren" | "fenster minimieren" | "minimize" | "minimize window" => Some(DirectReflex::PressKeys {
            keys: vec!["win".into(), "down".into()],
            summary: "Fenster minimiert.".into(),
        }),
        "kopieren" | "copy" => Some(DirectReflex::PressKeys {
            keys: vec!["ctrl".into(), "c".into()],
            summary: "Kopiert.".into(),
        }),
        "einfügen" | "paste" => Some(DirectReflex::PressKeys {
            keys: vec!["ctrl".into(), "v".into()],
            summary: "Eingefügt.".into(),
        }),
        "rückgängig" | "undo" => Some(DirectReflex::PressKeys {
            keys: vec!["ctrl".into(), "z".into()],
            summary: "Rückgängig gemacht.".into(),
        }),
        "wiederholen" | "redo" => Some(DirectReflex::PressKeys {
            keys: vec!["ctrl".into(), "y".into()],
            summary: "Wiederholt.".into(),
        }),
        "alles markieren" | "alles auswählen" | "select all" => Some(DirectReflex::PressKeys {
            keys: vec!["ctrl".into(), "a".into()],
            summary: "Alles ausgewählt.".into(),
        }),
        "seite runter" | "page down" | "pagedown" => Some(DirectReflex::PressKeys {
            keys: vec!["pagedown".into()],
            summary: "Eine Seite nach unten geblättert.".into(),
        }),
        "seite hoch" | "page up" | "pageup" => Some(DirectReflex::PressKeys {
            keys: vec!["pageup".into()],
            summary: "Eine Seite nach oben geblättert.".into(),
        }),
        "geh zurück" | "gehe zurück" | "zurück" | "seite zurück" | "geh seite zurück"
        | "go back" | "back" | "navigate back" => Some(DirectReflex::PressKeys {
            keys: vec!["alt".into(), "left".into()],
            summary: "Eine Seite zurück navigiert.".into(),
        }),
        "geh vor" | "gehe vor" | "vorwärts" | "seite vor" | "go forward" | "forward" => {
            Some(DirectReflex::PressKeys {
                keys: vec!["alt".into(), "right".into()],
                summary: "Eine Seite vorwärts navigiert.".into(),
            })
        }
        "neuer tab" | "neuen tab" | "neuen tab öffnen" | "öffne neuen tab" | "mach neuen tab auf"
        | "new tab" | "open new tab" => Some(DirectReflex::PressKeys {
            keys: vec!["ctrl".into(), "t".into()],
            summary: "Neuen Tab geöffnet.".into(),
        }),
        "tab schließen" | "tab schliessen" | "schliess tab" | "schliesse tab" | "schließ tab" | "schließe tab" | "tab zumachen"
        | "mach tab zu" | "close tab" | "close this tab" => Some(DirectReflex::PressKeys {
            keys: vec!["ctrl".into(), "w".into()],
            summary: "Tab geschlossen.".into(),
        }),
        "tab wiederherstellen" | "geschlossenen tab öffnen" | "reopen tab" => {
            Some(DirectReflex::PressKeys {
                keys: vec!["ctrl".into(), "shift".into(), "t".into()],
                summary: "Geschlossenen Tab wiederhergestellt.".into(),
            })
        }
        "nächster tab" | "naechster tab" | "next tab" => Some(DirectReflex::PressKeys {
            keys: vec!["ctrl".into(), "tab".into()],
            summary: "Zum nächsten Tab gewechselt.".into(),
        }),
        "vorheriger tab" | "previous tab" | "prev tab" => Some(DirectReflex::PressKeys {
            keys: vec!["ctrl".into(), "shift".into(), "tab".into()],
            summary: "Zum vorherigen Tab gewechselt.".into(),
        }),
        "aktualisieren" | "aktualisiere" | "aktualisiere seite" | "seite aktualisieren"
        | "neu laden" | "seite neu laden" | "lade seite neu" | "reload" | "reload page"
        | "refresh" | "refresh page" => Some(DirectReflex::PressKeys {
            keys: vec!["f5".into()],
            summary: "Seite aktualisiert.".into(),
        }),
        _ => None,
    }
}

/// Bound the model-assisted path, too. A single word such as "tab" in a longer
/// request is insufficient evidence for any shortcut, especially Ctrl+W.
fn navigation_paraphrase(norm: &str) -> Option<&'static str> {
    let compact = norm.split_whitespace()
        .filter(|w| !matches!(*w, "bitte" | "mal" | "kurz" | "die" | "den" | "einen" | "the" | "a" | "please"))
        .collect::<Vec<_>>().join(" ");
    Some(match compact.as_str() {
        "seite nochmal laden" | "seite erneut laden" | "lade seite nochmal" | "lade seite erneut"
        | "seite neu aufrufen" | "refresh this page" | "reload this page" | "reload page again" => "reload",
        "scroll ein stück runter" | "scroll little down" | "scroll down little"
        | "etwas nach unten scrollen" => "scroll_down",
        "scroll ein stück hoch" | "scroll little up" | "scroll up little" | "etwas nach oben scrollen" => "scroll_up",
        "geh eine seite zurück" | "zur letzten seite zurück" | "go back one page" => "nav_back",
        "geh eine seite vor" | "go forward one page" => "nav_forward",
        "neuen tab aufmachen" | "open blank tab" | "open new blank tab" => "new_tab",
        "aktuellen tab schließen" | "close current tab" => "close_tab",
        _ => return None,
    })
}

/// Identifies an explicit single-element click command eligible for Decision 2 `pick_ui_element`.
pub(crate) fn is_explicit_click_intent(raw: &str) -> bool {
    if looks_multi_step(raw) {
        return false;
    }
    let norm = normalized_reflex_phrase(raw);
    click_label(&norm).is_some()
}

fn click_label(norm: &str) -> Option<&str> {
    const PREFIXES: &[&str] = &[
        "klick auf ",
        "klicke auf ",
        "klick ",
        "klicke ",
        "drück auf ",
        "drücke auf ",
        "drück ",
        "drücke ",
        "tipp auf ",
        "tippe auf ",
        "click on ",
        "click ",
        "press ",
        "tap ",
    ];
    PREFIXES.iter().find_map(|p| norm.strip_prefix(p)).filter(|label| !label.is_empty())
}

/// Require an exact, unique, enabled label. Ambiguous, translated or positional targets
/// need the planner, even when the forced-choice model is highly confident.
fn matches_click_target(raw: &str, obs: &ScreenObservation, id: u32) -> bool {
    // A model pick can account for UIA line wrapping, never a different label.
    unique_click_target(raw, obs, true) == Some(id)
}

fn unique_click_target(raw: &str, obs: &ScreenObservation, normalize_spaces: bool) -> Option<u32> {
    let norm = normalized_reflex_phrase(raw);
    let label = click_label(&norm)
        .or_else(|| norm.strip_prefix("nimm "))
        .or_else(|| norm.strip_prefix("use "))?;
    let label = ["den ", "die ", "das ", "the "].iter()
        .find_map(|p| label.strip_prefix(p)).unwrap_or(label);
    let button_only = label.ends_with(" button");
    let label = label.strip_suffix(" button").unwrap_or(label).trim_matches(['"', '„', '“', '”']);
    let mut matching = obs.elements.iter().filter(|e| {
        e.enabled && is_interactive_role(&e.control_type) && !e.rect.is_empty()
            && obs.window.as_ref().is_none_or(|w| {
                let (x, y) = e.rect.center();
                (w.rect.left..w.rect.right).contains(&x) && (w.rect.top..w.rect.bottom).contains(&y)
            })
            && (!button_only || e.control_type.eq_ignore_ascii_case("button") || e.control_type.eq_ignore_ascii_case("splitbutton"))
            && if normalize_spaces {
                e.name.to_lowercase().split_whitespace().eq(label.split_whitespace())
            } else {
                e.name.trim().to_lowercase() == label
            }
    });
    let target = matching.next()?;
    (!label.is_empty() && matching.next().is_none() && obs.element(target.id) == Some(target)).then_some(target.id)
}

pub(crate) fn is_interactive_role(role: &str) -> bool {
    matches!(role.to_ascii_lowercase().as_str(),
        "button" | "edit" | "hyperlink" | "link" | "checkbox" | "radiobutton" | "combobox"
        | "listitem" | "menuitem" | "tabitem" | "treeitem" | "splitbutton" | "slider" | "dataitem")
}

/// Parses a single-target open-app or open-URL command with high precision.
/// Only matches verified desktop apps, curated websites, or explicit domains/URLs (never vague UI labels).
pub(crate) fn parse_simple_open_candidate(raw: &str) -> Option<(String, String)> {
    if looks_multi_step(raw) {
        return None;
    }
    let norm = normalized_reflex_phrase(raw);

    let extracted = if let Some(rest) = norm.strip_prefix("mach ").and_then(|r| r.strip_suffix(" auf")) {
        rest
    } else if let Some(rest) = norm.strip_prefix("mache ").and_then(|r| r.strip_suffix(" auf")) {
        rest
    } else if let Some(rest) = norm.strip_prefix("ruf ").and_then(|r| r.strip_suffix(" auf")) {
        rest
    } else if let Some(rest) = norm.strip_prefix("rufe ").and_then(|r| r.strip_suffix(" auf")) {
        rest
    } else {
        const PREFIXES: &[&str] = &[
            "öffne ", "oeffne ", "starte ", "geh auf ", "gehe auf ", "geh zu ", "gehe zu ",
            "navigiere zu ", "open ", "launch ", "start ", "go to ", "goto ", "navigate to ", "visit ",
        ];
        PREFIXES.iter().find_map(|p| norm.strip_prefix(p))?
    };

    let mut target = extracted.trim();
    const OPTIONAL_NOUNS: &[&str] = &[
        "mal ", "bitte ", "die webseite ", "die website ", "die seite ", "die app ",
        "das programm ", "den browser ", "the website ", "the site ", "the app ",
        "die ", "den ", "das ", "der ", "the ",
    ];
    loop {
        let before = target.len();
        for prefix in OPTIONAL_NOUNS {
            if let Some(rest) = target.strip_prefix(prefix) {
                target = rest.trim_start();
            }
        }
        if target.len() == before {
            break;
        }
    }
    if target.is_empty() {
        return None;
    }

    // 1. Curated desktop apps and websites (exact match only).
    if let Some((resolved, label)) = lookup_known_open_target(target) {
        return Some((resolved.to_string(), label.to_string()));
    }

    // 2. Explicit URL or domain token (single whitespace-free token).
    // Normalization lowercases app names, but URL paths and query values are case-sensitive.
    let original = raw.split_whitespace()
        .map(|w| w.trim_end_matches(['.', '!', '?', ',', ';']))
        .find(|w| w.to_lowercase() == target)?;
    parse_explicit_url_target(original)
}

/// Safe head start for a sentence still being spoken: the opening clause of `partial` when it only
/// opens an app or site or scrolls, e.g. `"Öffne Chrome"` in `"Öffne Chrome und dann 2048"`.
/// Returns that reflex and clause. Never closes, sends, deletes or types, and backs off on any hedge.
pub fn speculative_head_start(partial: &str) -> Option<(DirectReflex, String)> {
    const HEDGES: &[&str] = &[
        "nicht", "kein", "keine", "nie", "not", "no", "never", "don", "stattdessen", "instead",
        "lieber", "oder", "or", "aber", "but", "doch", "ohne", "without", "vielleicht", "maybe",
    ];
    const BREAKS: &[&str] = &["und", "dann", "danach", "anschließend", "anschliessend", "and", "then"];
    let lower = partial.to_lowercase();
    if lower.split(|c: char| !c.is_alphanumeric()).any(|w| HEDGES.contains(&w)) {
        return None;
    }
    let mut clause = Vec::new();
    for word in partial.split_whitespace() {
        let bare = word.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase();
        if BREAKS.contains(&bare.as_str()) {
            break;
        }
        clause.push(word.trim_end_matches([',', ';', '.', '!', '?']));
        // "Opal, öffne Chrome": the comma after the wake word does not end the clause.
        if word.ends_with([',', ';', '.', '!', '?']) && bare != "opal" {
            break;
        }
    }
    let clause = clause.join(" ");
    let reflex = match parse_direct_nav_reflex(&clause) {
        Some(scroll @ DirectReflex::Scroll { .. }) => scroll,
        // Tab, back and reload shortcuts wait for the whole sentence.
        Some(_) => return None,
        None => parse_simple_open_candidate(&clause)
            .map(|(target, label)| DirectReflex::OpenTarget { target, label })?,
    };
    Some((reflex, clause))
}

fn lookup_known_open_target(name: &str) -> Option<(&'static str, &'static str)> {
    match name {
        // Desktop apps (ShellExecuteW compatible on Windows)
        "chrome" | "google chrome" | "browser" => Some(("chrome.exe", "Chrome")),
        "edge" | "microsoft edge" => Some(("msedge.exe", "Edge")),
        "firefox" => Some(("firefox.exe", "Firefox")),
        "notepad" | "editor" => Some(("notepad.exe", "Notepad")),
        "rechner" | "taschenrechner" | "calculator" | "calc" => Some(("calc.exe", "Rechner")),
        "explorer" | "datei explorer" | "datei-explorer" | "file explorer" => Some(("explorer.exe", "Explorer")),
        "terminal" | "windows terminal" => Some(("wt.exe", "Terminal")),
        "powershell" => Some(("powershell.exe", "PowerShell")),
        "cmd" | "eingabeaufforderung" => Some(("cmd.exe", "Eingabeaufforderung")),
        "einstellungen" | "settings" | "windows einstellungen" => Some(("ms-settings:", "Einstellungen")),
        "paint" => Some(("mspaint.exe", "Paint")),
        "word" | "microsoft word" => Some(("winword.exe", "Word")),
        "excel" | "microsoft excel" => Some(("excel.exe", "Excel")),
        "powerpoint" | "microsoft powerpoint" => Some(("powerpnt.exe", "PowerPoint")),
        "outlook" => Some(("outlook.exe", "Outlook")),
        "vscode" | "vs code" | "visual studio code" => Some(("code", "VS Code")),
        "spotify" => Some(("spotify", "Spotify")),
        "snipping tool" => Some(("ms-screenclip:", "Snipping Tool")),
        // Well-known websites
        "linkedin" => Some(("https://www.linkedin.com", "LinkedIn")),
        "youtube" => Some(("https://www.youtube.com", "YouTube")),
        "google" => Some(("https://www.google.com", "Google")),
        "gmail" | "google mail" => Some(("https://mail.google.com", "Gmail")),
        "google calendar" | "google kalender" | "calendar" => Some(("https://calendar.google.com", "Google Calendar")),
        "google drive" => Some(("https://drive.google.com", "Google Drive")),
        "google maps" | "maps" => Some(("https://maps.google.com", "Google Maps")),
        "github" => Some(("https://github.com", "GitHub")),
        "chatgpt" => Some(("https://chatgpt.com", "ChatGPT")),
        "claude" => Some(("https://claude.ai", "Claude")),
        "gemini" => Some(("https://gemini.google.com", "Gemini")),
        "notion" => Some(("https://www.notion.so", "Notion")),
        "whatsapp" | "whatsapp web" => Some(("https://web.whatsapp.com", "WhatsApp")),
        "reddit" => Some(("https://www.reddit.com", "Reddit")),
        "wikipedia" => Some(("https://www.wikipedia.org", "Wikipedia")),
        "amazon" => Some(("https://www.amazon.de", "Amazon")),
        "deepl" => Some(("https://www.deepl.com", "DeepL")),
        "2048" | "spiel 2048" | "play2048" => Some(("https://play2048.co", "2048")),
        "twitter" => Some(("https://x.com", "X")),
        "stepstone" => Some(("https://www.stepstone.de", "StepStone")),
        "indeed" => Some(("https://de.indeed.com", "Indeed")),
        "xing" => Some(("https://www.xing.com", "XING")),
        _ => None,
    }
}

fn parse_explicit_url_target(token: &str) -> Option<(String, String)> {
    if token.contains(char::is_whitespace) || token.contains('\\') || token.contains('@') {
        return None;
    }
    let lower = token.to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        let host = opal_core::safety::host_of(token)?;
        return Some((token.to_string(), host));
    }
    if token.contains("://") {
        return None;
    }
    if lower.starts_with("www.") {
        let url = format!("https://{token}");
        let host = opal_core::safety::host_of(&url)?;
        return Some((url, host));
    }
    const WEB_TLDS: &[&str] = &[
        "com", "de", "org", "net", "io", "ai", "app", "dev", "co", "eu", "uk", "jobs",
        "at", "ch", "fr", "edu", "gov", "me", "rs", "gg", "tv", "xyz", "info", "biz",
    ];
    let host = opal_core::safety::host_of(token)?;
    let tld = host.rsplit('.').next()?;
    if !WEB_TLDS.contains(&tld) {
        return None;
    }
    Some((format!("https://{token}"), host))
}

fn load_api_key(env_name: &str) -> Option<String> {
    let non_empty = |k: String| Some(k.trim().to_owned()).filter(|k| !k.is_empty());
    std::env::var(env_name)
        .ok()
        .and_then(non_empty)
        .or_else(|| read_windows_user_env(env_name).and_then(non_empty))
        .or_else(|| read_windows_machine_env(env_name).and_then(non_empty))
        .or_else(|| {
            if !env_name.eq_ignore_ascii_case("GEMINI_API_KEY") {
                return None;
            }
            let path = opal_config_path()?;
            let bytes = std::fs::read(path).ok()?;
            load_api_key_from_config_bytes(&bytes)
        })
}

fn opal_config_path() -> Option<PathBuf> {
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        return Some(PathBuf::from(local).join("Opal").join("config.json"));
    }
    std::env::var_os("USERPROFILE")
        .map(|profile| PathBuf::from(profile).join("AppData").join("Local").join("Opal").join("config.json"))
}

fn load_api_key_from_config_bytes(bytes: &[u8]) -> Option<String> {
    let raw = std::str::from_utf8(bytes).ok()?.trim_start_matches('\u{feff}');
    let cfg: Value = serde_json::from_str(raw).ok()?;
    let candidate = cfg
        .get("gemini_api_key")
        .and_then(Value::as_str)
        .or_else(|| cfg.get("decision2")?.get("api_key")?.as_str())?;
    let trimmed = candidate.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

#[cfg(windows)]
fn read_windows_registry_env(
    root: windows::Win32::System::Registry::HKEY,
    subkey: windows::core::PCWSTR,
    name: &str,
) -> Option<String> {
    use std::ffi::c_void;
    use windows::Win32::Foundation::ERROR_SUCCESS;
    use windows::Win32::System::Registry::{RRF_RT_REG_EXPAND_SZ, RRF_RT_REG_SZ, RegGetValueW};
    use windows::core::HSTRING;

    let value_name = HSTRING::from(name);
    let flags = RRF_RT_REG_SZ | RRF_RT_REG_EXPAND_SZ;
    let mut bytes = 0u32;
    let status = unsafe {
        RegGetValueW(
            root,
            subkey,
            &value_name,
            flags,
            None,
            None,
            Some(&mut bytes),
        )
    };
    if status != ERROR_SUCCESS || bytes < 2 {
        return None;
    }
    let mut wide = vec![0u16; (bytes as usize).div_ceil(2)];
    let status = unsafe {
        RegGetValueW(
            root,
            subkey,
            &value_name,
            flags,
            None,
            Some(wide.as_mut_ptr() as *mut c_void),
            Some(&mut bytes),
        )
    };
    if status != ERROR_SUCCESS {
        return None;
    }
    let len = wide.iter().position(|&c| c == 0).unwrap_or(wide.len());
    Some(String::from_utf16_lossy(&wide[..len]))
}

#[cfg(windows)]
fn read_windows_user_env(name: &str) -> Option<String> {
    use windows::Win32::System::Registry::HKEY_CURRENT_USER;
    use windows::core::w;
    read_windows_registry_env(HKEY_CURRENT_USER, w!("Environment"), name)
}

#[cfg(windows)]
fn read_windows_machine_env(name: &str) -> Option<String> {
    use windows::Win32::System::Registry::HKEY_LOCAL_MACHINE;
    use windows::core::w;
    read_windows_registry_env(
        HKEY_LOCAL_MACHINE,
        w!(r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
        name,
    )
}

#[cfg(not(windows))]
fn read_windows_user_env(_name: &str) -> Option<String> {
    None
}

#[cfg(not(windows))]
fn read_windows_machine_env(_name: &str) -> Option<String> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use opal_core::{Rect, Screenshot};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn el(id: u32, name: &str) -> UiElement {
        UiElement {
            id,
            name: name.into(),
            control_type: "Button".into(),
            rect: Rect { left: 10, top: 10, right: 90, bottom: 40 },
            value: None,
            enabled: true,
        }
    }

    #[test]
    fn request_shape_text_only_and_multimodal() {
        let q = BTreeMap::from([
            ("q_key", Question::Noul { instructions: "Q?".into() }),
            (
                "choice_key",
                Question::Choice {
                    instructions: "Which?".into(),
                    criteria: BTreeMap::from([
                        ("e1".into(), "Button \"OK\"".into()),
                        ("e2".into(), "Button \"Cancel\"".into()),
                    ]),
                },
            ),
        ]);

        // Verified live text-only schema: `"input"` is a plain string.
        let text_body = build_request("gemini-decision-2", "hello", None, &q);
        assert_eq!(
            text_body,
            json!({
                "model": "gemini-decision-2",
                "input": "hello",
                "questions": {
                    "q_key": { "type": "noul", "instructions": "Q?" },
                    "choice_key": {
                        "type": "choice",
                        "instructions": "Which?",
                        "criteria": { "e1": "Button \"OK\"", "e2": "Button \"Cancel\"" }
                    }
                }
            })
        );

        // Multimodal request uses text + inline image parts.
        let mm_body = build_request("gemini-decision-2", "hello", Some("/9j/"), &q);
        assert_eq!(
            mm_body["input"],
            json!([
                { "type": "text", "text": "hello" },
                { "type": "image", "data": "/9j/", "mime_type": "image/jpeg" }
            ])
        );
    }

    #[test]
    fn response_parsing() {
        let body = json!({
            "answers": {
                "q_key": { "type": "noul", "noul": 0.99, "confidence": 0.99 },
                "choice_key": { "type": "choice", "choice": "e1", "probabilities": { "e1": 0.91 }, "confidence": 0.91 },
                "rubric": { "type": "score", "score": 1.4, "legend": {}, "probabilities": {}, "confidence": 0.6 }
            }
        });
        let a = parse_answers(body).unwrap();
        assert_eq!(noul(&a, "q_key"), Some((0.99, 0.99)));
        assert!(matches!(
            &a["choice_key"],
            Answer::Choice { choice, probabilities, confidence }
            if choice == "e1" && *confidence == 0.91 && probabilities.get("e1") == Some(&0.91)
        ));
        assert_eq!(a["rubric"], Answer::Other);
        assert!(parse_answers(json!({ "error": { "code": "safety", "message": "blocked" } })).is_err());
    }

    #[test]
    fn heuristic_gate() {
        assert!(heuristic_speech_gate("Opal, öffne LinkedIn", None));
        assert!(heuristic_speech_gate("Stopp, nimm die englische Version", Some("Anschreiben ACME")));
        assert!(heuristic_speech_gate("nein, das andere PDF", Some("CV hochladen")));
        assert!(heuristic_speech_gate("take the second one instead", Some("pick CV")));
        assert!(!heuristic_speech_gate("stopp", None), "no task, no wake word: private talk");
        assert!(!heuristic_speech_gate("Hast du heute schon gegessen?", Some("CV hochladen")));
        assert!(!heuristic_speech_gate("Ich ruf dich später an, okay", Some("CV hochladen")));
    }

    #[tokio::test]
    async fn without_key_everything_falls_back() {
        let cfg = Decision2Config {
            api_key_env: "OPAL_TEST_NO_SUCH_KEY_VAR".into(),
            enabled: false,
            ..Default::default()
        };
        let d = GeminiDecision2::new(cfg);
        assert!(!d.is_available());
        assert_eq!(d.endpoint(), DECISIONS_URL);
        let gate = d.is_speech_for_opal("Opal stopp", Some("x")).await;
        assert_eq!(gate, SpeechGateResult { for_opal: true, confidence: 0.5, via_model: false });
        let obs = ScreenObservation {
            seq: 1,
            window: None,
            url: None,
            elements: vec![el(1, "OK"), el(2, "Abbrechen")],
            screenshot: None,
            blocked: None,
            visible_text: vec![],
            scan_ms: 0,
        };
        assert_eq!(d.pick_ui_element(&obs, "confirm").await, None);
        assert_eq!(d.verify_after_batch(&obs, "goal").await, None);
        assert_eq!(DecisionClient::is_speech_for_opal(&d, "x", None).await, Err(DecisionError::NoApiKey));
        let too_many: Vec<UiElement> = (0..256).map(|i| el(i, "x")).collect();
        assert_eq!(
            DecisionClient::pick_ui_element(&d, &[], &too_many, "x").await,
            Err(DecisionError::TooManyChoices(256))
        );
    }

    #[test]
    fn key_from_env_custom_endpoint_and_redacted_debug() {
        let var = format!("OPAL_TEST_KEY_{}", std::process::id());
        // SAFETY: unique env var name scoped to this test.
        unsafe { std::env::set_var(&var, "  secret-key-xyz  ") };
        let d = GeminiDecision2::new(Decision2Config {
            api_key_env: var.clone(),
            endpoint: "http://127.0.0.1:9/decisions".into(),
            ..Default::default()
        });
        assert!(d.is_available());
        assert_eq!(d.active_key().as_deref(), Some("secret-key-xyz"));
        assert_eq!(d.endpoint(), "http://127.0.0.1:9/decisions");
        let dbg = format!("{d:?}");
        assert!(!dbg.contains("secret-key-xyz"), "API key must never appear in Debug: {dbg}");
        assert!(dbg.contains("has_key: true"));
        d.set_enabled(false);
        assert!(!d.is_available());
        assert_eq!(d.active_key(), None);
        d.set_enabled(true);
        assert!(d.is_available());
        unsafe { std::env::remove_var(&var) };
        assert_eq!(
            describe(&UiElement { value: Some("abc".into()), enabled: false, ..el(4, "Name") }),
            "Button \"Name\" value \"abc\" disabled"
        );
    }

    async fn read_http_request(stream: &mut tokio::net::TcpStream) -> (String, Value) {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        let header_end = loop {
            let n = stream.read(&mut chunk).await.unwrap();
            assert!(n > 0);
            buf.extend_from_slice(&chunk[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
        };
        let headers = String::from_utf8_lossy(&buf[..header_end]).to_string();
        let content_len: usize = headers
            .lines()
            .find_map(|l| {
                let (k, v) = l.split_once(':')?;
                k.eq_ignore_ascii_case("content-length").then(|| v.trim().parse().ok()).flatten()
            })
            .unwrap_or(0);
        while buf.len() < header_end + content_len {
            let n = stream.read(&mut chunk).await.unwrap();
            assert!(n > 0);
            buf.extend_from_slice(&chunk[..n]);
        }
        let body: Value = serde_json::from_slice(&buf[header_end..header_end + content_len]).unwrap();
        (headers, body)
    }

    async fn write_http_response(stream: &mut tokio::net::TcpStream, status: &str, body: &str) {
        let resp = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(resp.as_bytes()).await.unwrap();
        stream.flush().await.unwrap();
    }

    #[tokio::test]
    async fn live_contract_and_multimodal_400_fallback() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            // Request 1: text-only speech gate
            let (mut s1, _) = listener.accept().await.unwrap();
            let (h1, b1) = read_http_request(&mut s1).await;
            assert!(h1.to_ascii_lowercase().contains("x-goog-api-key: test-key-99"), "{h1}");
            assert_eq!(b1["model"], "gemini-decision-2");
            assert!(b1["input"].is_string(), "text-only input must be a string: {b1}");
            write_http_response(
                &mut s1,
                "200 OK",
                r#"{"answers":{"for_opal":{"type":"noul","noul":0.97,"confidence":0.97}}}"#,
            )
            .await;

            // Request 2: multimodal pick -> simulate HTTP 400
            let (mut s2, _) = listener.accept().await.unwrap();
            let (_, b2) = read_http_request(&mut s2).await;
            assert!(b2["input"].is_array(), "first attempt with screenshot should be multimodal: {b2}");
            write_http_response(
                &mut s2,
                "400 Bad Request",
                r#"{"error":{"message":"image input not supported"}}"#,
            )
            .await;

            // Request 3: automatic text-only retry -> 200 OK
            let (mut s3, _) = listener.accept().await.unwrap();
            let (_, b3) = read_http_request(&mut s3).await;
            assert!(b3["input"].is_string(), "fallback retry must be text-only string: {b3}");
            write_http_response(
                &mut s3,
                "200 OK",
                r#"{"answers":{"element":{"type":"choice","choice":"e2","probabilities":{"e1":0.09,"e2":0.91},"confidence":0.91}}}"#,
            )
            .await;
        });

        let client = GeminiDecision2 {
            cfg: Decision2Config {
                enabled: true,
                model: "gemini-decision-2".into(),
                endpoint: format!("http://{addr}/v1beta/decisions"),
                api_key_env: "OPAL_UNUSED".into(),
            },
            enabled: AtomicBool::new(true),
            key: RwLock::new(Some("test-key-99".into())),
            http: build_http_client(),
        };

        let speech = client.is_speech_for_opal("klick auf Bewerben", Some("LinkedIn")).await;
        assert_eq!(speech, SpeechGateResult { for_opal: true, confidence: 0.97, via_model: true });

        let obs = ScreenObservation {
            seq: 3,
            window: None,
            url: Some("https://linkedin.com/jobs".into()),
            elements: vec![el(1, "Abbrechen"), el(2, "Bewerben")],
            screenshot: Some(Screenshot {
                mime: "image/jpeg".into(),
                base64: "/9j/AAAA".into(),
                width: 100,
                height: 100,
                scale: 1.0,
                origin_x: 0,
                origin_y: 0,
            }),
            blocked: None,
            visible_text: vec![],
            scan_ms: 4,
        };
        let picked = client.pick_ui_element(&obs, "Bewerben klicken").await;
        assert_eq!(picked, Some((2, 0.91)));

        server.await.unwrap();
    }

    #[test]
    fn speech_timeout_is_at_least_800ms_and_step_timeout_preserved() {
        assert!(SPEECH_TIMEOUT >= Duration::from_millis(800));
        assert_eq!(SPEECH_TIMEOUT, Duration::from_millis(900));
        assert_eq!(STEP_TIMEOUT, Duration::from_millis(1500));
    }

    #[test]
    fn config_json_key_parsing_handles_bom_whitespace_and_nested_format() {
        assert_eq!(
            load_api_key_from_config_bytes(br#"{"gemini_api_key":"  abc-123  "}"#).as_deref(),
            Some("abc-123")
        );
        assert_eq!(
            load_api_key_from_config_bytes("\u{feff}{\"gemini_api_key\":\"bom-key\"}".as_bytes()).as_deref(),
            Some("bom-key")
        );
        assert_eq!(
            load_api_key_from_config_bytes(br#"{"decision2":{"api_key":"nested-key"}}"#).as_deref(),
            Some("nested-key")
        );
        assert_eq!(load_api_key_from_config_bytes(br#"{"gemini_api_key":"   "}"#), None);
    }

    #[tokio::test]
    async fn warm_up_is_noop_when_disabled_and_hits_endpoint_when_available() {
        let off = GeminiDecision2::disabled();
        off.warm_up().await;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut s, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 1024];
            let n = s.read(&mut buf).await.unwrap();
            let req = String::from_utf8_lossy(&buf[..n]);
            assert!(req.starts_with("HEAD "), "warm_up should issue lightweight HEAD: {req}");
            assert!(!req.contains("secret-warm-key"), "warm_up must never send API key");
            let resp = "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n";
            s.write_all(resp.as_bytes()).await.unwrap();
            s.flush().await.unwrap();
        });

        let client = GeminiDecision2 {
            cfg: Decision2Config {
                enabled: true,
                model: "gemini-decision-2".into(),
                endpoint: format!("http://{addr}/v1beta/decisions"),
                api_key_env: "OPAL_UNUSED".into(),
            },
            enabled: AtomicBool::new(true),
            key: RwLock::new(Some("secret-warm-key".into())),
            http: build_http_client(),
        };
        client.warm_up().await;
        server.await.unwrap();
    }

    #[tokio::test]
    async fn resolve_spoken_question_offline_fallback() {
        let d = GeminiDecision2::disabled();
        let cities = vec!["München".to_string(), "Frankfurt".to_string(), "Berlin".to_string()];

        assert_eq!(d.resolve_spoken_question("   ", "Welcher Standort?", &cities).await, SpokenQuestionDecision::Ignore);
        assert_eq!(
            d.resolve_spoken_question("nimm München", "Welcher Standort?", &cities).await,
            SpokenQuestionDecision::Answer("München".into())
        );
        assert_eq!(
            d.resolve_spoken_question("die zweite bitte", "Welcher Standort?", &cities).await,
            SpokenQuestionDecision::Answer("Frankfurt".into())
        );
        assert_eq!(
            d.resolve_spoken_question("Stopp", "Welcher Standort?", &cities).await,
            SpokenQuestionDecision::CancelOrNewTask("Stopp".into())
        );
        assert_eq!(
            d.resolve_spoken_question("Abbrechen, öffne lieber Chrome", "Welcher Standort?", &cities).await,
            SpokenQuestionDecision::CancelOrNewTask("Abbrechen, öffne lieber Chrome".into())
        );
        assert_eq!(
            d.resolve_spoken_question("mach weiter", "Fertig?", &["Weiter".to_string()]).await,
            SpokenQuestionDecision::Answer("Weiter".into())
        );
        assert_eq!(
            d.resolve_spoken_question("Max Mustermann", "Wie lautet dein Name?", &[]).await,
            SpokenQuestionDecision::Answer("Max Mustermann".into())
        );
    }

    #[tokio::test]
    async fn handover_requires_an_explicit_unambiguous_confirmation() {
        let d = GeminiDecision2::disabled();
        let options = ["Weiter".to_owned(), "Abbrechen".to_owned()];
        for opts in [&options[..], &options[..1]] {
            for text in ["Nein", "Nicht weiter", "kein weiter", "noch nicht weiter", "bitte nicht weiter",
                "Ja, nicht weiter", "Abbrechen", "Stopp", "Stop", "cancel", "lass es", "nicht fertig"] {
                assert_eq!(d.resolve_spoken_question(text, "Fertig?", opts).await,
                    SpokenQuestionDecision::CancelOrNewTask("Abbrechen".into()));
            }
            for text in ["Warte mal", "Sekunde", "Vielleicht weiter", "weiterleiten", "ok warte", "ja aber", ""] {
                assert_eq!(d.resolve_spoken_question(text, "Fertig?", opts).await, SpokenQuestionDecision::Ignore);
            }
            for text in ["Fertig, mach weiter", "Ok weiter", "weiter", "mach weiter", "fertig", "erledigt",
                "ok", "okay", "ja", "done", "continue", "go on", "ready", "Opal, bitte weiter!"] {
                assert_eq!(d.resolve_spoken_question(text, "Fertig?", opts).await,
                    SpokenQuestionDecision::Answer("Weiter".into()));
            }
        }
        assert_eq!(d.resolve_spoken_question("Sekunde", "Stadt?", &["Bonn".into(), "Berlin".into()]).await,
            SpokenQuestionDecision::Ignore);
    }

    #[tokio::test]
    async fn resolve_spoken_question_batched_decision2_contract() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            // 1. Batched choice answer (intent + option in ONE request)
            let (mut s1, _) = listener.accept().await.unwrap();
            let (_, b1) = read_http_request(&mut s1).await;
            assert!(b1["questions"]["intent"].is_object());
            assert!(b1["questions"]["option"].is_object());
            assert!(b1["questions"]["option"]["criteria"]["o0"].as_str().unwrap().contains("München"));
            write_http_response(
                &mut s1,
                "200 OK",
                r#"{"answers":{"intent":{"type":"choice","choice":"answer","confidence":0.98},"option":{"type":"choice","choice":"o0","confidence":0.97}}}"#,
            )
            .await;

            // 2. Cancel / pivot to another task
            let (mut s2, _) = listener.accept().await.unwrap();
            let _ = read_http_request(&mut s2).await;
            write_http_response(
                &mut s2,
                "200 OK",
                r#"{"answers":{"intent":{"type":"choice","choice":"cancel_or_new_task","confidence":0.95},"option":{"type":"choice","choice":"o1","confidence":0.52}}}"#,
            )
            .await;

            // 3. Unrelated side chatter -> Ignore
            let (mut s3, _) = listener.accept().await.unwrap();
            let _ = read_http_request(&mut s3).await;
            write_http_response(
                &mut s3,
                "200 OK",
                r#"{"answers":{"intent":{"type":"choice","choice":"ignore","confidence":0.99},"option":{"type":"choice","choice":"o0","confidence":0.50}}}"#,
            )
            .await;
        });

        let client = GeminiDecision2 {
            cfg: Decision2Config {
                enabled: true,
                model: "gemini-decision-2".into(),
                endpoint: format!("http://{addr}/v1beta/decisions"),
                api_key_env: "OPAL_UNUSED".into(),
            },
            enabled: AtomicBool::new(true),
            key: RwLock::new(Some("test-key".into())),
            http: build_http_client(),
        };
        let opts = vec!["München".to_string(), "Frankfurt".to_string()];

        assert_eq!(
            client.resolve_spoken_question("nimm München", "Welcher Standort?", &opts).await,
            SpokenQuestionDecision::Answer("München".into())
        );
        assert_eq!(
            client.resolve_spoken_question("Vergiss es, öffne Chrome", "Welcher Standort?", &opts).await,
            SpokenQuestionDecision::CancelOrNewTask("Vergiss es, öffne Chrome".into())
        );
        assert_eq!(
            client.resolve_spoken_question("Hast du heute schon gegessen?", "Welcher Standort?", &opts).await,
            SpokenQuestionDecision::Ignore
        );
        server.await.unwrap();
    }

    #[test]
    fn screenless_shortcuts_are_exact_and_safe() {
        let client = GeminiDecision2::new(Decision2Config { enabled: true, ..Default::default() });
        let cases: &[(&[&str], &[&str])] = &[
            (&["tab schließen", "schließ den tab", "close tab"], &["ctrl", "w"]),
            (&["neuer tab", "neuen tab öffnen", "new tab"], &["ctrl", "t"]),
            (&["tab wiederherstellen", "geschlossenen tab öffnen", "reopen tab"], &["ctrl", "shift", "t"]),
            (&["nächster tab", "next tab"], &["ctrl", "tab"]),
            (&["vorheriger tab", "previous tab"], &["ctrl", "shift", "tab"]),
            (&["neu laden", "aktualisieren", "seite neu laden", "refresh", "reload"], &["f5"]),
            (&["zurück", "geh zurück", "seite zurück", "go back", "back"], &["alt", "left"]),
            (&["vorwärts", "go forward", "forward"], &["alt", "right"]),
            (&["adresszeile", "address bar"], &["ctrl", "l"]),
            (&["ganz nach oben", "scroll to top"], &["ctrl", "home"]),
            (&["ganz nach unten", "scroll to bottom"], &["ctrl", "end"]),
            (&["seite runter", "page down"], &["pagedown"]),
            (&["seite hoch", "page up"], &["pageup"]),
            (&["fenster wechseln", "nächstes fenster", "switch window", "alt tab"], &["alt", "tab"]),
            (&["minimieren", "fenster minimieren", "minimize", "minimize window"], &["win", "down"]),
            (&["kopieren", "copy"], &["ctrl", "c"]),
            (&["einfügen", "paste"], &["ctrl", "v"]),
            (&["rückgängig", "undo"], &["ctrl", "z"]),
            (&["wiederholen", "redo"], &["ctrl", "y"]),
            (&["alles markieren", "alles auswählen", "select all"], &["ctrl", "a"]),
        ];
        for (phrases, keys) in cases {
            for phrase in *phrases {
                for input in [phrase.to_string(), format!("BITTE {} MAL!", phrase.to_uppercase())] {
                    match client.screenless_reflex(&input) {
                        Some(DirectReflex::PressKeys { keys: actual, summary }) => {
                            assert_eq!(&actual, keys, "{input}");
                            assert!(!summary.contains(['(', ')', '—']), "{summary}");
                        }
                        other => panic!("{input}: {other:?}"),
                    }
                }
            }
        }
        for (phrases, dy) in [
            (&["runterscrollen", "scroll runter", "nach unten scrollen", "weiter runter", "scroll down"][..], 5),
            (&["hochscrollen", "scroll hoch", "nach oben scrollen", "scroll up"][..], -5),
        ] {
            for phrase in phrases {
                match client.screenless_reflex(phrase) {
                    Some(DirectReflex::Scroll { dx, dy: actual, summary }) => {
                        assert_eq!((dx, actual), (0, dy));
                        assert!(!summary.contains(['(', ')', '—']));
                    }
                    other => panic!("{phrase}: {other:?}"),
                }
            }
        }
        for input in ["öffne Chrome und suche 2048", "öffne YouTube und spiel Musik", "scroll runter und kopieren",
            "alt f4", "fenster schließen", "delete", "löschen", "f11", "fullscreen", "vollbild", "maximize",
            "maximieren", "win up"] {
            assert_eq!(client.screenless_reflex(input), None, "{input}");
        }
        // Banking URLs resolve as OpenTarget so the orchestrator's hard safety::gate_action blocks
        // them immediately without invoking any LLM planner.
        for input in ["öffne https://banking.dkb.de", "open sparkasse.de"] {
            let Some(DirectReflex::OpenTarget { target, .. }) = client.screenless_reflex(input) else {
                panic!("expected OpenTarget for immediate safety gate: {input}");
            };
            assert!(opal_core::safety::is_banking_url(&target), "{target}");
        }
    }

    #[test]
    fn screenless_open_aliases_are_single_targets() {
        let client = GeminiDecision2::new(Decision2Config { enabled: true, ..Default::default() });
        for (alias, target) in [
            ("youtube", "https://www.youtube.com"), ("gmail", "https://mail.google.com"),
            ("google mail", "https://mail.google.com"), ("google", "https://www.google.com"),
            ("google kalender", "https://calendar.google.com"), ("calendar", "https://calendar.google.com"),
            ("google drive", "https://drive.google.com"), ("github", "https://github.com"),
            ("chatgpt", "https://chatgpt.com"), ("linkedin", "https://www.linkedin.com"),
            ("einstellungen", "ms-settings:"), ("settings", "ms-settings:"), ("rechner", "calc.exe"),
            ("calculator", "calc.exe"), ("editor", "notepad.exe"), ("notepad", "notepad.exe"),
            ("explorer", "explorer.exe"), ("datei explorer", "explorer.exe"), ("terminal", "wt.exe"),
            ("spotify", "spotify"), ("vs code", "code"), ("vscode", "code"),
        ] {
            for command in [format!("öffne {alias}"), format!("mach {alias} auf"),
                format!("open {alias}"), format!("geh auf {alias}")] {
                assert!(matches!(client.screenless_reflex(&command),
                    Some(DirectReflex::OpenTarget { target: ref actual, .. }) if actual == target), "{command}");
            }
        }
    }

    #[test]
    fn direct_reflex_local_parsers_open_nav_click_and_reject_multistep() {
        assert_eq!(
            parse_simple_open_candidate("Öffne Chrome"),
            Some(("chrome.exe".into(), "Chrome".into()))
        );
        assert_eq!(
            parse_simple_open_candidate("Opal, öffne bitte LinkedIn!"),
            Some(("https://www.linkedin.com".into(), "LinkedIn".into()))
        );
        assert_eq!(
            parse_simple_open_candidate("Öffne YouTube"),
            Some(("https://www.youtube.com".into(), "YouTube".into()))
        );
        assert_eq!(
            parse_simple_open_candidate("Geh auf play2048.co"),
            Some(("https://play2048.co".into(), "play2048.co".into()))
        );
        assert_eq!(
            parse_simple_open_candidate("Mach mal Notepad auf"),
            Some(("notepad.exe".into(), "Notepad".into()))
        );

        assert_eq!(
            parse_simple_open_candidate("Open https://example.com/AbC"),
            Some(("https://example.com/AbC".into(), "example.com".into()))
        );
        // Multi-step or vague UI targets must NOT match simple open!
        assert_eq!(parse_simple_open_candidate("Öffne LinkedIn und bewirb dich auf 3 Stellen"), None);
        assert_eq!(
            parse_simple_open_candidate("Öffne Chrome, dann das Spiel 2048, und mach den Vollbildmodus an"),
            None
        );
        assert_eq!(parse_simple_open_candidate("Open drafts"), None);
        assert_eq!(parse_simple_open_candidate("Open site"), None);

        // Scroll & navigation shortcuts
        assert!(matches!(parse_direct_nav_reflex("scroll runter"), Some(DirectReflex::Scroll { dy: 5, .. })));
        assert!(matches!(parse_direct_nav_reflex("Scroll mal hoch"), Some(DirectReflex::Scroll { dy: -5, .. })));
        assert!(matches!(
            parse_direct_nav_reflex("geh zurück"),
            Some(DirectReflex::PressKeys { ref keys, .. }) if keys == &["alt", "left"]
        ));
        assert!(matches!(
            parse_direct_nav_reflex("neuer Tab"),
            Some(DirectReflex::PressKeys { ref keys, .. }) if keys == &["ctrl", "t"]
        ));
        assert!(matches!(
            parse_direct_nav_reflex("Tab schließen"),
            Some(DirectReflex::PressKeys { ref keys, .. }) if keys == &["ctrl", "w"]
        ));
        assert!(matches!(
            parse_direct_nav_reflex("aktualisieren"),
            Some(DirectReflex::PressKeys { ref keys, .. }) if keys == &["f5"]
        ));
        assert_eq!(parse_direct_nav_reflex("scroll runter und klick auf Senden"), None);

        // Click intents
        assert!(is_explicit_click_intent("Klick auf Weiter"));
        assert!(is_explicit_click_intent("Drück Senden"));
        assert!(is_explicit_click_intent("Klick auf New Game"));
        assert!(!is_explicit_click_intent("Klick auf Weiter und gib die E-Mail ein"));
    }

    #[test]
    fn speculative_head_start_takes_only_a_safe_opening_clause() {
        let chrome = DirectReflex::OpenTarget { target: "chrome.exe".into(), label: "Chrome".into() };
        for partial in ["Öffne Chrome", "Öffne Chrome und dann das Spiel 2048", "Opal, mach Chrome auf, dann 2048"] {
            let (reflex, _) = speculative_head_start(partial).unwrap_or_else(|| panic!("{partial}"));
            assert_eq!(reflex, chrome, "{partial}");
        }
        assert_eq!(speculative_head_start("Öffne Chrome und dann").unwrap().1, "Öffne Chrome");
        assert!(matches!(speculative_head_start("Scroll runter und dann"), Some((DirectReflex::Scroll { dy: 5, .. }, _))));
        for partial in [
            "Öffne", "Öffne Chrome nicht", "Öffne lieber Edge", "Mach den Tab zu und", "Tab schließen",
            "Lösche die Datei und", "Schick die Mail ab", "Öffne Chrome oder Edge",
        ] {
            assert_eq!(speculative_head_start(partial), None, "{partial}");
        }
    }

    fn test_client(addr: std::net::SocketAddr) -> GeminiDecision2 {
        GeminiDecision2 {
            cfg: Decision2Config {
                enabled: true,
                model: "gemini-decision-2".into(),
                endpoint: format!("http://{addr}/v1beta/decisions"),
                api_key_env: "OPAL_UNUSED".into(),
            },
            enabled: AtomicBool::new(true),
            key: RwLock::new(Some("test-key".into())),
            http: build_http_client(),
        }
    }

    #[tokio::test]
    async fn speech_gate_respects_model_and_preserves_commands_during_outage() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = test_client(listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            for (status, body) in [
                ("200 OK", r#"{"answers":{"for_opal":{"type":"noul","noul":0.04,"confidence":0.96}}}"#),
                ("503 Service Unavailable", "{}"),
            ] {
                let (mut socket, _) = listener.accept().await.unwrap();
                read_http_request(&mut socket).await;
                write_http_response(&mut socket, status, body).await;
            }
        });
        let private = client.is_speech_for_opal("Ich ruf dich später an", None).await;
        assert!(private.via_model && !private.for_opal);
        let command = client.is_speech_for_opal("öffne Chrome", None).await;
        assert!(!command.via_model && command.for_opal);
        server.await.unwrap();

        *client.key.write().unwrap() = None;
        for text in ["weiter", "stopp", "mach das zu", "scroll runter", "go back", "yes", "das andere",
            "Öffne jetzt bitte Chrome und gehe danach auf LinkedIn und suche dort nach BCG"] {
            let result = client.is_speech_for_opal(text, None).await;
            assert!(result.for_opal && !result.via_model, "{text}");
        }
        for noise in ["", " ...", "!“", "Äh.", "ähm", "hm", "hmm", "uh", "Um!"] {
            assert!(!client.is_speech_for_opal(noise, Some("test")).await.for_opal, "{noise}");
        }
    }

    #[tokio::test]
    async fn chained_and_non_click_tasks_never_reach_the_reflex_model() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = test_client(listener.local_addr().unwrap());
        let obs = ScreenObservation {
            seq: 1, window: None, url: None, elements: vec![el(1, "Weiter"), el(2, "Senden")],
            screenshot: None, blocked: None, visible_text: vec![], scan_ms: 0,
        };
        for text in [
            "Öffne Chrome und dann 2048", "Öffne LinkedIn und such nach BCG",
            "Öffne LinkedIn, such nach McKinsey", "Geh auf YouTube und spiel Musik",
            "Klick auf Weiter und füll das Formular aus", "Scroll runter danach zurück",
            "Öffne Chrome sowie LinkedIn", "Open Chrome and then 2048",
            "Open LinkedIn then search for BCG", "Click Next after opening Chrome",
            "Scroll down also click Next", "Scroll runter öffne Chrome", "Open a tab visit LinkedIn", "Open Chrome. Open LinkedIn", "scroll down\nreload",
            "Bitte kannst du bitte mal kurz die Webseite LinkedIn öffnen",
            "Please can you please scroll down more please", "Such nach BCG",
            "Type Weiter", "Fill in the form", "Schreib Senden", "Klick nicht auf Senden",
        ] {
            assert_eq!(client.classify_direct_reflex(text, &obs, 0.1).await, DirectReflex::NeedsPlanner, "{text}");
        }
        assert!(tokio::time::timeout(Duration::from_millis(20), listener.accept()).await.is_err());
    }

    #[tokio::test]
    async fn short_opens_and_unique_visible_clicks_never_use_http() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = test_client(listener.local_addr().unwrap());
        let mut obs = ScreenObservation {
            seq: 1, window: None, url: None, elements: vec![el(1, "Weiter"), el(2, "Senden")],
            screenshot: None, blocked: None, visible_text: vec![], scan_ms: 0,
        };
        for text in ["Öffne Chrome", "Öffne 2048", "Open https://example.com/AbC"] {
            assert!(matches!(client.classify_direct_reflex(text, &obs, 0.9).await, DirectReflex::OpenTarget { .. }));
        }
        assert_eq!(client.classify_direct_reflex("Klick auf WEITER", &obs, 0.9).await,
            DirectReflex::ClickElement { element_id: 1, confidence: 1.0 });
        obs.elements[0].rect = Rect::default();
        assert!(!matches_click_target("Klick auf Weiter", &obs, 1));
        assert!(tokio::time::timeout(Duration::from_millis(20), listener.accept()).await.is_err());
    }

    #[tokio::test]
    async fn click_requires_confidence_and_unique_matching_enabled_label() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = test_client(listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            for (id, confidence) in [(2, 0.89), (1, 0.99), (9, 0.99), (2, 0.90)] {
                let (mut socket, _) = listener.accept().await.unwrap();
                read_http_request(&mut socket).await;
                let reply = json!({"answers":{"element":{"type":"choice","choice":format!("e{id}"),"confidence":confidence}}});
                write_http_response(&mut socket, "200 OK", &reply.to_string()).await;
            }
        });
        let mut obs = ScreenObservation {
            seq: 1, window: None, url: None, elements: vec![el(1, "Senden"), el(2, "Jetzt\nweiter")],
            screenshot: None, blocked: None, visible_text: vec![], scan_ms: 0,
        };
        for _ in 0..3 {
            assert_eq!(client.classify_direct_reflex("Klick auf Jetzt weiter", &obs, 0.1).await, DirectReflex::NeedsPlanner);
        }
        assert_eq!(client.classify_direct_reflex("Klick auf Jetzt weiter", &obs, 0.1).await,
            DirectReflex::ClickElement { element_id: 2, confidence: 0.90 });
        server.await.unwrap();
        obs.elements[1].name = "Weiter".into();
        obs.elements[1].enabled = false;
        assert!(!matches_click_target("Klick auf Weiter", &obs, 2));
        obs.elements[1].enabled = true;
        obs.elements[1].control_type = "Edit".into();
        assert!(!matches_click_target("Nimm den Weiter Button", &obs, 2));
        obs.elements.push(el(3, "weiter"));
        assert!(!matches_click_target("Klick auf Weiter", &obs, 2));
    }

    #[tokio::test]
    async fn classify_direct_reflex_batched_http_contract() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            // 1. Simple open confirmed by Decision 2 (`is_simple_open = 0.96`)
            let (mut s1, _) = listener.accept().await.unwrap();
            let (_, b1) = read_http_request(&mut s1).await;
            assert!(b1["questions"]["is_simple_open"].is_object());
            write_http_response(
                &mut s1,
                "200 OK",
                r#"{"answers":{"is_simple_open":{"type":"noul","noul":0.96,"confidence":0.96}}}"#,
            )
            .await;

            // 2. Natural navigation paraphrase requests only a kind, never an element.
            let (mut s2, _) = listener.accept().await.unwrap();
            let (_, b2) = read_http_request(&mut s2).await;
            assert!(b2["questions"]["kind"].is_object());
            assert!(b2["questions"].get("element").is_none());
            write_http_response(
                &mut s2,
                "200 OK",
                r#"{"answers":{"kind":{"type":"choice","choice":"reload","confidence":0.94},"element":{"type":"choice","choice":"e1","confidence":0.55}}}"#,
            )
            .await;

            // 3. Natural click paraphrase -> ONE batched call picks click_element + e2
            let (mut s3, _) = listener.accept().await.unwrap();
            let (_, b3) = read_http_request(&mut s3).await;
            assert!(b3["questions"]["kind"].is_object());
            assert!(b3["questions"]["element"].is_object());
            write_http_response(
                &mut s3,
                "200 OK",
                r#"{"answers":{"kind":{"type":"choice","choice":"click_element","confidence":0.93},"element":{"type":"choice","choice":"e2","confidence":0.95}}}"#,
            )
            .await;
        });

        let client = test_client(addr);
        let obs = ScreenObservation {
            seq: 1,
            window: None,
            url: Some("https://linkedin.com".into()),
            elements: vec![el(1, "Abbrechen"), el(2, "Senden")],
            screenshot: None,
            blocked: None,
            visible_text: vec![],
            scan_ms: 3,
        };

        assert_eq!(
            client.classify_direct_reflex("Öffne bitte mal die Webseite LinkedIn", &obs, 0.85).await,
            DirectReflex::OpenTarget {
                target: "https://www.linkedin.com".into(),
                label: "LinkedIn".into(),
            }
        );
        assert!(matches!(
            client.classify_direct_reflex("Kannst du die Seite nochmal laden?", &obs, 0.85).await,
            DirectReflex::PressKeys { ref keys, .. } if keys == &["f5"]
        ));
        assert_eq!(
            client.classify_direct_reflex("Nimm den Senden Button", &obs, 0.85).await,
            DirectReflex::ClickElement { element_id: 2, confidence: 0.95 }
        );
        assert!(matches!(client.classify_direct_reflex("scroll runter", &obs, 0.85).await,
            DirectReflex::Scroll { dy: 5, .. }));
        // Multi-step short-circuits locally without any extra HTTP request!
        assert_eq!(
            client
                .classify_direct_reflex("Öffne LinkedIn und bewirb dich auf 3 Stellen", &obs, 0.85)
                .await,
            DirectReflex::NeedsPlanner
        );
        server.await.unwrap();
    }

    /// Read-only live smoke test against `gemini-decision-2` using `GEMINI_API_KEY` from process,
    /// Windows User env, or `%LOCALAPPDATA%\Opal\config.json`. Skips cleanly when no key is configured.
    #[tokio::test]
    async fn live_gemini_decision2_smoke_test() {
        let client = GeminiDecision2::new(Decision2Config::default());
        if !client.is_available() {
            eprintln!("skipping live_gemini_decision2_smoke_test: GEMINI_API_KEY not set");
            return;
        }

        // 1. Warm up TLS keep-alive pool.
        let t_warm = Instant::now();
        client.warm_up().await;
        let warm_up_ms = t_warm.elapsed().as_millis();

        // 2. Live speech gate (`is_speech_for_opal` with SPEECH_TIMEOUT = 900 ms) must return via_model == true!
        let t0 = Instant::now();
        let cmd_no_wake = client.is_speech_for_opal("Öffne LinkedIn", None).await;
        let cmd_ms = t0.elapsed().as_millis();
        assert!(cmd_no_wake.via_model, "expected via_model=true within 900ms, got {cmd_no_wake:?}");
        assert!(cmd_no_wake.for_opal, "expected German command without wake word to pass: {cmd_no_wake:?}");

        let t1 = Instant::now();
        let corr = client
            .is_speech_for_opal("Nimm doch den englischen Lebenslauf", Some("Bewerbung bei ACME"))
            .await;
        let corr_ms = t1.elapsed().as_millis();
        assert!(corr.via_model, "expected via_model=true: {corr:?}");
        assert!(corr.for_opal, "expected task correction to pass: {corr:?}");

        let t2 = Instant::now();
        let chatter = client
            .is_speech_for_opal("Hast du heute schon gegessen?", Some("Bewerbung abschicken"))
            .await;
        let chatter_ms = t2.elapsed().as_millis();
        assert!(chatter.via_model, "expected via_model=true: {chatter:?}");
        assert!(!chatter.for_opal, "expected private chatter rejected: {chatter:?}");

        for text in ["weiter", "stopp", "mach das zu", "öffne Chrome", "scroll runter", "go back"] {
            let result = client.is_speech_for_opal(text, None).await;
            assert!(result.via_model && result.for_opal, "missed {text}: {result:?}");
        }

        // 3. Live spoken question resolution (`resolve_spoken_question`).
        let cities = vec!["München".to_string(), "Frankfurt".to_string(), "Berlin".to_string()];
        let t3 = Instant::now();
        let q_city = client.resolve_spoken_question("nimm München", "Welcher Standort?", &cities).await;
        let q_city_ms = t3.elapsed().as_millis();
        assert_eq!(q_city, SpokenQuestionDecision::Answer("München".into()));

        let t4 = Instant::now();
        let q_cont = client
            .resolve_spoken_question("mach weiter", "Sicherheitsprüfung gelöst?", &["Weiter".into(), "Abbrechen".into()])
            .await;
        let q_cont_ms = t4.elapsed().as_millis();
        assert_eq!(q_cont, SpokenQuestionDecision::Answer("Weiter".into()));

        let t5 = Instant::now();
        let q_cancel = client
            .resolve_spoken_question("Abbrechen, öffne stattdessen Chrome", "Welcher Standort?", &cities)
            .await;
        let q_cancel_ms = t5.elapsed().as_millis();
        assert!(
            matches!(q_cancel, SpokenQuestionDecision::CancelOrNewTask(_)),
            "expected CancelOrNewTask, got {q_cancel:?}"
        );

        let t6 = Instant::now();
        let q_ignore = client
            .resolve_spoken_question("Hast du heute schon gegessen?", "Welcher Standort?", &cities)
            .await;
        let q_ignore_ms = t6.elapsed().as_millis();
        assert_eq!(q_ignore, SpokenQuestionDecision::Ignore);

        // 4. Live direct reflex classification.
        let obs = ScreenObservation {
            seq: 1,
            window: None,
            url: Some("https://google.com".into()),
            elements: vec![el(1, "Abbrechen"), el(2, "Weiter")],
            screenshot: None,
            blocked: None,
            visible_text: vec![],
            scan_ms: 2,
        };
        let t7 = Instant::now();
        let open_reflex = client.classify_direct_reflex("Öffne LinkedIn", &obs, 0.85).await;
        let open_ms = t7.elapsed().as_millis();
        assert_eq!(
            open_reflex,
            DirectReflex::OpenTarget {
                target: "https://www.linkedin.com".into(),
                label: "LinkedIn".into(),
            }
        );

        let t8 = Instant::now();
        let click_reflex = client.classify_direct_reflex("Klick auf Weiter", &obs, 0.85).await;
        let click_ms = t8.elapsed().as_millis();
        assert!(
            matches!(click_reflex, DirectReflex::ClickElement { element_id: 2, .. }),
            "expected click element 2 (Weiter), got {click_reflex:?}"
        );

        let multi = client
            .classify_direct_reflex("Öffne LinkedIn und bewirb dich auf 3 Stellen", &obs, 0.85)
            .await;
        assert_eq!(multi, DirectReflex::NeedsPlanner);

        eprintln!(
            "LIVE DECISION 2 LATENCIES: warm_up={warm_up_ms}ms, speech_cmd={cmd_ms}ms (conf={:.3}), \
             speech_corr={corr_ms}ms (conf={:.3}), speech_chatter={chatter_ms}ms (conf={:.3}), \
             q_city={q_city_ms}ms, q_cont={q_cont_ms}ms, q_cancel={q_cancel_ms}ms, q_ignore={q_ignore_ms}ms, \
             reflex_open={open_ms}ms, reflex_click={click_ms}ms",
            cmd_no_wake.confidence, corr.confidence, chatter.confidence
        );
    }
}
