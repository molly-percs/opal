//! The only two hard stops: captchas and online banking. Everything else runs without confirmation.
//! Detection is read-only. A captcha is never solved, clicked or bypassed: the run pauses and the user takes over.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::protocol::{Action, ScreenObservation, Target, UiElement};
use crate::state::BlockReason;

/// Hosts that are online banking. A host matches itself and its subdomains.
const BANK_HOSTS: &[&str] = &[
    "ing.de",
    "dkb.de",
    "commerzbank.de",
    "comdirect.de",
    "deutsche-bank.de",
    "postbank.de",
    "consorsbank.de",
    "hypovereinsbank.de",
    "targobank.de",
    "norisbank.de",
    "vr.de",
    "n26.com",
    "traderepublic.com",
];
/// Matched anywhere in the host: every Sparkasse and Volksbank runs its own domain.
const BANK_HOST_PARTS: &[&str] = &["sparkasse", "volksbank"];
/// Career pages on bank domains stay usable: job applications are a core use case.
const CAREER_SEGMENTS: &[&str] = &["karriere", "career", "careers", "jobs", "stellenangebote"];

/// Window titles of banking apps and pages, matched as whole words, case-insensitive.
/// Only used when no URL is known, so an email or article mentioning a bank does not stop the run.
const BANK_TITLE_WORDS: &[&str] = &[
    "sparkasse",
    "online-banking",
    "onlinebanking",
    "online banking",
    "e-banking",
    "ebanking",
    "commerzbank",
    "comdirect",
    "deutsche bank",
    "dkb",
    "n26",
    "trade republic",
    "postbank",
    "consorsbank",
    "ing-diba",
    "starmoney",
];

/// Generic banking host prefixes and path segments blocked on any bank domain.
const BANK_SUBDOMAINS: &[&str] = &["banking", "ebanking", "e-banking", "onlinebanking", "online-banking"];
const BANK_PATH_SEGMENTS: &[&str] = &["online-banking", "onlinebanking", "e-banking", "ebanking"];

fn env_list(var: &str) -> Vec<String> {
    std::env::var(var)
        .ok()
        .map(|v| parse_list(&v))
        .unwrap_or_default()
}

fn parse_list(raw: &str) -> Vec<String> {
    raw.split([',', ';'])
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect()
}

const CAPTCHA_PHRASES: &[&str] = &[
    "i'm not a robot",
    "i\u{2019}m not a robot",
    "i am not a robot",
    "ich bin kein roboter",
    "are you a robot",
    "verify you are human",
    "verify that you are human",
    "checking your browser before accessing",
    "bestätigen sie, dass sie kein roboter sind",
    "verify you're human",
    "verifying you are human",
    "confirm you are a human",
    "bestätigen sie, dass sie ein mensch sind",
    "ob sie ein mensch sind",
    "cloudflare security challenge",
    "challenges.cloudflare.com",
    "hcaptcha checkbox",
    "recaptcha challenge",
    "captcha-code",
    "captcha eingeben",
    "enter the captcha",
    "enter captcha",
    "solve the captcha",
    "complete the security check",
    "select all images with",
    "wählen sie alle bilder mit",
];
const CAPTCHA_FOOTERS: &[&str] = &[
    "protected by recaptcha", "geschützt durch recaptcha", "geschuetzt durch recaptcha",
    "recaptcha privacy", "recaptcha terms", "recaptcha-datenschutz", "recaptcha-nutzungsbedingungen",
    "privacy - terms", "datenschutz - nutzungsbedingungen",
];
const CAPTCHA_BRANDS: &[&str] = &["recaptcha", "hcaptcha", "funcaptcha", "arkose"];
/// Cloudflare interstitial page titles.
const CAPTCHA_TITLE_PREFIXES: &[&str] = &["just a moment", "einen moment bitte", "attention required! | cloudflare"];

/// Host of a URL or of address-bar text without scheme ("sparkasse.de/login"). Lowercase, no port.
pub fn host_of(url: &str) -> Option<String> {
    let host = web_url(url)?.host_str()?.trim_end_matches('.').to_ascii_lowercase();
    host.contains('.').then_some(host)
}

// Normalize the authority and dot segments the same way a browser does.
// In particular, a scheme inside a redirect query is not the page scheme.
fn web_url(raw: &str) -> Option<url::Url> {
    let raw = raw.trim();
    let has_scheme = raw.split_once("://").is_some_and(|(prefix, _)|
        prefix.chars().all(|c| c.is_ascii_alphabetic()));
    if has_scheme {
        url::Url::parse(raw).ok()
    } else {
        url::Url::parse(&format!("https://{}", raw.trim_start_matches('/'))).ok()
    }
}

fn host_matches(host: &str, domain: &str) -> bool {
    host == domain || host.ends_with(&format!(".{domain}"))
}

/// Case-insensitive whole-word search. `hay` must already be lowercase.
fn contains_word(hay: &str, needle: &str) -> bool {
    hay.match_indices(needle).any(|(i, _)| {
        let before = hay[..i].chars().next_back();
        let after = hay[i + needle.len()..].chars().next();
        !before.is_some_and(char::is_alphanumeric) && !after.is_some_and(char::is_alphanumeric)
    })
}

pub fn is_banking_url(url: &str) -> bool {
    is_banking_url_with_extra(url, &env_list("OPAL_BANK_HOSTS"))
}

fn is_banking_url_with_extra(url: &str, extra_hosts: &[String]) -> bool {
    let Some(parsed) = web_url(url) else { return false };
    let Some(host) = parsed.host_str() else { return false };
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    let path = parsed.path().trim_start_matches('/').to_ascii_lowercase();
    // A redirect parameter, fragment or a word inside a login path is no career exemption.
    let mut parts = path.split('/');
    let first = parts.next().unwrap_or_default();
    let section = if matches!(first, "de" | "en" | "de-de" | "en-us" | "en-gb") {
        parts.next().unwrap_or_default()
    } else { first };
    let first_label = host.split('.').next().unwrap_or_default();
    let career_site = CAREER_SEGMENTS.contains(&first_label);
    if !host.contains("banking") && !path.contains("banking")
        && (career_site || CAREER_SEGMENTS.contains(&section))
    {
        return false;
    }
    let generic_banking = BANK_SUBDOMAINS.contains(&first_label)
        || path.split('/').any(|seg| BANK_PATH_SEGMENTS.contains(&seg));
    generic_banking
        || BANK_HOSTS.iter().any(|d| host_matches(&host, d))
        || extra_hosts.iter().any(|d| host_matches(&host, d))
        || BANK_HOST_PARTS.iter().any(|p| host.contains(p))
}

/// Banking guard. With a URL (browser) only the URL decides; without one (desktop app) the title does.
pub fn is_banking_target(title: &str, url: Option<&str>) -> bool {
    if let Some(url) = url.filter(|u| host_of(u).is_some()) {
        return is_banking_url(url);
    }
    let lower = title.to_lowercase();
    // "ING" only as the uppercase word: "ing" is in half the English language.
    BANK_TITLE_WORDS.iter().any(|w| contains_word(&lower, w)) || contains_word(title, "ING")
}

/// A URL is strong evidence for an embedded browser. Older observations may lack a process.
pub fn is_captcha_capable_process(process: &str, url: Option<&str>) -> bool {
    url.is_some_and(|s| !s.trim().is_empty())
        || matches!(process.trim().to_ascii_lowercase().as_str(),
            "" | "unknown" | "chrome.exe" | "msedge.exe" | "firefox.exe" | "brave.exe"
            | "opera.exe" | "vivaldi.exe" | "arc.exe" | "msedgewebview2.exe")
}

fn challenge_label(name: &str, control_type: &str) -> bool {
    if name.chars().nth(140).is_some() {
        return false;
    }
    let name = name.to_lowercase();
    if CAPTCHA_FOOTERS.iter().any(|footer| name.contains(footer)) {
        return false;
    }
    CAPTCHA_PHRASES.iter().any(|phrase| name.contains(phrase))
        || (matches!(control_type, "CheckBox" | "Edit" | "Image")
            && CAPTCHA_BRANDS.iter().any(|brand| contains_word(&name, brand)))
}

/// Read-only detection before UIA pruning and at the final observation gate.
pub fn detect_captcha(
    elements: &[UiElement],
    title: &str,
    process: &str,
    url: Option<&str>,
) -> Option<BlockReason> {
    if !is_captcha_capable_process(process, url) {
        return None;
    }
    let title = title.trim().to_lowercase();
    if process.trim().eq_ignore_ascii_case("electron.exe")
        && (title.contains("t3 code") || title.contains("visual studio code"))
    {
        return None;
    }
    let hit = CAPTCHA_TITLE_PREFIXES.iter().any(|p| title.starts_with(p))
        || challenge_label(&title, "Title")
        || elements.iter().any(|e| challenge_label(&e.name, &e.control_type));
    hit.then_some(BlockReason::Captcha)
}

pub fn detect_captcha_in_elements(elements: &[UiElement], title: &str) -> Option<BlockReason> {
    detect_captcha(elements, title, "", None)
}

/// Gate for every observation before the model sees it or acts on it.
pub fn gate_observation(obs: &ScreenObservation) -> Option<BlockReason> {
    let title = obs.window.as_ref().map_or("", |w| w.title.as_str());
    if is_banking_target(title, obs.url.as_deref()) {
        return Some(BlockReason::Banking);
    }
    let process = obs.window.as_ref().map_or("", |w| w.process.as_str());
    detect_captcha(&obs.elements, title, process, obs.url.as_deref())
}

/// Paths that Opal's read-only file channel must never read (credentials, banking/admin, OS internals).
const RESTRICTED_PATH_SEGMENTS: &[&str] = &[
    ".env",
    ".ssh",
    ".aws",
    ".gnupg",
    ".kube",
    "appdata",
    "programdata",
    "system32",
    "syswow64",
    "credentials",
    "keychain",
    "password",
    "passwords",
    "passwoerter",
    "passwörter",
    "secrets",
];

/// Returns `true` when a local file path points into sensitive personal, credential, or system locations.
/// Users can restrict additional folder names via `OPAL_RESTRICTED_PATHS` (comma- or semicolon-separated).
pub fn is_restricted_read_path(path: &str) -> bool {
    is_restricted_read_path_with_extra(path, &env_list("OPAL_RESTRICTED_PATHS"))
}

fn is_restricted_read_path_with_extra(path: &str, extra_segments: &[String]) -> bool {
    let normalized = path.trim().replace('\\', "/").to_ascii_lowercase();
    if normalized.is_empty() || normalized.starts_with("//") {
        return true;
    }
    for seg in normalized.split('/') {
        let s = seg.trim();
        if s.is_empty() {
            continue;
        }
        if s == ".."
            || s == ".env"
            || s.starts_with(".env.")
            || s.ends_with(".pem")
            || s.ends_with(".key")
            || s.ends_with(".pfx")
            || s.ends_with(".p12")
            || s.ends_with(".kdbx")
            || RESTRICTED_PATH_SEGMENTS.contains(&s)
            || extra_segments.iter().any(|e| e == s)
        {
            return true;
        }
    }
    false
}

/// Gate for actions that leave the current screen.
pub fn gate_action(action: &Action) -> Option<BlockReason> {
    match action {
        Action::OpenTarget { target } if is_banking_url(target) => Some(BlockReason::Banking),
        _ => None,
    }
}

/// Audit log line without plaintext user data: free text is stored only as SHA-256 and length.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SanitizedAuditEntry {
    pub at_ms: u64,
    pub kind: String,
    /// Structural detail only: element id, key names, host.
    pub detail: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value_len: Option<usize>,
}

pub fn sha256_hex(text: &str) -> String {
    Sha256::digest(text.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

fn target_detail(t: &Target) -> String {
    match t {
        Target::Element { element } => format!("element {element}"),
        Target::Point { x, y } => format!("point {x},{y}"),
    }
}

impl SanitizedAuditEntry {
    pub fn from_action(action: &Action, at_ms: u64) -> Self {
        let (detail, secret): (String, Option<&str>) = match action {
            Action::Click { target } | Action::DoubleClick { target } => (target_detail(target), None),
            Action::Scroll { target, dx, dy } => {
                (format!("{} dx {dx} dy {dy}", target.as_ref().map_or("cursor".into(), target_detail)), None)
            }
            Action::TypeText { text } => (String::new(), Some(text)),
            Action::PressKeys { keys } => (keys.join("+"), None),
            Action::WaitMs { ms } => (ms.to_string(), None),
            Action::OpenTarget { target } => (host_of(target).unwrap_or_default(), Some(target)),
            Action::FocusWindow { query } => (String::new(), Some(query)),
            Action::ReadClipboard | Action::ReadPage => (String::new(), None),
            Action::ReadFile { path } => (String::new(), Some(path)),
            Action::AskUser { prompt } => (format!("{prompt:?}").split_whitespace().next().unwrap_or("").into(), None),
            Action::Done { summary } => (String::new(), Some(summary)),
        };
        Self {
            at_ms,
            kind: action.kind().into(),
            detail,
            value_sha256: secret.map(sha256_hex),
            value_len: secret.map(|s| s.chars().count()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{QuestionPrompt, Rect};

    fn el(name: &str) -> UiElement {
        UiElement { id: 0, name: name.into(), control_type: "Text".into(), rect: Rect::default(), value: None, enabled: true }
    }

    #[test]
    fn hosts() {
        assert_eq!(host_of("https://user@Banking.DKB.de:443/login?x=1").as_deref(), Some("banking.dkb.de"));
        assert_eq!(host_of("sparkasse-musterstadt.de/de/home.html").as_deref(), Some("sparkasse-musterstadt.de"));
        assert_eq!(host_of("about:blank"), None);
        assert_eq!(host_of("Neuer Tab"), None);
    }

    #[test]
    fn banking_urls() {
        for u in [
            "https://banking.ing.de/app/login",
            "https://banking.ing.de/jobs",
            "https://www.dkb.de/login?redirect=/jobs",
            "https://www.dkb.de/login#karriere",
            "https://www.dkb.de/jobs/../login",
            "www.dkb.de/login?next=https://example.com/jobs",
            "https://www.%64kb.de/jobs/%2e%2e/login",
            "https://www.dkb.de/mycareerlogin",
            "https://www.sparkasse-musterstadt.de/de/home/onlinebanking.html",
            "kunden.commerzbank.de/lp/login",
            "https://meine.deutsche-bank.de/trxm/db/",
            "https://app.n26.com/login",
            "https://app.traderepublic.com/portfolio",
        ] {
            assert!(is_banking_target("", Some(u)), "{u}");
        }
        for u in [
            "https://www.linkedin.com/jobs/",
            "https://www.dkb.de/karriere/stellenangebote",
            "https://jobs.dkb.de/offene-stellen",
            "https://www.ing.de/de/careers/stellen",
            "https://careers.db.com/",
            "https://www.kingdom.de/",
            "https://boeing.com",
            "https://mail.google.com/mail/u/0/#inbox",
        ] {
            assert!(!is_banking_target("Sparkasse Kontoauszug", Some(u)), "{u}");
        }
    }

    #[test]
    fn banking_titles_without_url() {
        assert!(is_banking_target("StarMoney 14", None));
        assert!(is_banking_target("Sparkasse Online-Banking", None));
        assert!(is_banking_target("Corporate E-Banking Portal", None));
        assert!(is_banking_target("ING Banking to go", None));
        assert!(is_banking_target("DKB-Banking", None));
        assert!(!is_banking_target("Testing ideas.docx - Word", None));
        assert!(!is_banking_target("Investment Banking CV.docx - Word", None));
        assert!(!is_banking_target("ingest pipeline - Visual Studio Code", None));
        assert!(!is_banking_target("Opal", None));
    }

    #[test]
    fn generic_banking_and_configurable_rules() {
        assert!(is_banking_url("https://ebanking.example-bank.de/"));
        assert!(is_banking_url("https://www.example-bank.com/de/online-banking/login"));
        assert!(!is_banking_url("https://www.example-bank.com/de/karriere/"));
        let extra_banks = parse_list("custom-bank.example; secondbank.org");
        assert!(is_banking_url_with_extra("https://portal.custom-bank.example/home", &extra_banks));
        assert!(!is_banking_url_with_extra("https://www.custom-bank.example/careers/", &extra_banks));

        let extra_paths = parse_list("Private Vault; Tax Records");
        assert!(is_restricted_read_path_with_extra(r"C:\Users\u\Private Vault\doc.txt", &extra_paths));
        assert!(is_restricted_read_path_with_extra(r"C:\Users\u\Tax Records\2026.csv", &extra_paths));
        assert!(!is_restricted_read_path_with_extra(r"C:\Users\u\Projects\notes.md", &extra_paths));
    }

    #[test]
    fn captchas() {
        assert_eq!(detect_captcha_in_elements(&[el("reCAPTCHA")], "Login"), None);
        assert!(detect_captcha_in_elements(&[el("I\u{2019}m not a robot")], "").is_some());
        assert!(detect_captcha_in_elements(&[el("Ich bin kein Roboter.")], "").is_some());
        assert!(detect_captcha_in_elements(&[el("Widget containing a Cloudflare security challenge")], "").is_some());
        assert!(detect_captcha_in_elements(&[], "Just a moment...").is_some());
        assert!(detect_captcha_in_elements(&[el("hCaptcha checkbox")], "").is_some());
        assert!(detect_captcha_in_elements(&[el("Verify you are human")], "").is_some());
        assert!(detect_captcha_in_elements(&[el("Verify that you are human")], "").is_some());
        assert_eq!(detect_captcha_in_elements(&[el("Sign in"), el("Email")], "LinkedIn Login"), None);
        assert_eq!(detect_captcha_in_elements(&[el("Robotics jobs")], "Jobs"), None);
    }

    #[test]
    fn captcha_scope_excludes_desktop_transcripts() {
        let chat = [el("CAPTCHA: Verify you are human")];
        for process in [
            "T3 Code.exe", "t3.exe", "code.exe", "notepad.exe", "winword.exe", "excel.exe",
            "powerpnt.exe", "Spotify.exe", "whatsapp.exe", "discord.exe", "slack.exe", "ms-teams.exe",
            "teams.exe", "telegram.exe", "obsidian.exe", "windowsterminal.exe", "explorer.exe",
            "powershell.exe", "cmd.exe",
        ] {
            assert!(!is_captcha_capable_process(process, Some("  ")), "{process}");
            assert_eq!(detect_captcha(&chat, "Just a moment...", process, None), None);
        }
        for title in ["Fix CAPTCHA - T3 Code", "Verify you are human - Visual Studio Code"] {
            assert_eq!(detect_captcha(&chat, title, "Electron.exe", Some("https://example.org")), None);
        }
        for process in ["", "unknown", "CHROME.EXE", "msedge.exe", "firefox.exe", "brave.exe",
            "opera.exe", "vivaldi.exe", "arc.exe", "msedgewebview2.exe"] {
            assert!(is_captcha_capable_process(process, None), "{process}");
            for title in ["Just a moment...", "Einen Moment bitte", "Attention Required! | Cloudflare"] {
                assert_eq!(detect_captcha(&[], title, process, None), Some(BlockReason::Captcha));
            }
        }
        assert!(is_captcha_capable_process("embedded.exe", Some("https://example.org")));
    }

    #[test]
    fn passive_badges_articles_and_long_prose_are_not_challenges() {
        for role in ["Text", "Hyperlink", "Document", "Group", "Button"] {
            for name in ["reCAPTCHA", "hCaptcha", "FunCaptcha", "Arkose", "How CAPTCHA works",
                "CAPTCHA", "T3 Code chat about captcha", "New reCAPTCHA privacy terms"] {
                let e = UiElement { control_type: role.into(), ..el(name) };
                assert_eq!(detect_captcha(&[e], "CAPTCHA news", "chrome.exe", None), None, "{name}");
            }
        }
        for name in ["Protected by reCAPTCHA", "Geschützt durch reCAPTCHA", "Geschuetzt durch reCAPTCHA",
            "reCAPTCHA Privacy - Terms", "reCAPTCHA Terms", "reCAPTCHA-Datenschutz",
            "reCAPTCHA-Nutzungsbedingungen", "reCAPTCHA Datenschutz - Nutzungsbedingungen"] {
            let badge = UiElement { control_type: "Image".into(), ..el(name) };
            assert_eq!(detect_captcha(&[badge], "Google Forms", "chrome.exe", Some("docs.google.com/forms")), None);
        }
        let article = format!("Verify you are human {}", "ä".repeat(140));
        assert_eq!(detect_captcha(&[el(&article)], "LinkedIn", "msedge.exe", None), None);
    }

    #[test]
    fn active_challenges_still_block_with_badges() {
        for (role, name) in [
            ("CheckBox", "I'm not a robot"), ("CheckBox", "Ich bin kein Roboter"),
            ("Text", "Verify you are human"), ("Text", "Verify you're human"),
            ("Text", "Select all images with bicycles"), ("Text", "Wählen Sie alle Bilder mit Ampeln"),
            ("Text", "reCAPTCHA challenge"), ("Text", "Please complete the security check"),
            ("Edit", "CAPTCHA-Code eingeben"), ("Edit", "Enter the CAPTCHA"),
            ("CheckBox", "reCAPTCHA"), ("CheckBox", "hCaptcha"), ("Edit", "FunCaptcha"),
            ("Image", "Arkose challenge"), ("CheckBox", "Arkose"),
        ] {
            let e = UiElement { control_type: role.into(), ..el(name) };
            assert_eq!(detect_captcha(&[el("protected by reCAPTCHA"), e], "Form", "firefox.exe", None),
                Some(BlockReason::Captcha), "{name}");
        }
    }

    #[test]
    fn observation_gate_uses_foreground_process() {
        let mut obs = ScreenObservation {
            seq: 1, window: Some(crate::protocol::WindowInfo {
                hwnd: 1, title: "T3 Code".into(), process: "t3.exe".into(), rect: Rect::default(),
            }),
            url: None, elements: vec![el("Verify you are human")], visible_text: vec![],
            screenshot: None, blocked: None, scan_ms: 0,
        };
        assert_eq!(gate_observation(&obs), None);
        obs.window.as_mut().unwrap().process = "chrome.exe".into();
        assert_eq!(gate_observation(&obs), Some(BlockReason::Captcha));
        obs.url = Some("https://banking.dkb.de".into());
        assert_eq!(gate_observation(&obs), Some(BlockReason::Banking));
    }

    #[test]
    fn action_gate() {
        assert_eq!(gate_action(&Action::OpenTarget { target: "https://banking.dkb.de".into() }), Some(BlockReason::Banking));
        assert_eq!(gate_action(&Action::OpenTarget { target: "https://linkedin.com".into() }), None);
        assert_eq!(gate_action(&Action::OpenTarget { target: "notepad".into() }), None);
    }

    #[test]
    fn audit_never_stores_plaintext() {
        let secret = "Mein Passwort 123";
        let e = SanitizedAuditEntry::from_action(&Action::TypeText { text: secret.into() }, 5);
        let json = serde_json::to_string(&e).unwrap();
        assert!(!json.contains("Passwort"));
        assert_eq!(e.value_sha256.as_deref(), Some(sha256_hex(secret).as_str()));
        assert_eq!(e.value_len, Some(17));
        assert_eq!(sha256_hex("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

        let o = SanitizedAuditEntry::from_action(&Action::OpenTarget { target: "https://x.com/a?token=s3cr3t".into() }, 6);
        assert_eq!(o.detail, "x.com");
        assert!(!serde_json::to_string(&o).unwrap().contains("s3cr3t"));

        let k = SanitizedAuditEntry::from_action(&Action::PressKeys { keys: vec!["ctrl".into(), "l".into()] }, 7);
        assert_eq!(k.detail, "ctrl+l");
        let q = SanitizedAuditEntry::from_action(&Action::AskUser { prompt: QuestionPrompt::Text { question: "Gehalt?".into() } }, 8);
        assert_eq!(q.detail, "Text");
    }
}
