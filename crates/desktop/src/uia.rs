//! Request the filtered UI Automation subtree once, then read only cached properties.

use std::collections::HashSet;
use std::time::Instant;

use anyhow::Context;
use opal_core::{BlockReason, MAX_SNIPPET_CHARS, MAX_VISIBLE_CHARS, MAX_VISIBLE_SNIPPETS, Rect, UiElement, safety};
use windows::Win32::Foundation::{HWND, RPC_E_CHANGED_MODE};
use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoUninitialize};
use windows::Win32::System::Variant::VARIANT;
use windows::Win32::UI::Accessibility::*;
use windows::core::{BSTR, Interface};

/// Control types an agent can act on. Document is included: it is where you type in Chrome and Word.
const INTERACTIVE: &[(UIA_CONTROLTYPE_ID, &str)] = &[
    (UIA_ButtonControlTypeId, "Button"),
    (UIA_EditControlTypeId, "Edit"),
    (UIA_HyperlinkControlTypeId, "Hyperlink"),
    (UIA_CheckBoxControlTypeId, "CheckBox"),
    (UIA_RadioButtonControlTypeId, "RadioButton"),
    (UIA_ComboBoxControlTypeId, "ComboBox"),
    (UIA_ListItemControlTypeId, "ListItem"),
    (UIA_MenuItemControlTypeId, "MenuItem"),
    (UIA_TabItemControlTypeId, "TabItem"),
    (UIA_TreeItemControlTypeId, "TreeItem"),
    (UIA_SplitButtonControlTypeId, "SplitButton"),
    (UIA_SliderControlTypeId, "Slider"),
    (UIA_DataItemControlTypeId, "DataItem"),
    (UIA_DocumentControlTypeId, "Document"),
];
const MAX_VALUE_CHARS: usize = 200;

pub(crate) fn is_browser_process(process: &str) -> bool {
    matches!(process.to_ascii_lowercase().as_str(),
        "chrome.exe" | "msedge.exe" | "brave.exe" | "firefox.exe" | "vivaldi.exe" | "opera.exe" | "arc.exe")
}

#[derive(Debug, Clone, Copy)]
pub struct ScanOptions {
    /// Elements returned to the model; the captcha check still sees all of them.
    pub max_elements: usize,
    /// UIA transaction timeout per cross-process call.
    pub timeout_ms: u32,
}

impl Default for ScanOptions {
    fn default() -> Self {
        Self { max_elements: 250, timeout_ms: 1500 }
    }
}

#[derive(Debug, Clone, Default)]
pub struct UiaScan {
    pub elements: Vec<UiElement>,
    pub visible_text: Vec<String>,
    pub captcha: Option<BlockReason>,
    pub url: Option<String>,
    /// Elements UIA returned before pruning.
    pub scanned: usize,
    pub elapsed_ms: u32,
}

struct ComApartment;

impl Drop for ComApartment {
    fn drop(&mut self) {
        unsafe { CoUninitialize() };
    }
}

/// Owns COM objects: create and use it on one thread (it is `!Send`).
pub struct UiaScanner {
    pub(crate) automation: IUIAutomation,
    cache: IUIAutomationCacheRequest,
    condition: IUIAutomationCondition,
    subtree: IUIAutomationCacheRequest,
    /// Same control types with off-screen nodes included: the whole page for `scan_full_page_text`.
    page: IUIAutomationCacheRequest,
    pub options: ScanOptions,
    // Last field so COM interfaces release before apartment teardown.
    _apartment: Option<ComApartment>,
}

impl UiaScanner {
    pub fn new(options: ScanOptions) -> anyhow::Result<Self> {
        crate::ensure_dpi_awareness();
        unsafe {
            let hr = CoInitializeEx(None, COINIT_MULTITHREADED);
            // An STA thread (Tauri main thread) still works; MTA is preferred for UIA clients.
            if hr.is_err() && hr != RPC_E_CHANGED_MODE {
                hr.ok().context("CoInitializeEx")?;
            }
            let apartment = hr.is_ok().then(|| ComApartment);
            let automation: IUIAutomation =
                CoCreateInstance(&CUIAutomation8, None, CLSCTX_INPROC_SERVER).context("CUIAutomation8")?;
            if let Ok(a2) = automation.cast::<IUIAutomation2>() {
                a2.SetTransactionTimeout(options.timeout_ms)?;
                a2.SetConnectionTimeout(options.timeout_ms)?;
            }

            let cache = automation.CreateCacheRequest()?;
            for p in [
                UIA_NamePropertyId,
                UIA_ControlTypePropertyId,
                UIA_BoundingRectanglePropertyId,
                UIA_IsEnabledPropertyId,
                UIA_IsPasswordPropertyId,
                UIA_ValueValuePropertyId,
            ] {
                cache.AddProperty(p)?;
            }
            // Cache only, no live references: cheaper and nothing to release cross-process.
            cache.SetAutomationElementMode(AutomationElementMode_None)?;

            // Challenge instructions are often static text, not interactive controls.
            let types = INTERACTIVE
                .iter().chain([(UIA_TextControlTypeId, "Text"), (UIA_ImageControlTypeId, "Image")].iter())
                .map(|(id, _)| automation.CreatePropertyCondition(UIA_ControlTypePropertyId, &VARIANT::from(id.0)).map(Some))
                .collect::<windows::core::Result<Vec<_>>>()?;
            let any_type = automation.CreateOrConditionFromNativeArray(&types)?;
            let on_screen = automation.CreatePropertyCondition(UIA_IsOffscreenPropertyId, &VARIANT::from(false))?;
            let condition = automation.CreateAndCondition(&any_type, &on_screen)?;

            let subtree = cache.Clone()?;
            subtree.SetTreeScope(TreeScope_Subtree)?;
            // A single visibility predicate is cheaper than testing every control type across
            // the process boundary. Filter cached types locally, including static challenge text.
            subtree.SetTreeFilter(&on_screen)?;
            let page = cache.Clone()?;
            page.SetTreeScope(TreeScope_Subtree)?;
            page.SetTreeFilter(&any_type)?;
            Ok(Self { automation, cache, condition, subtree, page, options, _apartment: apartment })
        }
    }

    /// Scan one top-level window (usually the foreground one).
    pub fn scan(&self, hwnd: HWND) -> anyhow::Result<UiaScan> {
        self.scan_with(hwnd, &self.subtree).map(|(scan, _)| scan)
    }

    /// The on-screen subtree request with live element references, for pattern calls after the scan.
    pub(crate) fn live_subtree(&self) -> anyhow::Result<IUIAutomationCacheRequest> {
        unsafe {
            let live = self.subtree.Clone()?;
            live.SetAutomationElementMode(AutomationElementMode_Full)?;
            Ok(live)
        }
    }

    /// Like `scan`, with `request` for the window and the UIA element behind each returned `UiElement`.
    pub(crate) fn scan_with(&self, hwnd: HWND, request: &IUIAutomationCacheRequest) -> anyhow::Result<(UiaScan, Vec<IUIAutomationElement>)> {
        let started = Instant::now();
        let process = crate::windows_mgr::process_name(hwnd);
        let is_browser = is_browser_process(&process);
        let mut all = Vec::new();
        let mut url = None;
        let mut visit = |el: &IUIAutomationElement| {
            let Some(item) = read_cached(el) else { return };
            if is_browser && url.is_none() && is_address_bar(&item) {
                url = item.value.clone();
            }
            all.push((item, el.clone()));
        };

        unsafe {
            if hwnd == windows::Win32::UI::WindowsAndMessaging::GetDesktopWindow() {
                // Avoid materializing a nested tree for every process on the desktop.
                let root = self.automation.ElementFromHandle(hwnd).context("ElementFromHandle")?;
                let found = root.FindAllBuildCache(TreeScope_Subtree, &self.condition, &self.cache).context("FindAllBuildCache")?;
                for i in 0..found.Length()? {
                    visit(&found.GetElement(i)?);
                }
            } else {
                let root = self.automation.ElementFromHandleBuildCache(hwnd, request).context("ElementFromHandleBuildCache")?;
                let mut stack = vec![root];
                while let Some(el) = stack.pop() {
                    visit(&el);
                    let children = match el.GetCachedChildren() {
                        Ok(children) => children,
                        // UIA returns S_OK with a null array for a leaf.
                        Err(e) if e.code().is_ok() => continue,
                        Err(e) => return Err(e.into()),
                    };
                    for i in (0..children.Length()?).rev() {
                        stack.push(children.GetElement(i)?);
                    }
                }
            }
        }
        let count = all.len();
        let (all, refs): (Vec<UiElement>, Vec<_>) = all.into_iter().unzip();
        let captcha = safety::detect_captcha(&all, &crate::windows_mgr::title(hwnd), &process, url.as_deref());
        let visible_text = collect_visible_text(&all);
        let (mut elements, refs): (Vec<UiElement>, Vec<_>) =
            all.into_iter().zip(refs).filter(|(e, _)| actionable(e)).take(self.options.max_elements).unzip();
        for (i, e) in elements.iter_mut().enumerate() {
            e.id = i as u32;
        }
        let scan = UiaScan { elements, visible_text, captcha, url, scanned: count, elapsed_ms: started.elapsed().as_millis() as u32 };
        Ok((scan, refs))
    }

    /// Text and form fields of the whole window, scrolled-away parts included.
    /// Refuses online banking and captcha pages instead of returning their text.
    pub fn scan_full_page_text(&self, hwnd: HWND) -> anyhow::Result<String> {
        if hwnd == unsafe { windows::Win32::UI::WindowsAndMessaging::GetDesktopWindow() } {
            anyhow::bail!("no page in the foreground");
        }
        let mut all = Vec::new();
        unsafe {
            let root = self.automation.ElementFromHandleBuildCache(hwnd, &self.page).context("ElementFromHandleBuildCache")?;
            let mut stack = vec![root];
            let mut visited = 0;
            while let Some(el) = stack.pop() {
                visited += 1;
                if visited > MAX_PAGE_NODES {
                    break;
                }
                if let Some(item) = read_cached(&el) {
                    all.push(item);
                }
                let children = match el.GetCachedChildren() {
                    Ok(children) => children,
                    Err(e) if e.code().is_ok() => continue,
                    Err(e) => return Err(e.into()),
                };
                for i in (0..children.Length()?).rev() {
                    stack.push(children.GetElement(i)?);
                }
            }
        }
        let process = crate::windows_mgr::process_name(hwnd);
        let title = crate::windows_mgr::title(hwnd);
        let url = is_browser_process(&process)
            .then(|| all.iter().find(|e| is_address_bar(e)).and_then(|e| e.value.clone()))
            .flatten();
        if safety::is_banking_target(&title, url.as_deref()) {
            anyhow::bail!("reading blocked: online banking");
        }
        if safety::detect_captcha(&all, &title, &process, url.as_deref()).is_some() {
            anyhow::bail!("reading blocked: captcha");
        }
        Ok(format_page(&all))
    }
}

/// Huge Electron trees stay fast; the 12k char cap is reached long before on normal pages.
const MAX_PAGE_NODES: usize = 2_500;
const MAX_PAGE_CHARS: usize = 12_000;
const PAGE_CONTROLS: &[&str] =
    &["Edit", "CheckBox", "RadioButton", "ComboBox", "Button", "Hyperlink", "ListItem", "TabItem", "Document"];

fn is_address_bar(item: &UiElement) -> bool {
    let n = item.name.to_lowercase();
    item.control_type == "Edit" && (n.contains("address") || n.contains("adress") || n.contains("url"))
}

/// One line per text snippet or form control, deduplicated, in tree order.
fn format_page(all: &[UiElement]) -> String {
    let labels: HashSet<_> = all.iter().filter(|e| e.control_type != "Text").map(|e| e.name.trim()).collect();
    let mut seen = HashSet::new();
    let mut lines = Vec::new();
    for el in all {
        let name = el.name.trim();
        let line = if el.control_type == "Text" {
            if name.is_empty() || labels.contains(name) {
                continue;
            }
            name.to_string()
        } else if PAGE_CONTROLS.contains(&el.control_type.as_str()) {
            // read_cached never fills a password field's value.
            match el.value.as_deref().map(str::trim).filter(|v| !v.is_empty()) {
                Some(v) => format!("[{}] {name} = {v:?}", el.control_type),
                None if !name.is_empty() => format!("[{}] {name}", el.control_type),
                None => continue,
            }
        } else {
            continue;
        };
        if seen.insert(line.clone()) {
            lines.push(line);
        }
    }
    crate::read_channel::cap_chars(lines.join("\n"), MAX_PAGE_CHARS)
}

fn actionable(el: &UiElement) -> bool {
    !matches!(el.control_type.as_str(), "Text" | "Image") && !el.rect.is_empty()
}

/// The UIA tree filter already excludes offscreen nodes. Preserve reading order.
fn collect_visible_text(all: &[UiElement]) -> Vec<String> {
    let labels: HashSet<_> = all.iter().filter(|el| actionable(el)).map(|el| el.name.trim()).collect();
    let mut snippets = Vec::new();
    let mut remaining = MAX_VISIBLE_CHARS;
    for el in all.iter().filter(|el| el.control_type == "Text") {
        let name = el.name.trim();
        if name.is_empty() || labels.contains(name) {
            continue;
        }
        let mut snippet: String = name.chars().take(MAX_SNIPPET_CHARS).collect();
        if !snippets.contains(&snippet) {
            if let Some((end, _)) = snippet.char_indices().nth(remaining) {
                snippet.truncate(end);
            }
            remaining -= snippet.chars().count();
            snippets.push(snippet);
            if remaining == 0 || snippets.len() == MAX_VISIBLE_SNIPPETS {
                break;
            }
        }
    }
    snippets
}

fn read_cached(el: &IUIAutomationElement) -> Option<UiElement> {
    unsafe {
        let ct = el.CachedControlType().ok()?;
        if ct == UIA_TextControlTypeId || ct == UIA_ImageControlTypeId {
            // Static text and challenge images need only their accessible names.
            return Some(UiElement {
                id: 0,
                name: el.CachedName().map(|b| b.to_string()).unwrap_or_default(),
                control_type: if ct == UIA_TextControlTypeId { "Text" } else { "Image" }.into(),
                rect: Rect::default(),
                value: None,
                enabled: false,
            });
        }
        let control_type = INTERACTIVE.iter().find(|(id, _)| *id == ct)?.1;
        let r = el.CachedBoundingRectangle().unwrap_or_default();
        let password = el.CachedIsPassword().map(|v| v.as_bool()).unwrap_or(true);
        // Never hand a password field's content to a model.
        let value = if password {
            None
        } else {
            el.GetCachedPropertyValue(UIA_ValueValuePropertyId)
                .ok()
                .and_then(|v| BSTR::try_from(&v).ok())
                .filter(|b| !b.is_empty())
                .map(|b| char::decode_utf16(b.iter().copied()).take(MAX_VALUE_CHARS)
                    .map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER)).collect())
        };
        Some(UiElement {
            id: 0,
            name: el.CachedName().map(|b| b.to_string()).unwrap_or_default(),
            control_type: control_type.into(),
            rect: Rect { left: r.left, top: r.top, right: r.right, bottom: r.bottom },
            value,
            enabled: el.CachedIsEnabled().map(|b| b.as_bool()).unwrap_or(false),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(name: &str) -> UiElement {
        UiElement {
            id: 0, name: name.into(), control_type: "Text".into(), rect: Rect::default(),
            value: None, enabled: false,
        }
    }

    #[test]
    fn visible_text_preserves_order_without_controls_or_duplicates() {
        let all = [
            text("  City? "), text(" "), text("Next"), text("City?"), text("Köln"),
            UiElement { control_type: "Image".into(), ..text("Photo") },
            UiElement {
                control_type: "Button".into(), value: Some("hidden".into()),
                rect: Rect { right: 40, bottom: 20, ..Rect::default() }, ..text("Next")
            },
        ];
        assert_eq!(collect_visible_text(&all), ["City?", "Köln"]);
        assert_eq!(all.iter().filter(|e| actionable(e)).count(), 1);
    }

    #[test]
    fn full_page_lists_text_and_form_fields_once() {
        let control = |ct: &str, name: &str, value: Option<&str>| UiElement {
            control_type: ct.into(), value: value.map(Into::into), ..text(name)
        };
        let all = [
            text(" Contact form "), text("Contact form"), text("Name"),
            control("Edit", "Name", Some("Max")),
            control("Edit", "Password", None),
            control("RadioButton", "Option A", None),
            control("Image", "Logo", None),
            control("MenuItem", "File", None),
            control("Button", "", None),
        ];
        assert_eq!(format_page(&all), "Contact form\n[Edit] Name = \"Max\"\n[Edit] Password\n[RadioButton] Option A");
        let long: Vec<_> = (0..2000).map(|i| text(&format!("line {i}"))).collect();
        assert!(format_page(&long).ends_with("\n... truncated"));
    }

    #[test]
    fn visible_text_caps_lines_and_unicode_characters() {
        let short: Vec<_> = (0..60).map(|i| text(&i.to_string())).collect();
        assert_eq!(collect_visible_text(&short).len(), 50);
        let long: Vec<_> = (0..20).map(|i| text(&format!("{i}{}", "ä".repeat(220)))).collect();
        let lines = collect_visible_text(&long);
        assert_eq!(lines[0].chars().count(), 180);
        assert_eq!(lines.iter().map(|s| s.chars().count()).sum::<usize>(), 2400);
    }
}
