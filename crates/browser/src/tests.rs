use super::*;
use actions::{key_event, point};

#[test]
fn gates() {
    assert!(check_url("https://www.sparkasse.de/onlinebanking").is_err());
    assert!(check_url("https://example.org").is_ok());
    assert!(check_url("--user-data-dir=x").is_err());
    assert!(challenge("https://challenges.cloudflare.com/foo"));
    for k in ["c", "X", "v"] {
        assert!(key_event(&["Ctrl".into(), k.into()]).is_err())
    }
    assert_eq!(
        key_event(&["ctrl".into(), "a".into()]).unwrap()["modifiers"],
        2
    );
}

#[test]
fn roles_and_pixels() {
    assert_eq!(control("textbox"), Some("Edit"));
    assert_eq!(control("link"), Some("Hyperlink"));
    let obs = ScreenObservation {
        seq: 1,
        window: None,
        url: None,
        screenshot: None,
        blocked: None,
        scan_ms: 0,
        visible_text: vec![],
        elements: vec![UiElement {
            id: 5,
            name: String::new(),
            control_type: "Button".into(),
            value: None,
            enabled: true,
            rect: Rect {
                left: 10,
                top: 15,
                right: 40,
                bottom: 25,
            },
        }],
    };
    assert_eq!(
        point(&obs, Target::Element { element: 5 }).unwrap(),
        (25, 20)
    );
    assert_eq!(
        point(&obs, Target::Point { x: 1279, y: 799 }).unwrap(),
        (1279, 799)
    );
    assert!(point(&obs, Target::Point { x: 1280, y: 799 }).is_err());
}

#[tokio::test]
#[ignore = "launches isolated headless Chrome"]
async fn live_form() -> Result<()> {
    let profile = std::env::temp_dir().join(format!(
        "opal-browser-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    std::fs::create_dir(&profile)?;
    let b = AgentBrowser {
        profile: Some(profile.clone()),
        ..Default::default()
    };
    let start = Instant::now();
    let tab=b.open("data:text/html,<title>Form</title><input placeholder=Name><input type=password value=secret><button>OK</button><div id=host></div><script>host.attachShadow({mode:'open'}).innerHTML='<button>Shadow</button>'</script><iframe srcdoc='<button>Frame</button>'></iframe>").await?;
    eprintln!("open {:?}", start.elapsed());
    let start = Instant::now();
    let o = b.observe(&tab, false).await?;
    eprintln!("observe {:?}", start.elapsed());
    assert!(!serde_json::to_string(&o)?.contains("secret"));
    let input = o
        .elements
        .iter()
        .find(|e| e.name == "Name")
        .context("missing input")?;
    assert!(
        o.elements
            .iter()
            .any(|e| e.name.contains("[password]") && e.value.is_none())
    );
    let batch = ActionBatch {
        observation_seq: o.seq,
        actions: vec![
            Action::Click {
                target: Target::Element { element: input.id },
            },
            Action::TypeText {
                text: "Hallo München".into(),
            },
            Action::ReadPage,
        ],
        observe_after: true,
        memory: None,
        plan: None,
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let start = Instant::now();
    let r = b.execute(&tab, &batch, cancel.clone()).await;
    eprintln!("click + type + read + observe {:?}", start.elapsed());
    assert_eq!(r.status, BatchStatus::Completed, "{:?}", r.error);
    let output = r.read_output.unwrap();
    assert!(output.contains("Hallo München") && !output.contains("secret"));
    let fresh = r.observation.unwrap();
    for name in ["Shadow", "Frame"] {
        assert!(fresh.elements.iter().any(|e| e.name == name), "{name}")
    }
    assert_eq!(
        b.execute(&tab, &batch, cancel.clone())
            .await
            .error
            .as_deref(),
        Some("stale observation")
    );
    let wait = ActionBatch {
        observation_seq: fresh.seq,
        actions: vec![Action::WaitMs { ms: 5000 }],
        ..batch
    };
    let (r, _) = tokio::join!(b.execute(&tab, &wait, cancel.clone()), async {
        tokio::time::sleep(std::time::Duration::from_millis(40)).await;
        cancel.store(true, Ordering::Release)
    });
    assert_eq!(r.status, BatchStatus::Interrupted);
    let shot = b.screenshot(&tab).await?;
    assert!(shot.base64.starts_with("/9j/"));
    b.shutdown().await;
    tokio::time::sleep(std::time::Duration::from_millis(250)).await;
    std::fs::remove_dir_all(profile)?;
    Ok(())
}
