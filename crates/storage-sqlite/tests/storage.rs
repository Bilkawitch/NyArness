use core_ipc::{LoadConfig, SamplingParams, TensorOverride};
use storage_sqlite::{
    CalibrationQuery, ModelPreset, NewMemoryCalibration, NewMessage, Role, Storage, now_unix,
};

fn text_of(hit: &storage_sqlite::SearchHit) -> &str {
    &hit.message.content
}

#[test]
fn file_database_persists_and_creates_parent_directories() {
    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("nested").join("state").join("nyarness.db");
    let now = 1_700_000_000;

    {
        let storage = Storage::open(&db_path).unwrap();
        let conv = storage
            .create_conversation("First chat", "You are terse.", now)
            .unwrap();
        assert_eq!(conv.title, "First chat");
        assert_eq!(conv.system_prompt, "You are terse.");
        assert_eq!(conv.created_at, now);
        assert_eq!(conv.updated_at, now);

        let msg = NewMessage::new(conv.id, None, Role::User, "persisted memory map question");
        let saved = storage.add_message(&msg).unwrap();
        assert_eq!(saved.role, Role::User);
        assert_eq!(saved.conversation_id, conv.id);
        assert_eq!(saved.parent_id, None);

        // updated_at was bumped by add_message using the real current time.
        let reloaded = storage.get_conversation(conv.id).unwrap().unwrap();
        assert!(reloaded.updated_at >= now);
        assert_eq!(storage.list_conversations().unwrap().len(), 1);
    }

    assert!(db_path.exists());
    {
        let storage = Storage::open(&db_path).unwrap();
        let conversations = storage.list_conversations().unwrap();
        assert_eq!(conversations.len(), 1);
        let conv_id = conversations[0].id;
        let messages = storage.list_messages(conv_id).unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].content, "persisted memory map question");

        let hits = storage.search_messages("persisted", 10).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].message.conversation_id, conv_id);

        assert!(
            storage
                .rename_conversation(conv_id, "Renamed", now + 10)
                .unwrap()
        );
        assert!(
            storage
                .set_system_prompt(conv_id, "Be exact.", now + 11)
                .unwrap()
        );
        let conv = storage.get_conversation(conv_id).unwrap().unwrap();
        assert_eq!(conv.title, "Renamed");
        assert_eq!(conv.system_prompt, "Be exact.");
        assert_eq!(conv.updated_at, now + 11);

        assert!(storage.delete_conversation(conv_id).unwrap());
        assert!(storage.get_conversation(conv_id).unwrap().is_none());
        assert!(storage.search_messages("persisted", 10).unwrap().is_empty());
        assert!(!storage.delete_conversation(conv_id).unwrap());
        assert!(!storage.rename_conversation(conv_id, "Nope", now).unwrap());
        assert!(!storage.set_system_prompt(conv_id, "Nope", now).unwrap());
    }
}

#[test]
fn branches_share_parents_and_message_path_walks_root_to_leaf() {
    let storage = Storage::open_in_memory().unwrap();
    let conv = storage.create_conversation("Tree", "", 100).unwrap();
    let other = storage.create_conversation("Other", "", 100).unwrap();

    let mut root_in = NewMessage::new(conv.id, None, Role::User, "Explain Rust ownership");
    root_in.created_at = 100;
    let root = storage.add_message(&root_in).unwrap();

    let mut a1_in = NewMessage::new(conv.id, Some(root.id), Role::Assistant, "Answer one");
    a1_in.created_at = 101;
    let a1 = storage.add_message(&a1_in).unwrap();

    let mut a2_in = NewMessage::new(conv.id, Some(root.id), Role::Assistant, "Answer two");
    a2_in.created_at = 102;
    a2_in = a2_in.with_stats("mock-model", 12, 34, 56.5);
    let a2 = storage.add_message(&a2_in).unwrap();
    assert_eq!(a2.model_name.as_deref(), Some("mock-model"));
    assert_eq!(a2.prompt_tokens, Some(12));
    assert_eq!(a2.eval_tokens, Some(34));
    assert_eq!(a2.eval_tps, Some(56.5));

    let mut follow_in = NewMessage::new(conv.id, Some(a2.id), Role::User, "And lifetimes?");
    follow_in.created_at = 103;
    let follow = storage.add_message(&follow_in).unwrap();

    // Regeneration created a sibling under the same parent; both branches survive.
    let branches = storage.children_of(conv.id, Some(root.id)).unwrap();
    assert_eq!(
        branches.iter().map(|m| m.id).collect::<Vec<_>>(),
        vec![a1.id, a2.id]
    );
    assert_eq!(
        storage
            .children_of(conv.id, None)
            .unwrap()
            .iter()
            .map(|m| m.id)
            .collect::<Vec<_>>(),
        vec![root.id]
    );
    assert!(storage.children_of(other.id, None).unwrap().is_empty());

    let path_a1 = storage.message_path(a1.id).unwrap();
    assert_eq!(
        path_a1.iter().map(|m| m.id).collect::<Vec<_>>(),
        vec![root.id, a1.id]
    );
    let path_follow = storage.message_path(follow.id).unwrap();
    assert_eq!(
        path_follow.iter().map(|m| m.id).collect::<Vec<_>>(),
        vec![root.id, a2.id, follow.id]
    );
    assert!(storage.message_path(999_999).unwrap().is_empty());

    // Conversation updated_at tracks the newest inserted message.
    assert_eq!(
        storage
            .get_conversation(conv.id)
            .unwrap()
            .unwrap()
            .updated_at,
        103
    );

    // Parents must exist and belong to the same conversation.
    let cross = NewMessage::new(other.id, Some(root.id), Role::User, "cross-conversation");
    let err = storage.add_message(&cross).unwrap_err().to_string();
    assert!(
        err.contains("another conversation"),
        "unexpected error: {err}"
    );
    let missing = NewMessage::new(other.id, Some(999_999), Role::User, "missing parent");
    let err = storage.add_message(&missing).unwrap_err().to_string();
    assert!(err.contains("does not exist"), "unexpected error: {err}");
    assert!(storage.list_messages(other.id).unwrap().is_empty());

    // Deleting a branch node removes descendants, leaving sibling branches intact.
    assert!(storage.delete_message(a2.id).unwrap());
    assert!(storage.get_message(a2.id).unwrap().is_none());
    assert!(storage.get_message(follow.id).unwrap().is_none());
    assert_eq!(
        storage
            .message_path(a1.id)
            .unwrap()
            .iter()
            .map(|m| m.id)
            .collect::<Vec<_>>(),
        vec![root.id, a1.id]
    );
    assert!(storage.delete_message(root.id).unwrap());
    assert!(storage.list_messages(conv.id).unwrap().is_empty());
    assert!(!storage.delete_message(root.id).unwrap());
}

#[test]
fn fts_search_handles_prefixes_limits_punctuation_updates_and_cascades() {
    let storage = Storage::open_in_memory().unwrap();
    let conv = storage.create_conversation("Chat", "", 1).unwrap();
    let other = storage.create_conversation("Recipes", "", 1).unwrap();

    let m1 = storage
        .add_message(&NewMessage::new(
            conv.id,
            None,
            Role::User,
            "Rust ownership and borrowing",
        ))
        .unwrap();
    let _m2 = storage
        .add_message(&NewMessage::new(
            other.id,
            None,
            Role::User,
            "Banana bread recipe",
        ))
        .unwrap();
    let _m3 = storage
        .add_message(&NewMessage::new(
            conv.id,
            None,
            Role::Assistant,
            "Rust async streams with tokio",
        ))
        .unwrap();

    let hits = storage.search_messages("rust", 10).unwrap();
    assert_eq!(hits.len(), 2);
    assert!(
        hits.iter()
            .all(|h| h.snippet.to_lowercase().contains("[rust]"))
    );
    assert!(hits.iter().any(|h| text_of(h).contains("async streams")));

    // Prefix search, case-insensitive matching and limit.
    assert_eq!(storage.search_messages("BORROW", 10).unwrap().len(), 1);
    assert_eq!(storage.search_messages("rust", 1).unwrap().len(), 1);
    // Multiple words are ANDed.
    assert_eq!(storage.search_messages("rust tokio", 10).unwrap().len(), 1);
    assert!(
        storage
            .search_messages("rust banana", 10)
            .unwrap()
            .is_empty()
    );
    // Punctuation / FTS syntax in raw input must not error.
    assert!(
        storage
            .search_messages("rust\" OR \"banana", 10)
            .unwrap()
            .is_empty()
    );
    assert!(storage.search_messages("-", 10).unwrap().is_empty());
    assert!(storage.search_messages("   ", 10).unwrap().is_empty());
    assert!(storage.search_messages("rust", 0).unwrap().is_empty());

    // Deleting a message removes its FTS row.
    assert!(storage.delete_message(m1.id).unwrap());
    assert!(storage.search_messages("borrowing", 10).unwrap().is_empty());
    assert_eq!(storage.search_messages("rust", 10).unwrap().len(), 1);

    // Deleting a conversation cascades to messages and their FTS rows.
    assert!(storage.delete_conversation(other.id).unwrap());
    assert!(storage.search_messages("banana", 10).unwrap().is_empty());
    assert_eq!(storage.search_messages("rust", 10).unwrap().len(), 1);
}

#[test]
fn model_presets_round_trip_and_upsert_by_fingerprint() {
    let storage = Storage::open_in_memory().unwrap();
    let mut load = LoadConfig::new("/models/qwen.gguf");
    load.n_ctx = 32768;
    load.n_gpu_layers = 24;
    load.kv_type_k = "q8_0".into();
    load.kv_type_v = "q8_0".into();
    load.tensor_overrides.push(TensorOverride {
        pattern: "blk\\.[0-9]+\\.ffn_.*_exps".into(),
        device: "CPU".into(),
    });
    let sampling = SamplingParams {
        max_tokens: 2048,
        temperature: 0.3,
        stop: vec!["</s>".into()],
        ..SamplingParams::default()
    };

    let preset = ModelPreset {
        model_fingerprint: "fp-qwen".into(),
        display_name: "Qwen".into(),
        last_path: "/models/qwen.gguf".into(),
        load_config: load,
        sampling,
    };
    storage.save_model_preset(&preset).unwrap();
    assert_eq!(
        storage.get_model_preset("fp-qwen").unwrap(),
        Some(preset.clone())
    );

    let mut updated = preset.clone();
    updated.display_name = "Qwen (MoE offload)".into();
    updated.last_path = "/mnt/models/qwen.gguf".into();
    updated.load_config.n_gpu_layers = 16;
    storage.save_model_preset(&updated).unwrap();
    assert_eq!(
        storage.get_model_preset("fp-qwen").unwrap(),
        Some(updated.clone())
    );

    let second = ModelPreset {
        model_fingerprint: "fp-alpha".into(),
        display_name: "Alpha".into(),
        last_path: "/models/alpha.gguf".into(),
        load_config: LoadConfig::new("/models/alpha.gguf"),
        sampling: SamplingParams::default(),
    };
    storage.save_model_preset(&second).unwrap();
    let listed = storage.list_model_presets().unwrap();
    assert_eq!(listed.len(), 2);
    assert_eq!(listed[0].display_name, "Alpha");
    assert_eq!(listed[1].display_name, "Qwen (MoE offload)");

    assert!(storage.delete_model_preset("fp-qwen").unwrap());
    assert!(storage.get_model_preset("fp-qwen").unwrap().is_none());
    assert!(!storage.delete_model_preset("fp-qwen").unwrap());
}

fn calibration(measured_at: i64, n_ctx: u32, overrides_hash: &str) -> NewMemoryCalibration {
    NewMemoryCalibration {
        model_fingerprint: "fp-model".into(),
        backend: "llama.cpp".into(),
        gpu_name: "NVIDIA GeForce RTX 3050 Laptop GPU".into(),
        n_ctx,
        n_gpu_layers: 20,
        kv_type_k: "q8_0".into(),
        kv_type_v: "q8_0".into(),
        overrides_hash: overrides_hash.into(),
        predicted_vram_bytes: 3_500_000_000,
        actual_vram_bytes: 3_900_000_000,
        predicted_ram_bytes: 1_000_000_000,
        actual_ram_bytes: 1_200_000_000,
        compute_vram_bytes: 384 * 1024 * 1024,
        measured_at,
    }
}

#[test]
fn memory_calibrations_return_latest_exact_match_and_recent_history() {
    let storage = Storage::open_in_memory().unwrap();
    let c1 = calibration(100, 4096, "h1");
    let c2 = calibration(200, 4096, "h1");
    let c3 = calibration(150, 8192, "h1");
    let c4 = calibration(180, 4096, "h2");

    let id1 = storage.insert_memory_calibration(&c1).unwrap();
    let id2 = storage.insert_memory_calibration(&c2).unwrap();
    let id3 = storage.insert_memory_calibration(&c3).unwrap();
    let id4 = storage.insert_memory_calibration(&c4).unwrap();
    assert!(id1 < id2 && id2 < id3 && id3 < id4);

    let query: CalibrationQuery = (&c2).into();
    let latest = storage.latest_calibration(&query).unwrap().unwrap();
    assert_eq!(latest.id, id2);
    assert_eq!(latest.actual_vram_bytes, 3_900_000_000);
    assert_eq!(latest.compute_vram_bytes, 384 * 1024 * 1024);
    assert_eq!(latest.measured_at, 200);

    // A different overrides hash or context size is not an exact match.
    assert!(
        storage
            .latest_calibration(&CalibrationQuery::from(&c1))
            .unwrap()
            .is_some()
    );
    let mut no_match = CalibrationQuery::from(&c2);
    no_match.overrides_hash = "missing".into();
    assert!(storage.latest_calibration(&no_match).unwrap().is_none());
    let mut no_ctx = CalibrationQuery::from(&c2);
    no_ctx.n_ctx = 16384;
    assert!(storage.latest_calibration(&no_ctx).unwrap().is_none());

    let recent = storage.recent_calibrations("fp-model", 10).unwrap();
    assert_eq!(
        recent.iter().map(|c| c.id).collect::<Vec<_>>(),
        vec![id2, id4, id3, id1]
    );
    let recent_two = storage.recent_calibrations("fp-model", 2).unwrap();
    assert_eq!(recent_two.len(), 2);
    assert_eq!(recent_two[0].id, id2);
    assert!(
        storage
            .recent_calibrations("fp-model", 0)
            .unwrap()
            .is_empty()
    );
    assert!(
        storage
            .recent_calibrations("unknown", 10)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn now_unix_returns_a_plausible_timestamp() {
    let now = now_unix();
    assert!(now > 1_600_000_000);
}
