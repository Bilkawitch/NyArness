//! SQLite storage for NyArness: branched chats, FTS5 search, launch presets and
//! memory calibrations. Uses bundled SQLite in WAL mode.

mod agent;
mod presets;
mod types;

pub use agent::{AgentStepRow, AttachmentRow, McpServerRow, SkillRootRow};
pub use types::{
    CalibrationQuery, Conversation, MemoryCalibration, Message, ModelPreset, NewMemoryCalibration,
    NewMessage, Role, SearchHit, now_unix,
};

use anyhow::{Context, Result, bail};
use rusqlite::{Connection, OptionalExtension, Row, params};
use std::path::Path;
use std::time::Duration;

const MESSAGE_COLS: &str = "m.id, m.conversation_id, m.parent_id, m.role, m.content, \
     m.model_name, m.prompt_tokens, m.eval_tokens, m.eval_tps, m.created_at";

const SCHEMA_V1: &str = r#"
BEGIN IMMEDIATE;

CREATE TABLE IF NOT EXISTS conversations (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    title         TEXT NOT NULL,
    system_prompt TEXT NOT NULL DEFAULT '',
    created_at    INTEGER NOT NULL,
    updated_at    INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    parent_id       INTEGER REFERENCES messages(id) ON DELETE CASCADE,
    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content         TEXT NOT NULL,
    model_name      TEXT,
    prompt_tokens   INTEGER,
    eval_tokens     INTEGER,
    eval_tps        REAL,
    created_at      INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_conversation_parent
    ON messages(conversation_id, parent_id);

CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    content,
    content='messages',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts(rowid, content) VALUES (new.id, new.content);
END;

CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, content)
        VALUES ('delete', old.id, old.content);
END;

CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE OF content ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, content)
        VALUES ('delete', old.id, old.content);
    INSERT INTO messages_fts(rowid, content) VALUES (new.id, new.content);
END;

CREATE TABLE IF NOT EXISTS model_presets (
    model_fingerprint TEXT PRIMARY KEY,
    display_name      TEXT NOT NULL,
    last_path         TEXT NOT NULL,
    load_config_json  TEXT NOT NULL,
    sampling_json     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_calibrations (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    model_fingerprint    TEXT NOT NULL,
    backend              TEXT NOT NULL,
    gpu_name             TEXT NOT NULL,
    n_ctx                INTEGER NOT NULL,
    n_gpu_layers         INTEGER NOT NULL,
    kv_type_k            TEXT NOT NULL,
    kv_type_v            TEXT NOT NULL,
    overrides_hash       TEXT NOT NULL,
    predicted_vram_bytes INTEGER NOT NULL,
    actual_vram_bytes    INTEGER NOT NULL,
    predicted_ram_bytes  INTEGER NOT NULL,
    actual_ram_bytes     INTEGER NOT NULL,
    compute_vram_bytes   INTEGER NOT NULL,
    measured_at          INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memory_calibrations_lookup
    ON memory_calibrations(
        model_fingerprint, backend, gpu_name, n_ctx, n_gpu_layers,
        kv_type_k, kv_type_v, overrides_hash, measured_at DESC
    );

PRAGMA user_version = 1;
COMMIT;
"#;

pub struct Storage {
    pub(crate) conn: Connection,
}

impl Storage {
    /// Opens (and creates if needed) a database file, creating missing parent directories.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("failed to create {}", parent.display()))?;
        }
        let conn = Connection::open(path)
            .with_context(|| format!("failed to open SQLite database {}", path.display()))?;
        Self::from_conn(conn).with_context(|| format!("failed to initialize {}", path.display()))
    }

    /// In-memory database for tests and scratch sessions.
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory().context("failed to open in-memory SQLite")?;
        Self::from_conn(conn)
    }

    fn from_conn(conn: Connection) -> Result<Self> {
        conn.busy_timeout(Duration::from_secs(5))?;
        // recursive_triggers is required so the FTS delete trigger also runs for rows
        // removed by ON DELETE CASCADE (branch/conversation deletion).
        conn.execute_batch(
            "PRAGMA foreign_keys = ON;
             PRAGMA recursive_triggers = ON;
             PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;",
        )?;
        migrate(&conn)?;
        Ok(Self { conn })
    }

    // ----- conversations -------------------------------------------------

    pub fn create_conversation(
        &self,
        title: &str,
        system_prompt: &str,
        now: i64,
    ) -> Result<Conversation> {
        self.conn.execute(
            "INSERT INTO conversations (title, system_prompt, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?3)",
            params![title, system_prompt, now],
        )?;
        Ok(Conversation {
            id: self.conn.last_insert_rowid(),
            title: title.to_owned(),
            system_prompt: system_prompt.to_owned(),
            created_at: now,
            updated_at: now,
        })
    }

    pub fn get_conversation(&self, id: i64) -> Result<Option<Conversation>> {
        self.conn
            .query_row(
                "SELECT id, title, system_prompt, created_at, updated_at
                 FROM conversations WHERE id = ?1",
                params![id],
                |row| {
                    Ok(Conversation {
                        id: row.get(0)?,
                        title: row.get(1)?,
                        system_prompt: row.get(2)?,
                        created_at: row.get(3)?,
                        updated_at: row.get(4)?,
                    })
                },
            )
            .optional()
            .context("failed to load conversation")
    }

    pub fn list_conversations(&self) -> Result<Vec<Conversation>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, title, system_prompt, created_at, updated_at
             FROM conversations ORDER BY updated_at DESC, id DESC",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(Conversation {
                id: row.get(0)?,
                title: row.get(1)?,
                system_prompt: row.get(2)?,
                created_at: row.get(3)?,
                updated_at: row.get(4)?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .context("failed to list conversations")
    }

    pub fn rename_conversation(&self, id: i64, title: &str, now: i64) -> Result<bool> {
        let changed = self.conn.execute(
            "UPDATE conversations SET title = ?1, updated_at = ?2 WHERE id = ?3",
            params![title, now, id],
        )?;
        Ok(changed > 0)
    }

    pub fn set_system_prompt(&self, id: i64, system_prompt: &str, now: i64) -> Result<bool> {
        let changed = self.conn.execute(
            "UPDATE conversations SET system_prompt = ?1, updated_at = ?2 WHERE id = ?3",
            params![system_prompt, now, id],
        )?;
        Ok(changed > 0)
    }

    pub fn delete_conversation(&self, id: i64) -> Result<bool> {
        let changed = self
            .conn
            .execute("DELETE FROM conversations WHERE id = ?1", params![id])?;
        Ok(changed > 0)
    }

    // ----- messages / branches ------------------------------------------

    /// Inserts a message and bumps the conversation's `updated_at`.
    ///
    /// A `parent_id` must point to an existing message in the same conversation, so
    /// branches cannot leak across chats. Siblings with the same `parent_id` are the
    /// branches shown by the UI's `< 1/2 >` control.
    pub fn add_message(&self, msg: &NewMessage) -> Result<Message> {
        if let Some(parent_id) = msg.parent_id {
            let parent_conversation: Option<i64> = self
                .conn
                .query_row(
                    "SELECT conversation_id FROM messages WHERE id = ?1",
                    params![parent_id],
                    |row| row.get(0),
                )
                .optional()?;
            match parent_conversation {
                Some(conversation_id) if conversation_id == msg.conversation_id => {}
                Some(_) => bail!("parent message {parent_id} belongs to another conversation"),
                None => bail!("parent message {parent_id} does not exist"),
            }
        }

        self.conn
            .execute(
                "INSERT INTO messages (
                 conversation_id, parent_id, role, content, model_name,
                 prompt_tokens, eval_tokens, eval_tps, created_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                params![
                    msg.conversation_id,
                    msg.parent_id,
                    msg.role.as_str(),
                    msg.content,
                    msg.model_name,
                    msg.prompt_tokens,
                    msg.eval_tokens,
                    msg.eval_tps,
                    msg.created_at,
                ],
            )
            .context("failed to insert message")?;
        let id = self.conn.last_insert_rowid();
        self.conn.execute(
            "UPDATE conversations SET updated_at = MAX(updated_at, ?1) WHERE id = ?2",
            params![msg.created_at, msg.conversation_id],
        )?;

        Ok(Message {
            id,
            conversation_id: msg.conversation_id,
            parent_id: msg.parent_id,
            role: msg.role,
            content: msg.content.clone(),
            model_name: msg.model_name.clone(),
            prompt_tokens: msg.prompt_tokens,
            eval_tokens: msg.eval_tokens,
            eval_tps: msg.eval_tps,
            created_at: msg.created_at,
        })
    }

    pub fn get_message(&self, id: i64) -> Result<Option<Message>> {
        self.conn
            .query_row(
                &format!("SELECT {MESSAGE_COLS} FROM messages m WHERE m.id = ?1"),
                params![id],
                message_from_row,
            )
            .optional()
            .context("failed to load message")
    }

    /// All messages of a conversation in creation order; use [`Self::children_of`] or
    /// [`Self::message_path`] to walk a specific branch.
    pub fn list_messages(&self, conversation_id: i64) -> Result<Vec<Message>> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT {MESSAGE_COLS} FROM messages m
             WHERE m.conversation_id = ?1 ORDER BY m.created_at ASC, m.id ASC"
        ))?;
        let rows = stmt.query_map(params![conversation_id], message_from_row)?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .context("failed to list messages")
    }

    /// Direct children of `parent_id` (pass `None` for the conversation roots).
    /// More than one child means a branch point (`< 1/2 >` in the UI).
    pub fn children_of(
        &self,
        conversation_id: i64,
        parent_id: Option<i64>,
    ) -> Result<Vec<Message>> {
        let mut stmt = self.conn.prepare(&format!(
            "SELECT {MESSAGE_COLS} FROM messages m
             WHERE m.conversation_id = ?1 AND m.parent_id IS ?2
             ORDER BY m.id ASC"
        ))?;
        let rows = stmt.query_map(params![conversation_id, parent_id], message_from_row)?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .context("failed to load children")
    }

    /// Root-to-leaf path for a message, following `parent_id`.
    pub fn message_path(&self, leaf_id: i64) -> Result<Vec<Message>> {
        let mut stmt = self.conn.prepare(&format!(
            "WITH RECURSIVE ancestors(id, depth) AS (
                 SELECT id, 0 FROM messages WHERE id = ?1
                 UNION ALL
                 SELECT m.parent_id, a.depth + 1
                 FROM messages m JOIN ancestors a ON m.id = a.id
                 WHERE m.parent_id IS NOT NULL
             )
             SELECT {MESSAGE_COLS}
             FROM messages m JOIN ancestors a ON m.id = a.id
             ORDER BY a.depth DESC"
        ))?;
        let rows = stmt.query_map(params![leaf_id], message_from_row)?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .context("failed to load message branch")
    }

    /// Deletes a message and every descendant branch. FTS rows are removed via triggers.
    pub fn delete_message(&self, id: i64) -> Result<bool> {
        let changed = self
            .conn
            .execute("DELETE FROM messages WHERE id = ?1", params![id])?;
        Ok(changed > 0)
    }

    /// Full-text search over message contents. Every whitespace-separated word becomes
    /// a quoted prefix term, so punctuation and FTS operators in user input are safe.
    pub fn search_messages(&self, query: &str, limit: u32) -> Result<Vec<SearchHit>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let Some(match_query) = build_fts_query(query) else {
            return Ok(Vec::new());
        };
        let sql = format!(
            "SELECT {MESSAGE_COLS},
                    snippet(messages_fts, 0, '[', ']', '...', 12) AS snippet,
                    bm25(messages_fts) AS rank
             FROM messages_fts
             JOIN messages m ON m.id = messages_fts.rowid
             WHERE messages_fts MATCH ?1
             ORDER BY rank
             LIMIT ?2"
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(params![match_query, i64::from(limit)], |row| {
            let message = message_from_row(row)?;
            let snippet: String = row.get(10)?;
            let rank: f64 = row.get(11)?;
            Ok(SearchHit {
                message,
                snippet,
                rank,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .context("failed to search messages")
    }
}

fn migrate(conn: &Connection) -> Result<()> {
    let mut version: i64 = conn.query_row("PRAGMA user_version", [], |row| row.get(0))?;
    if version == 0 {
        conn.execute_batch(SCHEMA_V1)
            .context("failed to apply SQLite schema v1")?;
        version = 1;
    }
    if version == 1 {
        conn.execute_batch(agent::SCHEMA_V2)
            .context("failed to apply SQLite schema v2")?;
        version = 2;
    }
    if version > 2 {
        bail!("SQLite schema version {version} is newer than this build supports (2)");
    }
    Ok(())
}

fn message_from_row(row: &Row<'_>) -> rusqlite::Result<Message> {
    Ok(Message {
        id: row.get(0)?,
        conversation_id: row.get(1)?,
        parent_id: row.get(2)?,
        role: row.get(3)?,
        content: row.get(4)?,
        model_name: row.get(5)?,
        prompt_tokens: row.get(6)?,
        eval_tokens: row.get(7)?,
        eval_tps: row.get(8)?,
        created_at: row.get(9)?,
    })
}

fn build_fts_query(raw: &str) -> Option<String> {
    let terms: Vec<String> = raw
        .split_whitespace()
        .map(|term| format!("\"{}\"*", term.replace('"', "\"\"")))
        .collect();
    (!terms.is_empty()).then(|| terms.join(" "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fts_query_quotes_terms_and_escapes_quotes() {
        assert_eq!(build_fts_query("  "), None);
        assert_eq!(build_fts_query("rust").as_deref(), Some("\"rust\"*"));
        assert_eq!(
            build_fts_query("hello \"world\"").as_deref(),
            Some("\"hello\"* \"\"\"world\"\"\"*")
        );
    }

    #[test]
    fn fts_external_content_index_survives_cascade_deletes() {
        let storage = Storage::open_in_memory().unwrap();
        let conv = storage.create_conversation("C", "", 1).unwrap();
        let root = storage
            .add_message(&NewMessage::new(conv.id, None, Role::User, "alpha beta"))
            .unwrap();
        let child = storage
            .add_message(&NewMessage::new(
                conv.id,
                Some(root.id),
                Role::Assistant,
                "gamma delta",
            ))
            .unwrap();
        storage.delete_message(root.id).unwrap();
        assert!(storage.get_message(child.id).unwrap().is_none());
        storage
            .conn
            .execute(
                "INSERT INTO messages_fts(messages_fts) VALUES('integrity-check')",
                [],
            )
            .expect("FTS index must stay consistent after cascading deletes");
        assert!(storage.search_messages("gamma", 10).unwrap().is_empty());
    }

    #[test]
    fn migrates_v1_database_to_v2_and_persists_agent_records() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch("PRAGMA foreign_keys = ON; PRAGMA recursive_triggers = ON;")
            .unwrap();
        conn.execute_batch(SCHEMA_V1).unwrap();
        let storage = Storage::from_conn(conn).unwrap();
        let ver: i64 = storage
            .conn
            .query_row("PRAGMA user_version", [], |row| row.get(0))
            .unwrap();
        assert_eq!(ver, 2);

        let conv = storage.create_conversation("Agent", "", 1).unwrap();
        let msg = storage
            .add_message(&NewMessage::new(conv.id, None, Role::Assistant, "done"))
            .unwrap();
        storage
            .set_tool_setting("sandbox", "{\"timeout_secs\":30}")
            .unwrap();
        assert_eq!(
            storage.get_tool_setting("sandbox").unwrap().as_deref(),
            Some("{\"timeout_secs\":30}")
        );
        storage.upsert_skill_root("C:/skills", true).unwrap();
        assert_eq!(storage.list_skill_roots().unwrap().len(), 1);
        storage
            .upsert_mcp_server("srv", "stdio", "python", "[]", "[]", true, "ask")
            .unwrap();
        assert_eq!(storage.list_mcp_servers().unwrap().len(), 1);
        storage
            .add_attachment(conv.id, Some(msg.id), "C:/a.txt", "a.txt", 12, "text/plain")
            .unwrap();
        assert_eq!(storage.list_attachments(conv.id).unwrap().len(), 1);
        storage
            .add_agent_step(msg.id, 0, "call_1", "grep_files", "{}", "hit", false, 12)
            .unwrap();
        assert_eq!(storage.list_agent_steps(msg.id).unwrap().len(), 1);

        storage
            .conn
            .execute(
                "INSERT INTO messages_fts(messages_fts) VALUES('integrity-check')",
                [],
            )
            .expect("FTS integrity must remain clean after v1->v2 migration");
    }
}
