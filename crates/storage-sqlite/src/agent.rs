//! Schema v2 entities and CRUD helpers for attachments, MCP servers, skill roots,
//! tool settings and multi-step agent execution records.

use crate::Storage;
use crate::types::now_unix;
use anyhow::{Context, Result};
use rusqlite::{OptionalExtension, params};

pub(crate) const SCHEMA_V2: &str = r#"
BEGIN IMMEDIATE;

CREATE TABLE IF NOT EXISTS attachments (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    message_id      INTEGER REFERENCES messages(id) ON DELETE CASCADE,
    path            TEXT NOT NULL,
    name            TEXT NOT NULL,
    size_bytes      INTEGER NOT NULL,
    mime_hint       TEXT NOT NULL DEFAULT '',
    created_at      INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_attachments_conversation
    ON attachments(conversation_id, message_id);

CREATE TABLE IF NOT EXISTS mcp_servers (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    name           TEXT NOT NULL UNIQUE,
    transport      TEXT NOT NULL CHECK (transport IN ('stdio', 'http')),
    command_or_url TEXT NOT NULL,
    args_json      TEXT NOT NULL DEFAULT '[]',
    env_json       TEXT NOT NULL DEFAULT '[]',
    enabled        INTEGER NOT NULL DEFAULT 1,
    approval_mode  TEXT NOT NULL DEFAULT 'ask' CHECK (approval_mode IN ('off', 'ask', 'auto'))
);

CREATE TABLE IF NOT EXISTS tool_settings (
    key        TEXT PRIMARY KEY,
    value_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS skill_roots (
    path    TEXT PRIMARY KEY,
    enabled INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS agent_steps (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id   INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    step_index   INTEGER NOT NULL,
    tool_call_id TEXT NOT NULL,
    tool_name    TEXT NOT NULL,
    args_json    TEXT NOT NULL,
    output_text  TEXT NOT NULL,
    is_error     INTEGER NOT NULL DEFAULT 0,
    duration_ms  INTEGER NOT NULL DEFAULT 0,
    created_at   INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_agent_steps_message
    ON agent_steps(message_id, step_index, id);

PRAGMA user_version = 2;
COMMIT;
"#;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttachmentRow {
    pub id: i64,
    pub conversation_id: i64,
    pub message_id: Option<i64>,
    pub path: String,
    pub name: String,
    pub size_bytes: u64,
    pub mime_hint: String,
    pub created_at: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpServerRow {
    pub id: i64,
    pub name: String,
    pub transport: String,
    pub command_or_url: String,
    pub args_json: String,
    pub env_json: String,
    pub enabled: bool,
    pub approval_mode: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillRootRow {
    pub path: String,
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentStepRow {
    pub id: i64,
    pub message_id: i64,
    pub step_index: i64,
    pub tool_call_id: String,
    pub tool_name: String,
    pub args_json: String,
    pub output_text: String,
    pub is_error: bool,
    pub duration_ms: u64,
    pub created_at: i64,
}

impl Storage {
    // ----- tool_settings -------------------------------------------------

    pub fn set_tool_setting(&self, key: &str, value_json: &str) -> Result<()> {
        self.conn
            .execute(
                "INSERT INTO tool_settings (key, value_json) VALUES (?1, ?2)
                 ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
                params![key, value_json],
            )
            .context("failed to save tool setting")?;
        Ok(())
    }

    pub fn get_tool_setting(&self, key: &str) -> Result<Option<String>> {
        self.conn
            .query_row(
                "SELECT value_json FROM tool_settings WHERE key = ?1",
                params![key],
                |row| row.get(0),
            )
            .optional()
            .context("failed to read tool setting")
    }

    // ----- skill_roots ---------------------------------------------------

    pub fn upsert_skill_root(&self, path: &str, enabled: bool) -> Result<()> {
        self.conn
            .execute(
                "INSERT INTO skill_roots (path, enabled) VALUES (?1, ?2)
                 ON CONFLICT(path) DO UPDATE SET enabled = excluded.enabled",
                params![path, i64::from(enabled)],
            )
            .context("failed to save skill root")?;
        Ok(())
    }

    pub fn list_skill_roots(&self) -> Result<Vec<SkillRootRow>> {
        let mut stmt = self
            .conn
            .prepare("SELECT path, enabled FROM skill_roots ORDER BY path ASC")?;
        let rows = stmt.query_map([], |row| {
            Ok(SkillRootRow {
                path: row.get(0)?,
                enabled: row.get::<_, i64>(1)? != 0,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .context("failed to list skill roots")
    }

    pub fn delete_skill_root(&self, path: &str) -> Result<()> {
        self.conn
            .execute("DELETE FROM skill_roots WHERE path = ?1", params![path])?;
        Ok(())
    }

    // ----- mcp_servers ---------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn upsert_mcp_server(
        &self,
        name: &str,
        transport: &str,
        command_or_url: &str,
        args_json: &str,
        env_json: &str,
        enabled: bool,
        approval_mode: &str,
    ) -> Result<i64> {
        self.conn.execute(
            "INSERT INTO mcp_servers (
                 name, transport, command_or_url, args_json, env_json, enabled, approval_mode
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
             ON CONFLICT(name) DO UPDATE SET
                 transport = excluded.transport,
                 command_or_url = excluded.command_or_url,
                 args_json = excluded.args_json,
                 env_json = excluded.env_json,
                 enabled = excluded.enabled,
                 approval_mode = excluded.approval_mode",
            params![
                name,
                transport,
                command_or_url,
                args_json,
                env_json,
                i64::from(enabled),
                approval_mode
            ],
        )?;
        let id = self.conn.query_row(
            "SELECT id FROM mcp_servers WHERE name = ?1",
            params![name],
            |row| row.get(0),
        )?;
        Ok(id)
    }

    pub fn list_mcp_servers(&self) -> Result<Vec<McpServerRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, name, transport, command_or_url, args_json, env_json, enabled, approval_mode
             FROM mcp_servers ORDER BY name ASC",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(McpServerRow {
                id: row.get(0)?,
                name: row.get(1)?,
                transport: row.get(2)?,
                command_or_url: row.get(3)?,
                args_json: row.get(4)?,
                env_json: row.get(5)?,
                enabled: row.get::<_, i64>(6)? != 0,
                approval_mode: row.get(7)?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .context("failed to list MCP servers")
    }

    pub fn delete_mcp_server(&self, name: &str) -> Result<()> {
        self.conn
            .execute("DELETE FROM mcp_servers WHERE name = ?1", params![name])?;
        Ok(())
    }

    // ----- attachments ---------------------------------------------------

    pub fn add_attachment(
        &self,
        conversation_id: i64,
        message_id: Option<i64>,
        path: &str,
        name: &str,
        size_bytes: u64,
        mime_hint: &str,
    ) -> Result<i64> {
        self.conn.execute(
            "INSERT INTO attachments (conversation_id, message_id, path, name, size_bytes, mime_hint, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                conversation_id,
                message_id,
                path,
                name,
                size_bytes as i64,
                mime_hint,
                now_unix()
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn list_attachments(&self, conversation_id: i64) -> Result<Vec<AttachmentRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, conversation_id, message_id, path, name, size_bytes, mime_hint, created_at
             FROM attachments WHERE conversation_id = ?1 ORDER BY id ASC",
        )?;
        let rows = stmt.query_map(params![conversation_id], |row| {
            Ok(AttachmentRow {
                id: row.get(0)?,
                conversation_id: row.get(1)?,
                message_id: row.get(2)?,
                path: row.get(3)?,
                name: row.get(4)?,
                size_bytes: row.get::<_, i64>(5)?.max(0) as u64,
                mime_hint: row.get(6)?,
                created_at: row.get(7)?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .context("failed to list attachments")
    }

    // ----- agent_steps ---------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub fn add_agent_step(
        &self,
        message_id: i64,
        step_index: usize,
        tool_call_id: &str,
        tool_name: &str,
        args_json: &str,
        output_text: &str,
        is_error: bool,
        duration_ms: u64,
    ) -> Result<i64> {
        self.conn.execute(
            "INSERT INTO agent_steps (
                 message_id, step_index, tool_call_id, tool_name, args_json,
                 output_text, is_error, duration_ms, created_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                message_id,
                step_index as i64,
                tool_call_id,
                tool_name,
                args_json,
                output_text,
                i64::from(is_error),
                duration_ms as i64,
                now_unix()
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn list_agent_steps(&self, message_id: i64) -> Result<Vec<AgentStepRow>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, message_id, step_index, tool_call_id, tool_name, args_json,
                    output_text, is_error, duration_ms, created_at
             FROM agent_steps WHERE message_id = ?1 ORDER BY step_index ASC, id ASC",
        )?;
        let rows = stmt.query_map(params![message_id], |row| {
            Ok(AgentStepRow {
                id: row.get(0)?,
                message_id: row.get(1)?,
                step_index: row.get(2)?,
                tool_call_id: row.get(3)?,
                tool_name: row.get(4)?,
                args_json: row.get(5)?,
                output_text: row.get(6)?,
                is_error: row.get::<_, i64>(7)? != 0,
                duration_ms: row.get::<_, i64>(8)?.max(0) as u64,
                created_at: row.get(9)?,
            })
        })?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .context("failed to list agent steps")
    }
}
