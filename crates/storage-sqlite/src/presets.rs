use crate::Storage;
use crate::types::{CalibrationQuery, MemoryCalibration, ModelPreset, NewMemoryCalibration};
use anyhow::{Context, Result};
use rusqlite::{OptionalExtension, Row, params};

type PresetRow = (String, String, String, String, String);

const CALIBRATION_COLS: &str = "id, model_fingerprint, backend, gpu_name, n_ctx, n_gpu_layers, \
     kv_type_k, kv_type_v, overrides_hash, predicted_vram_bytes, actual_vram_bytes, \
     predicted_ram_bytes, actual_ram_bytes, compute_vram_bytes, measured_at";

impl Storage {
    // ----- model presets -------------------------------------------------

    /// Inserts or replaces a preset keyed by `model_fingerprint`.
    pub fn save_model_preset(&self, preset: &ModelPreset) -> Result<()> {
        let load_json =
            serde_json::to_string(&preset.load_config).context("serialize load config")?;
        let sampling_json =
            serde_json::to_string(&preset.sampling).context("serialize sampling params")?;
        self.conn
            .execute(
                "INSERT INTO model_presets (
                     model_fingerprint, display_name, last_path, load_config_json, sampling_json
                 ) VALUES (?1, ?2, ?3, ?4, ?5)
                 ON CONFLICT(model_fingerprint) DO UPDATE SET
                     display_name = excluded.display_name,
                     last_path = excluded.last_path,
                     load_config_json = excluded.load_config_json,
                     sampling_json = excluded.sampling_json",
                params![
                    preset.model_fingerprint,
                    preset.display_name,
                    preset.last_path,
                    load_json,
                    sampling_json
                ],
            )
            .context("failed to save model preset")?;
        Ok(())
    }

    pub fn get_model_preset(&self, fingerprint: &str) -> Result<Option<ModelPreset>> {
        let row = self
            .conn
            .query_row(
                "SELECT model_fingerprint, display_name, last_path, load_config_json, sampling_json
                 FROM model_presets WHERE model_fingerprint = ?1",
                params![fingerprint],
                preset_row,
            )
            .optional()
            .context("failed to load model preset")?;
        row.map(preset_from_parts).transpose()
    }

    pub fn list_model_presets(&self) -> Result<Vec<ModelPreset>> {
        let mut stmt = self.conn.prepare(
            "SELECT model_fingerprint, display_name, last_path, load_config_json, sampling_json
             FROM model_presets ORDER BY display_name COLLATE NOCASE ASC, model_fingerprint ASC",
        )?;
        let rows = stmt.query_map([], preset_row)?;
        let mut presets = Vec::new();
        for row in rows {
            presets.push(preset_from_parts(row?)?);
        }
        Ok(presets)
    }

    pub fn delete_model_preset(&self, fingerprint: &str) -> Result<bool> {
        let changed = self.conn.execute(
            "DELETE FROM model_presets WHERE model_fingerprint = ?1",
            params![fingerprint],
        )?;
        Ok(changed > 0)
    }

    // ----- memory calibrations ------------------------------------------

    /// Stores one measured load and returns its row id.
    pub fn insert_memory_calibration(&self, calibration: &NewMemoryCalibration) -> Result<i64> {
        self.conn
            .execute(
                "INSERT INTO memory_calibrations (
                     model_fingerprint, backend, gpu_name, n_ctx, n_gpu_layers,
                     kv_type_k, kv_type_v, overrides_hash,
                     predicted_vram_bytes, actual_vram_bytes,
                     predicted_ram_bytes, actual_ram_bytes,
                     compute_vram_bytes, measured_at
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
                params![
                    calibration.model_fingerprint,
                    calibration.backend,
                    calibration.gpu_name,
                    i64::from(calibration.n_ctx),
                    i64::from(calibration.n_gpu_layers),
                    calibration.kv_type_k,
                    calibration.kv_type_v,
                    calibration.overrides_hash,
                    calibration.predicted_vram_bytes,
                    calibration.actual_vram_bytes,
                    calibration.predicted_ram_bytes,
                    calibration.actual_ram_bytes,
                    calibration.compute_vram_bytes,
                    calibration.measured_at,
                ],
            )
            .context("failed to insert memory calibration")?;
        Ok(self.conn.last_insert_rowid())
    }

    /// Latest calibration matching every field of the query exactly.
    pub fn latest_calibration(
        &self,
        query: &CalibrationQuery,
    ) -> Result<Option<MemoryCalibration>> {
        let sql = format!(
            "SELECT {CALIBRATION_COLS} FROM memory_calibrations
             WHERE model_fingerprint = ?1 AND backend = ?2 AND gpu_name = ?3
               AND n_ctx = ?4 AND n_gpu_layers = ?5
               AND kv_type_k = ?6 AND kv_type_v = ?7 AND overrides_hash = ?8
             ORDER BY measured_at DESC, id DESC
             LIMIT 1"
        );
        self.conn
            .query_row(
                &sql,
                params![
                    query.model_fingerprint,
                    query.backend,
                    query.gpu_name,
                    i64::from(query.n_ctx),
                    i64::from(query.n_gpu_layers),
                    query.kv_type_k,
                    query.kv_type_v,
                    query.overrides_hash,
                ],
                calibration_from_row,
            )
            .optional()
            .context("failed to load latest memory calibration")
    }

    /// Most recent calibrations for a model, newest first. Useful for picking a close
    /// historical measurement when no exact match exists.
    pub fn recent_calibrations(
        &self,
        model_fingerprint: &str,
        limit: u32,
    ) -> Result<Vec<MemoryCalibration>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let sql = format!(
            "SELECT {CALIBRATION_COLS} FROM memory_calibrations
             WHERE model_fingerprint = ?1
             ORDER BY measured_at DESC, id DESC
             LIMIT ?2"
        );
        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(
            params![model_fingerprint, i64::from(limit)],
            calibration_from_row,
        )?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .context("failed to list memory calibrations")
    }
}

fn preset_row(row: &Row<'_>) -> rusqlite::Result<PresetRow> {
    Ok((
        row.get(0)?,
        row.get(1)?,
        row.get(2)?,
        row.get(3)?,
        row.get(4)?,
    ))
}

fn preset_from_parts(parts: PresetRow) -> Result<ModelPreset> {
    let (model_fingerprint, display_name, last_path, load_json, sampling_json) = parts;
    let load_config = serde_json::from_str(&load_json)
        .with_context(|| format!("invalid load_config_json for preset {model_fingerprint}"))?;
    let sampling = serde_json::from_str(&sampling_json)
        .with_context(|| format!("invalid sampling_json for preset {model_fingerprint}"))?;
    Ok(ModelPreset {
        model_fingerprint,
        display_name,
        last_path,
        load_config,
        sampling,
    })
}

fn calibration_from_row(row: &Row<'_>) -> rusqlite::Result<MemoryCalibration> {
    Ok(MemoryCalibration {
        id: row.get(0)?,
        model_fingerprint: row.get(1)?,
        backend: row.get(2)?,
        gpu_name: row.get(3)?,
        n_ctx: row.get(4)?,
        n_gpu_layers: row.get(5)?,
        kv_type_k: row.get(6)?,
        kv_type_v: row.get(7)?,
        overrides_hash: row.get(8)?,
        predicted_vram_bytes: row.get(9)?,
        actual_vram_bytes: row.get(10)?,
        predicted_ram_bytes: row.get(11)?,
        actual_ram_bytes: row.get(12)?,
        compute_vram_bytes: row.get(13)?,
        measured_at: row.get(14)?,
    })
}
