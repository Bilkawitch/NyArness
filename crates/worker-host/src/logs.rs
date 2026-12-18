use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

/// One captured stderr/host log line. `seq` is monotonically increasing and never reused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogLine {
    pub seq: u64,
    pub timestamp_ms: u64,
    pub level: String,
    pub text: String,
}

#[derive(Debug)]
struct LogRing {
    capacity: usize,
    next_seq: u64,
    lines: VecDeque<LogLine>,
}

impl LogRing {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            next_seq: 0,
            lines: VecDeque::new(),
        }
    }

    fn push(&mut self, level: &str, text: String, timestamp_ms: u64) -> LogLine {
        let line = LogLine {
            seq: self.next_seq,
            timestamp_ms,
            level: level.to_owned(),
            text,
        };
        self.next_seq = self.next_seq.wrapping_add(1);
        if self.lines.len() == self.capacity {
            self.lines.pop_front();
        }
        self.lines.push_back(line.clone());
        line
    }
}

/// Thread-safe bounded ring buffer of worker stderr lines.
///
/// A background stderr reader pushes lines; the UI can poll new lines with
/// [`Self::since`] or take a full [`Self::snapshot`]. Old lines are evicted, never block.
#[derive(Debug, Clone)]
pub struct LogBuffer {
    inner: Arc<Mutex<LogRing>>,
}

impl LogBuffer {
    pub fn new(capacity: usize) -> Self {
        Self {
            inner: Arc::new(Mutex::new(LogRing::new(capacity))),
        }
    }

    fn lock(&self) -> MutexGuard<'_, LogRing> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Appends a line, evicting the oldest retained line if the buffer is full.
    pub fn push(&self, level: &str, text: impl Into<String>) -> LogLine {
        self.lock().push(level, text.into(), now_ms())
    }

    /// All currently retained lines, oldest first.
    pub fn snapshot(&self) -> Vec<LogLine> {
        self.lock().lines.iter().cloned().collect()
    }

    /// Retained lines with `seq >= since`, oldest first. Pass the last seen `seq + 1`
    /// (or `0` initially) to poll incrementally. If old lines were evicted, the first
    /// returned line simply has a larger `seq`.
    pub fn since(&self, since: u64) -> Vec<LogLine> {
        self.lock()
            .lines
            .iter()
            .filter(|line| line.seq >= since)
            .cloned()
            .collect()
    }

    pub fn len(&self) -> usize {
        self.lock().lines.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn capacity(&self) -> usize {
        self.lock().capacity
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_evicts_oldest_and_keeps_sequence_numbers() {
        let buffer = LogBuffer::new(3);
        assert!(buffer.is_empty());
        assert_eq!(buffer.capacity(), 3);
        for i in 0..5 {
            buffer.push("stderr", format!("line {i}"));
        }
        assert_eq!(buffer.len(), 3);

        let lines = buffer.snapshot();
        assert_eq!(
            lines.iter().map(|l| l.seq).collect::<Vec<_>>(),
            vec![2, 3, 4]
        );
        assert_eq!(
            lines.iter().map(|l| l.text.as_str()).collect::<Vec<_>>(),
            vec!["line 2", "line 3", "line 4"]
        );
        assert!(
            lines
                .iter()
                .all(|l| l.level == "stderr" && l.timestamp_ms > 0)
        );

        assert_eq!(
            buffer.since(3).iter().map(|l| l.seq).collect::<Vec<_>>(),
            vec![3, 4]
        );
        assert!(buffer.since(5).is_empty());
        // Asking for an already-evicted sequence returns what is still retained.
        assert_eq!(buffer.since(0).len(), 3);
    }

    #[test]
    fn zero_capacity_is_clamped_and_clones_share_state() {
        let buffer = LogBuffer::new(0);
        assert_eq!(buffer.capacity(), 1);
        let clone = buffer.clone();
        buffer.push("host", "one");
        clone.push("host", "two");
        let lines = buffer.snapshot();
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].text, "two");
        assert_eq!(lines[0].seq, 1);
    }
}
