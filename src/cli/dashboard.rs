//! **Clean In-Place Live Console Dashboard (`src/cli/dashboard.rs`)**
//!
//! Renders dynamic progress bars in-place inside Windows PowerShell 5.1 and Windows Terminal
//! without flooding the terminal with hundreds of log lines:
//! - Global topic bar at top (weighted average of all active subtopics)
//! - One live bar per subtopic below with trend indicator (`↑` rising, `↓` falling, `•` stable)
//! - Detailed logs are routed to `logs/doto_v35.log` (never polluting the live dashboard).

use crate::core::mind::{MasteryTrend, TopicProgress};
use std::io::{self, Write};

pub const DEFAULT_MAX_COLS: usize = 76;
const LABEL_WIDTH: usize = 18;
const BAR_INNER_WIDTH: usize = 22;

#[derive(Debug, Clone)]
pub struct DashboardSnapshot {
    pub progress: TopicProgress,
    pub gpu_badge: String,
    pub drive_badge: String,
    pub status_note: String,
    pub active_cycle: usize,
    pub concepts_total: usize,
}

/// Renders the exact compact dashboard lines strictly clamped to `max_cols` so PowerShell never wraps.
pub fn render_frame_lines(snapshot: &DashboardSnapshot, max_cols: usize) -> Vec<String> {
    let cols = max_cols.max(48);
    let mut lines = Vec::new();

    // Global topic bar (weighted average of all subtopics)
    let global_line = format_progress_row(
        &snapshot.progress.topic,
        snapshot.progress.overall_pct,
        snapshot.progress.trend,
        true,
        cols,
    );
    lines.push(global_line);
    lines.push(String::new());

    // Per-subtopic live bars
    for sub in &snapshot.progress.subtopics {
        lines.push(format_progress_row(
            &sub.subtopic,
            sub.mastery_pct,
            sub.trend,
            false,
            cols,
        ));
    }

    lines.push(String::new());
    let footer_meta = format!(
        "ciclo {} | nodos {} | {} | {}",
        snapshot.active_cycle, snapshot.concepts_total, snapshot.gpu_badge, snapshot.drive_badge
    );
    lines.push(clamp_line(&footer_meta, cols));

    let note = format!(
        "estado: {} (logs -> logs/doto_v35.log)",
        snapshot.status_note
    );
    lines.push(clamp_line(&note, cols));

    lines
}

/// Formats one bar row in the compact Doto v3.5 style:
/// `hardware de pc    [::::::::30%:::::::::]  ↑`
/// `procesador        [::::10%::::]           ↓`
pub fn format_progress_row(
    label: &str,
    pct: f32,
    trend: MasteryTrend,
    full_bracket_frame: bool,
    max_cols: usize,
) -> String {
    let clamped_pct = pct.clamp(0.0, 100.0);
    let pct_int = clamped_pct.round() as u32;
    let pct_str = format!("{pct_int}%");

    let label_fit = fit_label(label, LABEL_WIDTH);
    let bar_str = if full_bracket_frame {
        // Fixed full-width bracket bar for the global topic headline
        render_centered_bar(clamped_pct, &pct_str, BAR_INNER_WIDTH)
    } else {
        // Dynamic proportional width bar (visually expands/shrinks as subtopic mastery rises/falls)
        let dynamic_inner = (((clamped_pct / 100.0) * BAR_INNER_WIDTH as f32).round() as usize)
            .clamp(pct_str.len() + 4, BAR_INNER_WIDTH);
        let raw_bar = render_centered_bar(clamped_pct, &pct_str, dynamic_inner);
        let target_total = BAR_INNER_WIDTH + 2;
        if raw_bar.len() < target_total {
            format!("{raw_bar}{}", " ".repeat(target_total - raw_bar.len()))
        } else {
            raw_bar
        }
    };

    let line = format!("{label_fit}  {bar_str}  {}", trend.symbol());
    clamp_line(&line, max_cols)
}

fn render_centered_bar(pct: f32, pct_str: &str, inner_width: usize) -> String {
    let w = inner_width.max(pct_str.len() + 2);
    let filled = ((pct / 100.0) * w as f32).round() as usize;
    let filled = filled.min(w);

    let mut chars: Vec<char> = Vec::with_capacity(w);
    for i in 0..w {
        chars.push(if i < filled { ':' } else { ' ' });
    }
    // Always show subtle colons around pct on small percentages so the bar stays legible
    let start = (w.saturating_sub(pct_str.len())) / 2;
    for (idx, ch) in pct_str.chars().enumerate() {
        if start + idx < w {
            chars[start + idx] = ch;
        }
    }
    if filled == 0 && start > 0 {
        chars[start - 1] = ':';
    }
    let body: String = chars.into_iter().collect();
    format!("[{body}]")
}

fn fit_label(label: &str, width: usize) -> String {
    let clean = label.trim();
    let count = clean.chars().count();
    if count > width {
        let mut s: String = clean.chars().take(width.saturating_sub(1)).collect();
        s.push('.');
        s
    } else {
        format!("{clean}{}", " ".repeat(width - count))
    }
}

fn clamp_line(line: &str, max_cols: usize) -> String {
    if line.chars().count() <= max_cols {
        line.to_string()
    } else {
        let mut s: String = line.chars().take(max_cols.saturating_sub(3)).collect();
        s.push_str("...");
        s
    }
}

/// Live in-place terminal renderer backed by Win32 VT100/ANSI cursor control (zero scrolling spam).
pub struct LiveDashboard {
    ansi_enabled: bool,
    last_line_count: usize,
    max_cols: usize,
}

impl LiveDashboard {
    pub fn new() -> Self {
        let ansi_enabled = enable_windows_ansi();
        Self {
            ansi_enabled,
            last_line_count: 0,
            max_cols: DEFAULT_MAX_COLS,
        }
    }

    /// Re-renders the entire dashboard in the exact same terminal position.
    pub fn draw(&mut self, snapshot: &DashboardSnapshot) {
        let lines = render_frame_lines(snapshot, self.max_cols);
        let mut out = io::stdout().lock();

        if self.ansi_enabled && self.last_line_count > 0 {
            let _ = write!(out, "\x1b[{}A", self.last_line_count);
        }

        for line in &lines {
            if self.ansi_enabled {
                let _ = write!(out, "\x1b[2K\r{line}\n");
            } else {
                let _ = writeln!(out, "{line}");
            }
        }

        // Clear any leftover lines if the subtopic list shrank
        if self.ansi_enabled && self.last_line_count > lines.len() {
            let extra = self.last_line_count - lines.len();
            for _ in 0..extra {
                let _ = writeln!(out, "\x1b[2K");
            }
            let _ = write!(out, "\x1b[{extra}A");
        }

        let _ = out.flush();
        self.last_line_count = lines.len();
    }

    /// Commits the final dashboard frame and moves cleanly to a new prompt line.
    pub fn finish(&mut self) {
        if self.last_line_count > 0 {
            println!();
            self.last_line_count = 0;
        }
    }
}

impl Default for LiveDashboard {
    fn default() -> Self {
        Self::new()
    }
}

/// Enables `ENABLE_VIRTUAL_TERMINAL_PROCESSING` on Windows PowerShell 5.1 / cmd / Windows Terminal.
pub fn enable_windows_ansi() -> bool {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Console::{
            GetConsoleMode, GetStdHandle, SetConsoleMode, ENABLE_VIRTUAL_TERMINAL_PROCESSING,
            STD_OUTPUT_HANDLE,
        };
        unsafe {
            let handle = GetStdHandle(STD_OUTPUT_HANDLE);
            if handle.is_null() || handle == (-1isize as *mut core::ffi::c_void) {
                return false;
            }
            let mut mode: u32 = 0;
            if GetConsoleMode(handle, &mut mode) == 0 {
                return false;
            }
            if mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING == 0 {
                let _ = SetConsoleMode(handle, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
            }
            true
        }
    }
    #[cfg(not(windows))]
    {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::mind::SubtopicProgress;

    #[test]
    fn renders_global_and_subtopic_bars_compactly_without_overflow_or_spam() {
        let snapshot = DashboardSnapshot {
            progress: TopicProgress {
                topic: "hardware de pc".to_string(),
                overall_pct: 30.0,
                trend: MasteryTrend::Up,
                subtopics: vec![
                    SubtopicProgress {
                        subtopic: "procesador".to_string(),
                        mastery_pct: 10.0,
                        concept_count: 2,
                        successes: 1,
                        failures: 2,
                        trend: MasteryTrend::Down,
                    },
                    SubtopicProgress {
                        subtopic: "gpu".to_string(),
                        mastery_pct: 50.0,
                        concept_count: 2,
                        successes: 4,
                        failures: 0,
                        trend: MasteryTrend::Up,
                    },
                ],
            },
            gpu_badge: "RTX 3050 (<2GB)".to_string(),
            drive_badge: "Drive: local".to_string(),
            status_note: "practicando gpu".to_string(),
            active_cycle: 3,
            concepts_total: 4,
        };

        let lines = render_frame_lines(&snapshot, 76);
        // Exact compact block: 1 global + 1 blank + 2 subtopics + 1 blank + 2 footer = 7 lines (zero spam)
        assert_eq!(lines.len(), 7);
        assert!(lines[0].contains("hardware de pc"));
        assert!(lines[0].contains("30%"));
        assert!(lines[0].contains('↑'));
        assert!(lines[2].contains("procesador"));
        assert!(lines[2].contains("10%"));
        assert!(lines[2].contains('↓'));
        assert!(lines[3].contains("gpu"));
        assert!(lines[3].contains("50%"));
        assert!(lines[3].contains('↑'));

        for (i, line) in lines.iter().enumerate() {
            assert!(
                line.chars().count() <= 76,
                "Linea {i} desbordo 76 columnas ({}): {line}",
                line.chars().count()
            );
        }
    }
}
