//! Camera order is independent of brush success, rejection and cooldown.
use super::ViewportAngle;
use crate::core::mind::normalize_key;

pub(super) fn is_head_goal(normalized_goal: &str) -> bool {
    [
        "cabeza",
        "busto",
        "rostro",
        "cara",
        "mandibula",
        "craneo",
        "barbilla",
        "menton",
        "head",
        "face",
    ]
    .iter()
    .any(|term| normalized_goal.contains(term))
}

// Insert a top check after every third complete block. Alternating 4+3+4
// and 3+4+3 keeps checks 12 and 11 cycles apart without splitting a block.
const HEAD: &[(ViewportAngle, u8)] = {
    use ViewportAngle::*;
    &[
        (Front, 4),
        (Profile, 3),
        (Front, 4),
        (Top, 1),
        (Profile, 3),
        (Front, 4),
        (Profile, 3),
        (Top, 1),
    ]
};
const GENERAL: &[(ViewportAngle, u8)] = {
    use ViewportAngle::*;
    &[(Front, 1), (Profile, 1), (Front, 1), (Top, 1)]
};

pub(super) struct ViewSchedule {
    blocks: &'static [(ViewportAngle, u8)],
    block: usize,
    elapsed: u8,
}

impl ViewSchedule {
    pub(super) fn new(goal: &str) -> Self {
        Self {
            blocks: if is_head_goal(&normalize_key(goal)) {
                HEAD
            } else {
                GENERAL
            },
            block: 0,
            elapsed: 0,
        }
    }

    pub(super) fn peek(&self) -> ViewportAngle {
        self.blocks[self.block].0
    }

    pub(super) fn next(&mut self) -> ViewportAngle {
        let (view, duration) = self.blocks[self.block];
        self.elapsed += 1;
        if self.elapsed == duration {
            self.block = (self.block + 1) % self.blocks.len();
            self.elapsed = 0;
        }
        view
    }
}

#[cfg(test)]
mod tests {
    use super::{ViewSchedule, ViewportAngle::*};

    #[test]
    fn adversarial_v396_test_4_head_views_keep_full_blocks() {
        for goal in ["cabeza y mandibula anime", "MANDÍBULA", "rostro", "busto"] {
            for cycles in [24, 60] {
                let mut schedule = ViewSchedule::new(goal);
                let mut last_top = 0;
                let mut tops = 0;
                let mut main_views = 0;
                for cycle in 1..=cycles {
                    let expected = schedule.peek();
                    let view = schedule.next();
                    assert_eq!(view, expected);
                    if view == Top {
                        assert!(matches!(main_views % 7, 0 | 4));
                        assert!((10..=12).contains(&(cycle - last_top)));
                        last_top = cycle;
                        tops += 1;
                    } else {
                        assert_eq!(view, if main_views % 7 < 4 { Front } else { Profile });
                        main_views += 1;
                    }
                }
                assert!(cycles - last_top < 12);
                assert!(main_views * 5 >= cycles * 4);
                assert_eq!(tops, if cycles == 24 { 2 } else { 5 });
            }
        }
        let mut general = ViewSchedule::new("esfera");
        for view in [Front, Profile, Front, Top].into_iter().cycle().take(12) {
            assert_eq!(general.next(), view);
        }
    }
}
