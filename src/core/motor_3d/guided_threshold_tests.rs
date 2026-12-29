use super::super::SilhouetteScore;
use super::{judge_guided_delta, judge_target_delta, StrokeDelta, StrokeVerdict};

fn delta(roi: f32) -> StrokeDelta {
    StrokeDelta {
        roi_delta_px: roi,
        viewport_delta_px: roi * 0.25,
    }
}

fn sample(iou: f32, contour: f32) -> SilhouetteScore {
    SilhouetteScore {
        iou,
        contour,
        symmetry: 1.0,
        score: iou + 0.001 * (contour - iou),
    }
}

fn no_credit(verdict: StrokeVerdict) {
    assert!(matches!(
        verdict,
        StrokeVerdict::NoEvidence {
            credited_score: 0.0,
            ..
        }
    ));
}

#[test]
fn adversarial_v396_test_1_fine_stroke_with_iou_and_contour_gain() {
    let a = sample(0.805, 0.79);
    for (roi, gain, contour_gain) in [
        (0.0027, 0.0014, 0.0026),
        (0.00274, 0.00138, 0.00267),
        (0.00310, 0.00161, 0.00213),
    ] {
        let b = sample(a.iou + gain, a.contour + contour_gain);
        let judge = |roi| judge_guided_delta(1.0, delta(roi), Some(a), Some(b));
        assert!(
            matches!(judge(roi), StrokeVerdict::Accepted { score_delta, .. } if score_delta > 0.0)
        );
        for tiny in [0.0, 0.0002, 0.0007999, f32::NAN, f32::INFINITY] {
            no_credit(judge(tiny));
        }
        no_credit(judge_target_delta(0.0, delta(roi), Some(a), Some(b)));
    }
}

#[test]
fn v396_guided_threshold_requires_both_signals_at_absolute_floor() {
    let a = sample(0.8599, 0.81);
    let b = sample(a.iou + 0.0005, a.contour + 0.001);
    let judge = |scale, roi, after| judge_guided_delta(scale, delta(roi), Some(a), Some(after));
    // Macro (`scale >= 0.75`, `before.iou < 0.86`):
    // - corroborated (`Δiou >= +0.0005` & `Δcontorno > 0`): floor is 0.14%
    // - uncorroborated: floor is 0.25%
    no_credit(judge(0.75, 0.001399, b));
    assert!(matches!(
        judge(0.75, 0.0014, b),
        StrokeVerdict::Accepted { .. }
    ));
    let uncorroborated_macro = sample(a.iou + 0.0005, a.contour);
    no_credit(judge(0.75, 0.002499, uncorroborated_macro));
    assert!(matches!(
        judge(0.75, 0.0025, uncorroborated_macro),
        StrokeVerdict::Accepted { .. }
    ));
    // Fine (`scale < 0.75`): corroborated floor is 0.08%, uncorroborated is 0.12%.
    assert!(matches!(
        judge(0.74, 0.0008, b),
        StrokeVerdict::Accepted { .. }
    ));
    for one_signal in [sample(b.iou, a.contour), sample(a.iou + 0.00049, b.contour)] {
        no_credit(judge(0.74, 0.001199, one_signal));
        assert!(matches!(
            judge(0.74, 0.0012, one_signal),
            StrokeVerdict::Accepted { .. }
        ));
    }
    assert!(matches!(
        judge(0.74, 0.0012, a),
        StrokeVerdict::RejectedReverted { .. }
    ));
    let exact = sample(0.86, a.contour);
    let b_exact = sample(exact.iou + 0.0005, exact.contour + 0.001);
    assert!(matches!(
        judge_guided_delta(1.0, delta(0.0012), Some(exact), Some(b_exact)),
        StrokeVerdict::Accepted { .. }
    ));
}
