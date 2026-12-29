use super::*;
use image::{Rgb, RgbImage};
use SculptBrush::{Clay, Draw, Grab};
use ViewportAngle::{Front, Profile};

fn fixed_frame(view: ViewportAngle) -> Vec<Plan> {
    let sphere = RgbImage::from_fn(500, 240, |x, y| {
        let inside = (x as i32 - 250).pow(2) + (y as i32 - 116).pow(2) <= 85 * 85;
        Rgb([if inside { 192 } else { 42 }; 3])
    });
    let current = Silhouette::from_viewport(&sphere).expect("sphere");
    let target = Silhouette::canonical("cabeza y mandíbula anime", view);
    corrections(&current, &target, view, 42)
}

#[test]
fn adversarial_v395_test_1_five_undos_never_replay_a_stroke() {
    let plans = fixed_frame(Front);
    let mut guide = Guidance::new("cabeza y mandíbula anime");
    guide.observe(0.79, 500, 240);
    let mut commands = BTreeSet::new();
    let mut attempts = Vec::new();
    for _ in 0..5 {
        // Blender restores the identical frame after each regression.
        let p = guide
            .choose(&plans, Front, Grab, None)
            .expect("new correction");
        assert!(commands.insert(p.attempt((500, 240))));
        attempts.push(p);
        guide.update(Front, p, false, None, false, 0.01617);
    }
    let vector = |p: Plan| {
        let [a, _, b] = p.path;
        ((b.0 - a.0) * 499.0, (b.1 - a.1) * 239.0)
    };
    let length = |(x, y): (f32, f32)| x.hypot(y);
    let v0 = vector(attempts[0]);
    let v1 = vector(attempts[1]);
    let v2 = vector(attempts[2]);
    assert_eq!(attempts[0].radius_steps, 0);
    assert_eq!(attempts[1].radius_steps, -1);
    assert_eq!(attempts[2].radius_steps, -1);
    assert!((length(v1) / length(v0) - 0.60).abs() < 0.0001);
    assert!((length(v2) / length(v0) - 0.40).abs() < 0.0001);
    let cos = (v0.0 * v2.0 + v0.1 * v2.1) / (length(v0) * length(v2));
    assert!((cos.acos().to_degrees() - 18.0).abs() < 0.001);
    assert_eq!(attempts[0].zone, plans[0].zone);
    assert_eq!(attempts[2].zone, plans[0].zone);
    assert_ne!(attempts[3].zone, plans[0].zone);
    assert_ne!(attempts[4].zone, plans[0].zone);
    assert_eq!(attempts[3].zone, attempts[4].zone);
    assert_eq!(attempts[3].radius_steps, 0);
    assert_eq!(attempts[4].radius_steps, -1);
    let other = fixed_frame(Profile)[0];
    guide.update(Profile, other, true, None, false, 0.02);
    // A changed label, brush, or tiny rounding error must not let the same
    // physical command slip through the tabu list for either frontal zone.
    for mut alias in [attempts[0], attempts[3]] {
        alias.zone = "pómulo";
        alias.path[0].0 += f32::EPSILON;
        assert!(guide.choose(&[alias], Front, Draw, None).is_none());
    }
    let sixth = guide.choose(&plans, Front, Grab, None).expect("cooldown");
    assert_eq!(sixth.zone, attempts[3].zone);
    assert!(commands.insert(sixth.attempt((500, 240))));
    guide.update(Front, sixth, false, None, false, 0.016);
    let second_zone: Vec<_> = plans
        .iter()
        .copied()
        .filter(|p| p.zone == sixth.zone)
        .collect();
    assert!(!second_zone.is_empty());
    assert!(guide.choose(&second_zone, Front, Grab, None).is_none());
    let seventh = guide
        .choose(&plans, Front, Grab, None)
        .expect("post-cooldown");
    assert_eq!(seventh.zone, plans[0].zone);
    assert!(commands.insert(seventh.attempt((500, 240))));
    guide.update(Front, seventh, true, None, false, 0.013);
    let reset = guide
        .choose(&plans, Front, Grab, None)
        .expect("new geometry");
    assert_eq!(reset.attempt((500, 240)), attempts[0].attempt((500, 240)));
}

#[test]
fn v395_refinement_uses_measured_iou_and_recovers_only_below_threshold() {
    let plans = fixed_frame(Front);
    let length = |p: Plan| {
        let [a, _, b] = p.path;
        ((b.0 - a.0) * 499.0).hypot((b.1 - a.1) * 239.0)
    };
    for (delta, expected_steps) in [(0.00149, 2), (0.0015, 0)] {
        let mut guide = Guidance::new("cabeza");
        guide.observe(0.8599, 500, 240);
        let coarse = guide.choose(&plans, Front, Grab, None).expect("macro");
        assert_eq!(guide.radius_delta(coarse), 0);
        guide.observe(0.86, 500, 240);
        let fine = guide.choose(&plans, Front, Grab, None).expect("refine");
        assert_eq!(coarse.path[0], fine.path[0]);
        assert!((length(fine) / length(coarse) - 0.70).abs() < 0.0001);
        assert_eq!(guide.radius_delta(fine), -2);
        let first = guide.update(Front, fine, false, None, false, delta);
        assert_eq!(first.recovery_steps, 0);
        let retry = guide.choose(&plans, Front, Grab, None).expect("retry");
        assert_eq!(guide.radius_delta(retry), 0);
        assert!((length(retry) / length(fine) - 0.60).abs() < 0.0001);
        let second = guide.update(Front, retry, false, None, false, delta);
        assert_eq!(second.recovery_steps, expected_steps);
        assert_eq!(guide.radius_level(), -2 + expected_steps);
    }
}

#[test]
fn v395_weak_strokes_recover_in_their_own_view_without_disabling_grab() {
    let mut guide = Guidance::new("rostro");
    guide.observe(0.81, 500, 240);
    let front = fixed_frame(Front);
    let side = fixed_frame(Profile);
    let fine = guide.choose(&front, Front, Grab, None).expect("fine");
    let first = guide.update(Front, fine, false, None, true, 0.00029);
    assert_eq!(first.recovery_steps, 0);
    let other = guide
        .choose(&side, Profile, Grab, None)
        .expect("another view");
    // At iou = 0.81 (< 0.86), a fresh view stays in macro radius 0.
    assert_eq!(other.radius_steps, 0);
    // A measurable regression in profile resets the weak Grab streak.
    let strong = guide.update(Profile, other, false, None, false, 0.00341);
    assert_eq!(strong.recovery_steps, 0);
    let retry = guide
        .choose(&front, Front, Grab, None)
        .expect("front retry");
    assert_eq!(retry.zone, fine.zone);
    assert_eq!(retry.radius_steps, -1);
    let weak = guide.update(Front, retry, false, None, true, 0.0);
    assert_eq!(weak.recovery_steps, 0);
    let second = guide
        .choose(&front, Front, Grab, None)
        .expect("second retry");
    let recovered = guide.update(Front, second, false, None, true, 0.0);
    assert_eq!(recovered.recovery_steps, 2);
    assert_eq!(guide.radius_level(), 1);
    assert!(guide.enabled(Grab));
    guide.observe_radius(167);
    guide.observe_radius(135);
    let held = guide
        .choose(&front, Front, Grab, None)
        .expect("after recovery");
    assert_eq!(guide.radius_delta(held), 0);
    assert_eq!(held.radius_steps, 1);
    for b in [Grab, Draw, Clay] {
        guide.unavailable(b);
    }
    assert!(guide.exhausted());
}

#[test]
fn adversarial_v395_test_4_two_silent_strokes_disable_brush_for_session() {
    let mut guide = Guidance::new("busto");
    guide.observe(0.81, 500, 240);
    let plans = fixed_frame(Profile);
    // A sub-threshold response followed by two silent strokes reaches the
    // session-wide limit of three attempts without evidence.
    for (i, delta) in [0.0007, 0.0, 0.0].into_iter().enumerate() {
        let p = guide
            .choose(&plans, Profile, Clay, None)
            .expect("Clay available");
        assert_eq!(guide.radius_delta(p), if i == 1 { -1 } else { 0 });
        let feedback = guide.update(Profile, p, false, None, true, delta);
        assert_eq!(feedback.disabled, i == 2);
        assert_eq!(feedback.recovery_steps, 0);
    }
    assert!(!guide.enabled(Clay));
    assert!(guide.choose(&plans, Profile, Clay, None).is_none());
    for _ in 0..12 {
        let (view, brush, previous) = guide.next();
        assert!(matches!(brush, Grab | Draw));
        let p = guide
            .choose(&plans, view, brush, previous)
            .expect("fallback");
        guide.update(view, p, true, None, false, 0.01);
        assert!(!guide.enabled(Clay));
        assert!(!guide.enabled(SculptBrush::Inflate));
        assert!(!guide.enabled(SculptBrush::Crease));
    }
}
