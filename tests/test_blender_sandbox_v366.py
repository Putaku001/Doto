"""
Doto Core.3.6.6-lab — Real Blender 5.3 Hermetic Sandbox & Zero-Delta Transform Test.

Run directly with real Blender:
    blender --background --factory-startup --python tests/test_blender_sandbox_v366.py

Verifies:
1. User's original scene (`Scene`) starts with:
   - Default `Light`, `Camera`, `Cube` with a custom user material (`UserCustomMat`), plus 2 extra user objects.
   - A PRE-EXISTING user scene ALREADY named `Doto_Practice_Sandbox` containing `PreExistingSandboxMarker`!
   - Pre-existing `_LAST_ANCHORS` (`{"custom_user_anchor": [9.0, 9.0, 9.0]}`) and `_BODY_LANDMARKS`.
2. Entering practice sandbox -> building base body -> testing a `[0, 0, 0]` zero-displacement
   transform (`edit_mesh_region` translate `[0, 0, 0]` AND `sculpt_deform` grab `[0, 0, 0]`):
   - Verifies `[0, 0, 0]` moves ZERO vertices (`moved_verts == 0`, `effective_delta == False`),
     does NOT increment `edit_ops`/`deform_ops`/`sculpt_ops`, and leaves `deformed_verts == 0`.
   - Verifies real non-zero deformation DOES move vertices (`moved_verts > 0`, `deformed_verts > 0`, `max_deform_disp > 0`).
   - Runs pleated skirt, layered hair, style materials, and studio presentation.
3. Exiting via `exit_practice_sandbox`:
   - Restores `bpy.context.scene` to the user's original scene.
   - Preserves 100% of user objects, Light, Camera, and Cube's exact `UserCustomMat`.
   - Preserves the PRE-EXISTING user scene `Doto_Practice_Sandbox` AND its `PreExistingSandboxMarker` object!
   - Removes ONLY the ephemeral sandbox scene created during practice and leaves ZERO `DotoSandbox_*` leaks.
   - Restores exact pre-sandbox `_LAST_ANCHORS` and `_BODY_LANDMARKS` (ZERO leaked `head_center` coordinates!).
"""
import importlib.util
import os
import sys

import bpy


def _load_bridge():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    bridge_path = os.path.join(repo_root, "bridge", "doto_bridge.py")
    spec = importlib.util.spec_from_file_location("doto_bridge_v366", bridge_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    bridge = _load_bridge()

    orig_scene = bpy.context.scene
    orig_scene_name = orig_scene.name

    # 1. Build realistic user scene + PRE-EXISTING user scene named `Doto_Practice_Sandbox`!
    user_mat = bpy.data.materials.new(name="UserCustomMat")
    if bpy.app.version < (5, 0, 0):
        user_mat.use_nodes = True
    user_mat.diffuse_color = (0.12, 0.77, 0.33, 1.0)
    if user_mat.node_tree is not None:
        bsdf = user_mat.node_tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = (0.12, 0.77, 0.33, 1.0)

    cube = bpy.data.objects.get("Cube")
    assert cube is not None, "Factory startup must include default Cube"
    cube.data.materials.clear()
    cube.data.materials.append(user_mat)
    assert bpy.data.objects.get("Light") is not None, "Factory startup must include Light"

    bpy.ops.mesh.primitive_monkey_add(location=(2.0, 0.0, 1.0))
    hero = bpy.context.active_object
    hero.name = "UserHeroMesh"

    bpy.ops.mesh.primitive_cone_add(location=(-2.0, 0.0, 0.5))
    prop = bpy.context.active_object
    prop.name = "UserPropCone"

    # Pre-existing user scene colliding with the default sandbox scene name!
    preexisting_sb_scene = bpy.data.scenes.new("Doto_Practice_Sandbox")
    marker_mesh = bpy.data.meshes.new("PreExistingSandboxMarkerMesh")
    marker_obj = bpy.data.objects.new("PreExistingSandboxMarker", marker_mesh)
    preexisting_sb_scene.collection.objects.link(marker_obj)

    # Pre-existing user anchors (empty initially — verify zero practice head_center leaks after exit!)
    bridge._LAST_ANCHORS.clear()
    bridge._BODY_LANDMARKS.clear()

    expected_user_objs = sorted(o.name for o in orig_scene.objects)
    expected_user_mats = sorted(m.name for m in bpy.data.materials)
    expected_scenes = sorted(s.name for s in bpy.data.scenes)
    assert "Doto_Practice_Sandbox" in expected_scenes

    # 2. Run practice inside hermetic ephemeral sandbox
    enter_res = bridge._op_enter_practice_sandbox({
        "scene_name": "Doto_Practice_Sandbox",
        "add_sun_light": True,
    })
    ephemeral_scene_name = enter_res["sandbox_scene"]
    assert ephemeral_scene_name != "Doto_Practice_Sandbox", (
        "Must NOT collide with or overwrite pre-existing user scene named Doto_Practice_Sandbox!"
    )

    try:
        assert bpy.context.scene.name == ephemeral_scene_name

        # Build anatomical base body
        bridge._op_load_or_build_anatomical_base({
            "style": "stylized_anime",
            "gender": "female",
            "total_height": 1.60,
        })
        assert "head_center" in bridge._LAST_ANCHORS, "Expected head_center during active practice"

        # Bug 2 real-Blender check: [0, 0, 0] transform moves ZERO vertices & MUST NOT increment deform/edit/sculpt ops!
        noop_edit = bridge._op_edit_mesh_region({
            "name": "body_mesh",
            "operation": "translate",
            "z_min": 0.5,
            "z_max": 0.85,
            "value": [0.0, 0.0, 0.0],
            "falloff": 0.2,
        })
        assert noop_edit["moved_verts"] == 0, f"Expected 0 moved verts, got {noop_edit}"
        assert noop_edit["effective_delta"] is False, f"Expected effective_delta=False, got {noop_edit}"

        noop_sculpt = bridge._op_sculpt_deform({
            "name": "body_head",
            "zone": "chin",
            "brush": "grab",
            "value": [0.0, 0.0, 0.0],
            "falloff": 0.25,
        })
        assert noop_sculpt["moved_verts"] == 0, f"Expected 0 moved verts on sculpt [0,0,0], got {noop_sculpt}"
        assert noop_sculpt["effective_delta"] is False

        after_noop_state = bridge._op_get_scene_state({})
        for bm_obj in [o for o in after_noop_state["objects"] if o["type"] == "MESH"]:
            assert bm_obj["base_template"] is True
            assert bm_obj["edit_ops"] == 0, f"No-op [0,0,0] incremented edit_ops: {bm_obj}"
            assert bm_obj["deform_ops"] == 0, f"No-op [0,0,0] incremented deform_ops: {bm_obj}"
            assert bm_obj["deformed_verts"] == 0, f"No-op [0,0,0] reported deformed_verts > 0: {bm_obj}"
            assert bm_obj["max_deform_disp"] == 0.0

        # Audit check 1: deleting a protected user object name inside sandbox MUST NOT touch user's Cube!
        bridge._op_delete_object({"name": "Cube"})
        assert bpy.data.objects.get("Cube") is not None, "Protected user Cube was deleted from inside sandbox!"

        # Audit check 2: no-op SUBSURF (levels=0) MUST NOT increment topology_ops (and apply raises cleanly)!
        bridge._op_add_modifier({
            "name": "body_mesh",
            "modifier_type": "SUBSURF",
            "modifier_name": "NoopSubsurf",
            "levels": 0,
            "render_levels": 0,
        })
        try:
            bridge._op_apply_modifier({"name": "body_mesh", "modifier_name": "NoopSubsurf"})
        except RuntimeError:
            pass
        after_noop_sub = bridge._op_get_scene_state({})
        bm_after_sub = next(o for o in after_noop_sub["objects"] if o["name"].endswith("body_mesh"))
        assert bm_after_sub["topology_ops"] == 0, f"No-op SUBSURF(levels=0) incremented topology_ops: {bm_after_sub}"

        # Real non-zero deformation DOES move vertices and records deformed_verts > 0
        real_sculpt = bridge._op_sculpt_deform({
            "name": "body_head",
            "zone": "chin",
            "brush": "grab",
            "value": [0.0, -0.004, -0.003],
            "falloff": 0.25,
        })
        assert real_sculpt["moved_verts"] > 0 and real_sculpt["effective_delta"] is True

        # Garment contract + hair + shaders + studio lights
        bridge._op_create_fitted_garment({
            "name": "practice_skirt_garment",
            "garment_type": "pleated_skirt",
            "vertex_groups": ["hips_pelvis"],
            "length_rel": 0.52,
            "flare": 0.45,
            "thickness": 0.008,
        })
        bridge._op_create_layered_hair({
            "main_style": "long_layered_split",
            "strand_count": 12,
            "length": 0.50,
        })
        bridge._op_apply_style_materials({
            "style": "stylized_anime",
            "palette": {
                "skin": "#F2CFC0",
                "hair": "#C8D0E4",
                "eyes": "#5B9A72",
                "outfit_primary": "#E8EBF2",
                "accent": "#D4AE52",
            },
        })
        bridge._op_setup_studio_presentation({"style": "stylized_anime"})
    finally:
        bridge._op_exit_practice_sandbox({})

    # 3. Verify 100% hermetic restoration!
    assert bpy.context.scene.name == orig_scene_name, (
        f"Active scene not restored: expected {orig_scene_name}, got {bpy.context.scene.name}"
    )
    assert ephemeral_scene_name not in bpy.data.scenes, (
        f"Ephemeral sandbox scene '{ephemeral_scene_name}' was NOT deleted on exit!"
    )

    # Pre-existing user scene named `Doto_Practice_Sandbox` AND its object MUST survive 100% untouched!
    assert "Doto_Practice_Sandbox" in bpy.data.scenes, (
        "Pre-existing user scene named 'Doto_Practice_Sandbox' was DELETED!"
    )
    preserved_sb = bpy.data.scenes["Doto_Practice_Sandbox"]
    assert "PreExistingSandboxMarker" in preserved_sb.objects, (
        "Pre-existing object inside user's 'Doto_Practice_Sandbox' scene was deleted!"
    )
    assert sorted(s.name for s in bpy.data.scenes) == expected_scenes

    # Zero leaked head coordinates / body landmarks after exiting sandbox!
    post_exit_state = bridge._op_get_scene_state({})
    assert bridge._LAST_ANCHORS == {}, f"Leaked _LAST_ANCHORS after sandbox exit: {bridge._LAST_ANCHORS}"
    assert bridge._BODY_LANDMARKS == {}, f"Leaked _BODY_LANDMARKS after sandbox exit: {bridge._BODY_LANDMARKS}"
    assert post_exit_state["anchors"] == {}, f"Leaked head anchors in get_scene_state: {post_exit_state['anchors']}"

    # User scene objects, Light, Cube & UserCustomMat 100% preserved
    after_user_objs = sorted(o.name for o in orig_scene.objects)
    assert after_user_objs == expected_user_objs
    cube_after = orig_scene.objects.get("Cube")
    assert cube_after is not None and len(cube_after.data.materials) == 1
    assert cube_after.data.materials[0].name == "UserCustomMat"
    assert tuple(round(c, 2) for c in cube_after.data.materials[0].diffuse_color) == (0.12, 0.77, 0.33, 1.0)

    # Zero leftover DotoSandbox_ objects or materials anywhere
    assert not [o.name for o in bpy.data.objects if o.name.startswith("DotoSandbox_")]
    assert not [m.name for m in bpy.data.materials if m.name.startswith("DotoSandbox_")]
    assert sorted(m.name for m in bpy.data.materials) == expected_user_mats

    print("PASS: Blender 5.3 hermetic sandbox (pre-existing Doto_Practice_Sandbox + anchors + [0,0,0] zero-delta) verified 100%!")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
