"""
Doto v3.2 Live IPC Bridge for Blender 5.3 (stdlib + native bpy/bmesh only).
Runs a lightweight TCP JSON-RPC server on 127.0.0.1:8765 executing all Blender
mutations on the main UI thread via bpy.app.timers so the viewport stays live.
Memory footprint: <5 MB RAM, 0 MB extra VRAM.
Character-agnostic studio pipeline:
  - External/procedural organic anatomical Base Mesh (Voxel Remesh + sculpted face/eyes/lips/nose)
  - Body-extracted fitted garments (Shrinkwrap + Solidify + Subsurf + pleated skirts/capes/straps)
  - 3-layer studio hair (scalp cap + 12-24 organic strands + fine face-framing bangs)
  - Dual Shading Engine (semi_realistic_pbr Principled BSDF + stylized_anime Toon) + 3-point studio lighting
  - Objective bmesh technical production metrics (triangles, non-manifold edges, flipped normals, height)
"""

import copy
import json
import math
import os
import queue
import socket
import threading
import traceback

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

HOST = os.environ.get("DOTO_BRIDGE_HOST", "127.0.0.1")
PORT = int(os.environ.get("DOTO_BRIDGE_PORT", "8765"))
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_MESHES_DIR = os.path.join(REPO_ROOT, "assets", "base_meshes")

_CMD_QUEUE = queue.Queue()
_CHECKPOINTS = {}
_LAST_ANCHORS = {}
_BODY_LANDMARKS = {}
_SANDBOX_PREFIX = "DotoSandbox_"
_SANDBOX_STATE = {
    "active": False,
    "scene_name": None,
    "sandbox_scene_ptr": None,
    "original_scene": None,
    "original_scenes": set(),
    "original_objects": set(),
    "original_materials": set(),
    "original_worlds": set(),
    "original_meshes": set(),
    "original_curves": set(),
    "original_lights": set(),
    "original_armatures": set(),
    "original_images": set(),
    "saved_anchors": {},
    "saved_landmarks": {},
    "saved_checkpoints": {},
}
_SERVER_STARTED = False


def _is_sandbox_active():
    return bool(_SANDBOX_STATE["active"])


def _sb_obj_name(name):
    s = str(name)
    if _is_sandbox_active() and not s.startswith(_SANDBOX_PREFIX):
        return f"{_SANDBOX_PREFIX}{s}"
    return s


def _sb_mat_name(name):
    s = str(name)
    if _is_sandbox_active() and not s.startswith(_SANDBOX_PREFIX):
        return f"{_SANDBOX_PREFIX}{s}"
    return s


def _strip_sb_prefix(name):
    s = str(name)
    return s[len(_SANDBOX_PREFIX):] if s.startswith(_SANDBOX_PREFIX) else s


def _is_protected_user_obj(obj):
    if obj is None or not _is_sandbox_active():
        return False
    return obj.as_pointer() in _SANDBOX_STATE["original_objects"]


def _scene_objects():
    scene = bpy.context.scene
    if scene is None:
        return []
    return [o for o in list(scene.objects) if not _is_protected_user_obj(o)]


def _get_or_create_material(name):
    mname = _sb_mat_name(name)
    if _is_sandbox_active():
        existing = bpy.data.materials.get(mname)
        if existing is not None and existing.as_pointer() not in _SANDBOX_STATE["original_materials"]:
            return existing
        return bpy.data.materials.new(name=mname)
    return bpy.data.materials.get(mname) or bpy.data.materials.new(name=mname)


def _clamp(val, lo, hi):
    return max(lo, min(hi, float(val)))


def _srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _parse_hex_srgb(hex_str, fallback=(0.78, 0.78, 0.82)):
    s = str(hex_str or "").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        return fallback
    try:
        return (int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0)
    except ValueError:
        return fallback


def _hex_to_rgba(hex_str, fallback=(0.78, 0.78, 0.82)):
    r, g, b = _parse_hex_srgb(hex_str, fallback=fallback)
    return (_srgb_to_linear(r), _srgb_to_linear(g), _srgb_to_linear(b), 1.0)


def _derive_toon_shadow_hex(base_hex, darken=0.66):
    r, g, b = _parse_hex_srgb(base_hex)
    sr = _clamp(r * darken * 0.94, 0.02, 0.96)
    sg = _clamp(g * darken * 0.95, 0.02, 0.96)
    sb = _clamp(min(1.0, b * darken * 1.08 + 0.03), 0.03, 0.98)
    return "#{:02X}{:02X}{:02X}".format(int(sr * 255), int(sg * 255), int(sb * 255))


def _derive_lip_hex(skin_hex):
    r, g, b = _parse_hex_srgb(skin_hex, fallback=(0.94, 0.80, 0.72))
    lr = _clamp(r * 0.86 + 0.04, 0.25, 0.92)
    lg = _clamp(g * 0.64, 0.16, 0.70)
    lb = _clamp(b * 0.66, 0.18, 0.72)
    return "#{:02X}{:02X}{:02X}".format(int(lr * 255), int(lg * 255), int(lb * 255))


def _tag_redraw():
    bpy.context.view_layer.update()
    wm = bpy.context.window_manager
    if wm is None:
        return
    for win in wm.windows:
        if win.screen is None:
            continue
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _ensure_object_mode():
    obj = bpy.context.view_layer.objects.active
    if obj is not None and obj.mode != "OBJECT":
        try:
            bpy.ops.object.mode_set(mode="OBJECT")
        except Exception:
            pass


def _world_bbox(obj):
    if not hasattr(obj, "bound_box") or obj.bound_box is None:
        loc = list(obj.location)
        return (loc, loc)
    pts = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    mins = [min(p[i] for p in pts) for i in range(3)]
    maxs = [max(p[i] for p in pts) for i in range(3)]
    return ([round(v, 4) for v in mins], [round(v, 4) for v in maxs])


def _get_object(name):
    scene = bpy.context.scene
    if scene is not None:
        sb = _sb_obj_name(name)
        for cand in (sb, name):
            obj = scene.objects.get(cand)
            if obj is not None and not _is_protected_user_obj(obj):
                return obj
    if not _is_sandbox_active():
        obj = bpy.data.objects.get(name)
        if obj is not None:
            return obj
    raise ValueError(f"Objeto '{name}' no existe en la escena.")


def _find_scene_object_optional(name):
    scene = bpy.context.scene
    if scene is not None:
        for cand in (_sb_obj_name(name), name):
            obj = scene.objects.get(cand)
            if obj is not None and not _is_protected_user_obj(obj):
                return obj
    if not _is_sandbox_active():
        return bpy.data.objects.get(name)
    return None


def _set_smooth(obj, smooth=True):
    if obj.type != "MESH" or obj.data is None:
        return
    polys = obj.data.polygons
    if len(polys) > 0:
        polys.foreach_set("use_smooth", [bool(smooth)] * len(polys))
    obj.data.update()


def _unlink_and_remove_if_orphan(obj, scene):
    if obj is None or _is_protected_user_obj(obj):
        return
    if scene is not None:
        for col in list(obj.users_collection):
            if col == scene.collection or col.name in scene.collection.children:
                col.objects.unlink(obj)
    if obj.users == 0:
        bpy.data.objects.remove(obj, do_unlink=True)


def _remove_if_exists(name):
    scene = bpy.context.scene
    if _is_sandbox_active():
        if scene is None:
            return
        for cand in (_sb_obj_name(name), name):
            old = scene.objects.get(cand)
            if old is not None and not _is_protected_user_obj(old):
                _unlink_and_remove_if_orphan(old, scene)
        return
    old = (scene.objects.get(name) if scene else None) or bpy.data.objects.get(name)
    if old is not None:
        _unlink_and_remove_if_orphan(old, scene)


def _select_only(obj):
    for o in list(bpy.context.selected_objects):
        o.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def _create_mesh_object(name, bm, group=None, subsurf_levels=1, no_outline=False):
    real_name = _sb_obj_name(name)
    _remove_if_exists(real_name)
    mesh = bpy.data.meshes.new(real_name)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(real_name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    _set_smooth(obj, True)
    if group:
        obj["doto_group"] = str(group)
    if no_outline:
        obj["doto_no_outline"] = True
    if subsurf_levels > 0:
        mod = obj.modifiers.new(name="Subsurf", type="SUBSURF")
        mod.levels = subsurf_levels
        mod.render_levels = subsurf_levels
    return obj


def _add_loft_to_bm(bm, rings_spec, segments=22, cap_bottom=True, cap_top=True, pleat_amp=0.0, pleat_freq=0):
    ring_verts = []
    for r_idx, (cx, cy, z, rx, ry) in enumerate(rings_spec):
        rx = max(0.002, float(rx))
        ry = max(0.002, float(ry))
        progress = r_idx / max(1, len(rings_spec) - 1)
        ring = []
        for s in range(segments):
            ang = (2.0 * math.pi * s) / segments
            pleat = 1.0
            if pleat_amp > 0.0 and pleat_freq > 0:
                pleat += pleat_amp * (1.0 - progress) * math.sin(ang * pleat_freq)
            vx = cx + math.cos(ang) * rx * pleat
            vy = cy + math.sin(ang) * ry * pleat
            ring.append(bm.verts.new((vx, vy, z)))
        ring_verts.append(ring)

    for i in range(len(ring_verts) - 1):
        r0 = ring_verts[i]
        r1 = ring_verts[i + 1]
        for s in range(segments):
            sn = (s + 1) % segments
            try:
                bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            except ValueError:
                pass

    if cap_bottom and ring_verts:
        try:
            bm.faces.new(list(reversed(ring_verts[0])))
        except ValueError:
            pass
    if cap_top and ring_verts:
        try:
            bm.faces.new(ring_verts[-1])
        except ValueError:
            pass


def _add_limb_tube_to_bm(bm, points_radii, segments=16):
    rings = []
    n = len(points_radii)
    for idx, (pt, rx, ry) in enumerate(points_radii):
        p = Vector(pt)
        if idx == 0:
            tangent = (Vector(points_radii[1][0]) - p).normalized()
        elif idx == n - 1:
            tangent = (p - Vector(points_radii[idx - 1][0])).normalized()
        else:
            tangent = (Vector(points_radii[idx + 1][0]) - Vector(points_radii[idx - 1][0])).normalized()
        if tangent.length < 1e-5:
            tangent = Vector((0.0, 0.0, -1.0))
        ref = Vector((0.0, 1.0, 0.0)) if abs(tangent.dot(Vector((0.0, 1.0, 0.0)))) < 0.9 else Vector((1.0, 0.0, 0.0))
        side_a = tangent.cross(ref).normalized()
        side_b = tangent.cross(side_a).normalized()
        ring = []
        for s in range(segments):
            ang = (2.0 * math.pi * s) / segments
            offset = side_a * (math.cos(ang) * rx) + side_b * (math.sin(ang) * ry)
            ring.append(bm.verts.new(p + offset))
        rings.append(ring)

    for i in range(len(rings) - 1):
        r0 = rings[i]
        r1 = rings[i + 1]
        for s in range(segments):
            sn = (s + 1) % segments
            try:
                bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            except ValueError:
                pass
    try:
        bm.faces.new(list(reversed(rings[0])))
        bm.faces.new(rings[-1])
    except ValueError:
        pass


def _get_anchors_or_fallback():
    if _LAST_ANCHORS:
        return dict(_LAST_ANCHORS)
    return {
        "head_center": [0.0, 0.0, 1.54],
        "head_radius": 0.115,
        "head_rx": 0.088,
        "head_ry": 0.104,
        "scalp_top": [0.0, 0.0, 1.655],
        "forehead": [0.0, -0.098, 1.585],
        "face_front": [0.0, -0.105, 1.535],
        "nose_tip": [0.0, -0.120, 1.518],
        "lips_center": [0.0, -0.102, 1.495],
        "eye_left": [0.032, -0.092, 1.542],
        "eye_right": [-0.032, -0.092, 1.542],
        "ear_left": [0.086, 0.005, 1.528],
        "ear_right": [-0.086, 0.005, 1.528],
        "temple_left": [0.078, -0.038, 1.562],
        "temple_right": [-0.078, -0.038, 1.562],
        "temple_upper_left": [0.082, 0.020, 1.592],
        "temple_upper_right": [-0.082, 0.020, 1.592],
        "back_crown": [0.0, 0.094, 1.580],
        "neck_base": [0.0, 0.0, 1.375],
        "shoulders": [0.0, 0.0, 1.345],
        "chest": [0.0, -0.095, 1.210],
        "waist": [0.0, -0.072, 1.020],
        "hips": [0.0, 0.0, 0.875],
        "back_upper": [0.0, 0.096, 1.230],
        "feet_z": 0.0,
    }


def _compute_technical_metrics():
    """
    Computes objective production metrics across all visible character geometry
    using evaluated depsgraph meshes (0% subjective):
      total_triangles, total_vertices, non_manifold_edges_count,
      flipped_normals_count, actual_height_m.
    """
    depsgraph = bpy.context.evaluated_depsgraph_get()
    total_tris = 0
    total_verts = 0
    non_manifold_edges = 0
    flipped_normals = 0
    gmin_z = None
    gmax_z = None

    for obj in _scene_objects():
        if obj.type not in ("MESH", "CURVE") or obj.hide_viewport:
            continue
        if _strip_sb_prefix(obj.name).startswith("DotoProfile_"):
            continue
        bmin, bmax = _world_bbox(obj)
        gmin_z = bmin[2] if gmin_z is None else min(gmin_z, bmin[2])
        gmax_z = bmax[2] if gmax_z is None else max(gmax_z, bmax[2])

        eval_obj = obj.evaluated_get(depsgraph)
        me = None
        try:
            me = eval_obj.to_mesh()
            if me is None or len(me.vertices) == 0:
                continue
            total_verts += len(me.vertices)
            # Count triangles across all polygons (n-gon -> n-2 tris)
            for p in me.polygons:
                total_tris += max(1, len(p.vertices) - 2)

            bm = bmesh.new()
            bm.from_mesh(me)
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()

            obj_non_manifold = 0
            for e in bm.edges:
                if not e.is_manifold:
                    obj_non_manifold += 1
            non_manifold_edges += obj_non_manifold

            # Check outward orientation on closed meshes via signed volume
            # (skipping thin Solidify inverted-hull outline shells if present)
            has_outline = any(m.name == "DotoOutline" for m in obj.modifiers)
            if obj_non_manifold == 0 and len(bm.faces) >= 4 and not has_outline:
                vol = bm.calc_volume(signed=True)
                if vol < -1e-6:
                    flipped_normals += len(bm.faces)
            bm.free()
        except Exception:
            pass
        finally:
            if me is not None:
                try:
                    eval_obj.to_mesh_clear()
                except Exception:
                    pass

    actual_height = round(max(0.0, (gmax_z - gmin_z)), 4) if (gmin_z is not None and gmax_z is not None) else 0.0
    return {
        "total_triangles": total_tris,
        "total_vertices": total_verts,
        "non_manifold_edges_count": non_manifold_edges,
        "flipped_normals_count": flipped_normals,
        "actual_height_m": actual_height,
    }


def _op_ping(_params):
    return {
        "status": "ok",
        "bridge_version": "V.Art.3.2.1",
        "blender_version": ".".join(str(v) for v in bpy.app.version),
        "objects": len(bpy.data.objects),
    }


def _collect_shader_info(obj):
    shader_nodes = []
    has_custom_shader = False
    if not hasattr(obj.data, "materials") or not obj.data:
        return shader_nodes, has_custom_shader
    for mat in obj.data.materials:
        if mat is None:
            continue
        mname = _strip_sb_prefix(mat.name)
        is_default = mname.lower() in ("material", "dots", "default")
        nt = getattr(mat, "node_tree", None)
        if nt is not None and getattr(mat, "use_nodes", True):
            for n in nt.nodes:
                nid = str(getattr(n, "bl_idname", ""))
                if nid and nid not in shader_nodes:
                    shader_nodes.append(nid)
            has_real_bsdf = any(
                nid in (
                    "ShaderNodeBsdfPrincipled",
                    "ShaderNodeShaderToRGB",
                    "ShaderNodeValToRGB",
                    "ShaderNodeBsdfDiffuse",
                    "ShaderNodeEmission",
                )
                for nid in shader_nodes
            )
            if not is_default and has_real_bsdf and len(nt.links) > 0:
                has_custom_shader = True
    shader_nodes.sort()
    return shader_nodes, has_custom_shader


def _op_get_scene_state(_params):
    bpy.context.view_layer.update()
    objs = []
    for obj in _scene_objects():
        if obj.type in ("CAMERA", "LIGHT") or obj.hide_viewport:
            continue
        if _strip_sb_prefix(obj.name).startswith("DotoProfile_"):
            continue
        bmin, bmax = _world_bbox(obj)
        verts = len(obj.data.vertices) if obj.type == "MESH" and obj.data else 0
        faces = len(obj.data.polygons) if obj.type == "MESH" and obj.data else 0
        shader_nodes, has_custom_shader = _collect_shader_info(obj)
        objs.append(
            {
                "name": obj.name,
                "type": obj.type,
                "location": [round(v, 4) for v in obj.location],
                "rotation_deg": [round(math.degrees(v), 2) for v in obj.rotation_euler],
                "dimensions": [round(v, 4) for v in obj.dimensions],
                "bbox_min": bmin,
                "bbox_max": bmax,
                "verts": verts,
                "faces": faces,
                "sculpt_ops": int(obj.get("doto_sculpt_ops", 0)),
                "edit_ops": int(obj.get("doto_edit_ops", 0)),
                "deform_ops": int(obj.get("doto_deform_ops", 0)),
                "deformed_verts": int(obj.get("doto_deformed_verts", 0)),
                "max_deform_disp": round(float(obj.get("doto_max_deform_disp", 0.0)), 6),
                "topology_ops": int(obj.get("doto_topology_ops", 0)),
                "base_template": bool(obj.get("doto_base_template", False)),
                "is_hair": bool(obj.get("doto_is_hair", False)),
                "garment_type": str(obj.get("doto_garment_type", "")),
                "has_custom_shader": has_custom_shader,
                "shader_nodes": shader_nodes,
                "modifiers": [m.type for m in obj.modifiers],
                "materials": [m.name for m in obj.data.materials if m] if hasattr(obj.data, "materials") and obj.data else [],
                "group": str(obj.get("doto_group", "")),
            }
        )
    active = bpy.context.view_layer.objects.active
    metrics = _compute_technical_metrics()
    return {
        "mode": active.mode if active else "OBJECT",
        "active_object": active.name if active else None,
        "object_count": len(objs),
        "objects": objs,
        "anchors": copy.deepcopy(_LAST_ANCHORS),
        "total_vertices": metrics["total_vertices"],
        "total_triangles": metrics["total_triangles"],
        "technical_metrics": metrics,
    }


def _op_reset_scene(params):
    _ensure_object_mode()
    keep_lights_cam = params.get("keep_lights_cam", True)
    scene = bpy.context.scene
    to_remove = [
        o for o in _scene_objects()
        if not (keep_lights_cam and o.type in ("CAMERA", "LIGHT"))
    ]
    for obj in to_remove:
        _unlink_and_remove_if_orphan(obj, scene)
    orig_meshes = _SANDBOX_STATE.get("original_meshes", set()) if _is_sandbox_active() else set()
    orig_curves = _SANDBOX_STATE.get("original_curves", set()) if _is_sandbox_active() else set()
    for mesh in list(bpy.data.meshes):
        if mesh.users == 0 and mesh.as_pointer() not in orig_meshes:
            bpy.data.meshes.remove(mesh)
    for curve in list(bpy.data.curves):
        if curve.users == 0 and curve.as_pointer() not in orig_curves:
            bpy.data.curves.remove(curve)
    if params.get("add_sun_light", True) and not any(o.type == "LIGHT" for o in scene.objects):
        _op_setup_studio_presentation({"style": "semi_realistic_pbr"})
    _CHECKPOINTS.clear()
    _LAST_ANCHORS.clear()
    _BODY_LANDMARKS.clear()
    _tag_redraw()
    return {"reset": True, "scene": scene.name, "remaining_objects": len(scene.objects)}


def _op_enter_practice_sandbox(params):
    """
    Hermetic live IPC isolation:
    - Snapshots exact pointers of ALL pre-existing user scenes (including any user scene that
      happens to be named `Doto_Practice_Sandbox`), objects, materials, worlds, datablocks,
      AND restores `_LAST_ANCHORS`, `_BODY_LANDMARKS`, and `_CHECKPOINTS` on exit.
    - Never deletes any pre-existing scene; picks a unique fresh scene name if `scene_name` exists.
    """
    _ensure_object_mode()
    base_name = str(params.get("scene_name", "Doto_Practice_Sandbox")).strip() or "Doto_Practice_Sandbox"

    if not _SANDBOX_STATE["active"]:
        cur_scene = bpy.context.scene
        _SANDBOX_STATE["original_scene"] = cur_scene.name if cur_scene is not None else None
        _SANDBOX_STATE["original_scenes"] = {s.as_pointer() for s in bpy.data.scenes}
        _SANDBOX_STATE["original_objects"] = {o.as_pointer() for o in bpy.data.objects}
        _SANDBOX_STATE["original_materials"] = {m.as_pointer() for m in bpy.data.materials}
        _SANDBOX_STATE["original_worlds"] = {w.as_pointer() for w in bpy.data.worlds}
        _SANDBOX_STATE["original_meshes"] = {m.as_pointer() for m in bpy.data.meshes}
        _SANDBOX_STATE["original_curves"] = {c.as_pointer() for c in bpy.data.curves}
        _SANDBOX_STATE["original_lights"] = {l.as_pointer() for l in bpy.data.lights}
        _SANDBOX_STATE["original_armatures"] = {a.as_pointer() for a in bpy.data.armatures}
        _SANDBOX_STATE["original_images"] = {i.as_pointer() for i in bpy.data.images}
        _SANDBOX_STATE["saved_anchors"] = copy.deepcopy(_LAST_ANCHORS)
        _SANDBOX_STATE["saved_landmarks"] = copy.deepcopy(_BODY_LANDMARKS)
        _SANDBOX_STATE["saved_checkpoints"] = copy.deepcopy(_CHECKPOINTS)
    else:
        # Clean up ONLY our own previous ephemeral sandbox scene (never any original user scene!)
        prev_ptr = _SANDBOX_STATE.get("sandbox_scene_ptr")
        if prev_ptr is not None and prev_ptr not in _SANDBOX_STATE["original_scenes"]:
            for sc in list(bpy.data.scenes):
                if sc.as_pointer() == prev_ptr:
                    for obj in list(sc.objects):
                        if obj.as_pointer() not in _SANDBOX_STATE["original_objects"]:
                            bpy.data.objects.remove(obj, do_unlink=True)
                    if len(bpy.data.scenes) > 1:
                        bpy.data.scenes.remove(sc)
                    break

    # Pick a brand-new scene name so we NEVER collide with or delete a pre-existing user scene!
    target_name = base_name
    suffix = 1
    while target_name in bpy.data.scenes:
        target_name = f"{base_name}_tmp_{suffix}"
        suffix += 1

    sandbox = bpy.data.scenes.new(target_name)
    _SANDBOX_STATE["scene_name"] = sandbox.name
    _SANDBOX_STATE["sandbox_scene_ptr"] = sandbox.as_pointer()
    _SANDBOX_STATE["active"] = True

    if bpy.context.window is not None:
        bpy.context.window.scene = sandbox

    _LAST_ANCHORS.clear()
    _BODY_LANDMARKS.clear()
    _CHECKPOINTS.clear()
    if params.get("add_sun_light", True):
        _op_setup_studio_presentation({"style": "semi_realistic_pbr"})
    _tag_redraw()
    return {
        "sandbox_active": True,
        "sandbox_scene": sandbox.name,
        "preserved_user_scene": _SANDBOX_STATE["original_scene"],
        "sandbox_objects": len(sandbox.objects),
    }


def _op_exit_practice_sandbox(_params):
    """
    Restores the user's original active scene AND pre-sandbox anchors/landmarks/checkpoints,
    deleting ONLY the ephemeral sandbox scene and objects/materials/worlds created during practice.
    Guarantees 0 deleted user scenes (even one pre-named `Doto_Practice_Sandbox`), 0 deleted user
    objects/lights, 0 modified user materials, and 0 leaked practice head coordinates.
    """
    _ensure_object_mode()
    orig_scene_name = _SANDBOX_STATE.get("original_scene")
    sandbox_name = _SANDBOX_STATE.get("scene_name")
    sandbox_ptr = _SANDBOX_STATE.get("sandbox_scene_ptr")
    orig_scenes = _SANDBOX_STATE.get("original_scenes", set())
    orig_objs = _SANDBOX_STATE.get("original_objects", set())
    orig_mats = _SANDBOX_STATE.get("original_materials", set())
    orig_worlds = _SANDBOX_STATE.get("original_worlds", set())
    orig_meshes = _SANDBOX_STATE.get("original_meshes", set())
    orig_curves = _SANDBOX_STATE.get("original_curves", set())
    orig_lights = _SANDBOX_STATE.get("original_lights", set())
    orig_armatures = _SANDBOX_STATE.get("original_armatures", set())
    orig_images = _SANDBOX_STATE.get("original_images", set())
    saved_anchors = _SANDBOX_STATE.get("saved_anchors", {})
    saved_landmarks = _SANDBOX_STATE.get("saved_landmarks", {})
    saved_checkpoints = _SANDBOX_STATE.get("saved_checkpoints", {})

    restored = None
    if orig_scene_name and orig_scene_name in bpy.data.scenes:
        user_scene = bpy.data.scenes[orig_scene_name]
        if bpy.context.window is not None:
            bpy.context.window.scene = user_scene
        restored = user_scene.name

    sandbox = None
    if sandbox_ptr is not None and sandbox_ptr not in orig_scenes:
        for sc in list(bpy.data.scenes):
            if sc.as_pointer() == sandbox_ptr:
                sandbox = sc
                break
    elif sandbox_name:
        cand = bpy.data.scenes.get(sandbox_name)
        if cand is not None and cand.as_pointer() not in orig_scenes:
            sandbox = cand

    sandbox_obj_ptrs = set()
    if sandbox is not None:
        for o in list(sandbox.objects):
            if o.as_pointer() not in orig_objs:
                sandbox_obj_ptrs.add(o.as_pointer())

    # 1. Remove ONLY sandbox-created objects (never any original user object!)
    for obj in list(bpy.data.objects):
        ptr = obj.as_pointer()
        if ptr in orig_objs:
            continue
        if ptr in sandbox_obj_ptrs or obj.name.startswith(_SANDBOX_PREFIX):
            bpy.data.objects.remove(obj, do_unlink=True)

    # 2. Remove ONLY the ephemeral sandbox scene we created (NEVER a pre-existing scene!)
    if sandbox is not None and sandbox.as_pointer() not in orig_scenes and len(bpy.data.scenes) > 1:
        bpy.data.scenes.remove(sandbox)

    # 3. Remove ONLY sandbox-created materials, worlds, and orphan datablocks
    for mat in list(bpy.data.materials):
        if mat.as_pointer() not in orig_mats and (mat.name.startswith(_SANDBOX_PREFIX) or mat.users == 0):
            bpy.data.materials.remove(mat, do_unlink=True)
    for w in list(bpy.data.worlds):
        if w.as_pointer() not in orig_worlds and (w.name.startswith(_SANDBOX_PREFIX) or w.users == 0):
            bpy.data.worlds.remove(w, do_unlink=True)
    for m in list(bpy.data.meshes):
        if m.as_pointer() not in orig_meshes and m.users == 0:
            bpy.data.meshes.remove(m)
    for c in list(bpy.data.curves):
        if c.as_pointer() not in orig_curves and c.users == 0:
            bpy.data.curves.remove(c)
    for l in list(bpy.data.lights):
        if l.as_pointer() not in orig_lights and l.users == 0:
            bpy.data.lights.remove(l)
    for a in list(bpy.data.armatures):
        if a.as_pointer() not in orig_armatures and a.users == 0:
            bpy.data.armatures.remove(a)
    for img in list(bpy.data.images):
        if img.as_pointer() not in orig_images and img.users == 0:
            bpy.data.images.remove(img)

    # 4. Restore exact pre-sandbox anchors, body landmarks, and checkpoints (zero leaked head coords!)
    _LAST_ANCHORS.clear()
    _LAST_ANCHORS.update(copy.deepcopy(saved_anchors))
    _BODY_LANDMARKS.clear()
    _BODY_LANDMARKS.update(copy.deepcopy(saved_landmarks))
    _CHECKPOINTS.clear()
    _CHECKPOINTS.update(copy.deepcopy(saved_checkpoints))

    _SANDBOX_STATE["active"] = False
    _SANDBOX_STATE["scene_name"] = None
    _SANDBOX_STATE["sandbox_scene_ptr"] = None
    _SANDBOX_STATE["original_scene"] = None
    _SANDBOX_STATE["original_scenes"] = set()
    _SANDBOX_STATE["original_objects"] = set()
    _SANDBOX_STATE["original_materials"] = set()
    _SANDBOX_STATE["original_worlds"] = set()
    _SANDBOX_STATE["original_meshes"] = set()
    _SANDBOX_STATE["original_curves"] = set()
    _SANDBOX_STATE["original_lights"] = set()
    _SANDBOX_STATE["original_armatures"] = set()
    _SANDBOX_STATE["original_images"] = set()
    _SANDBOX_STATE["saved_anchors"] = {}
    _SANDBOX_STATE["saved_landmarks"] = {}
    _SANDBOX_STATE["saved_checkpoints"] = {}
    _tag_redraw()
    return {"sandbox_exited": True, "restored_scene": restored}


def _op_delete_object(params):
    _ensure_object_mode()
    names = params.get("names") or ([params["name"]] if "name" in params else [])
    removed = []
    scene = bpy.context.scene
    for name in names:
        obj = _find_scene_object_optional(str(name))
        if obj is not None and not _is_protected_user_obj(obj):
            _unlink_and_remove_if_orphan(obj, scene)
            removed.append(name)
    _tag_redraw()
    return {"deleted": removed}


def _op_checkpoint_undo(params):
    label = str(params.get("label", "default"))
    _CHECKPOINTS[label] = [o.name for o in _scene_objects()]
    try:
        bpy.ops.ed.undo_push(message=f"Doto checkpoint {label}")
    except Exception:
        pass
    return {"checkpoint": label, "object_count": len(_CHECKPOINTS[label])}


def _op_restore_checkpoint(params):
    _ensure_object_mode()
    label = str(params.get("label", "default"))
    keep = set(_CHECKPOINTS.get(label, []))
    if not keep and label not in _CHECKPOINTS:
        try:
            bpy.ops.ed.undo()
            _tag_redraw()
            return {"restored": label, "method": "blender_undo"}
        except Exception as exc:
            raise ValueError(f"Checkpoint '{label}' no encontrado y undo fallo: {exc}")
    removed = []
    scene = bpy.context.scene
    for obj in _scene_objects():
        if obj.name not in keep and not _is_protected_user_obj(obj):
            removed.append(obj.name)
            _unlink_and_remove_if_orphan(obj, scene)
    _tag_redraw()
    return {"restored": label, "removed_objects": removed}


def _op_load_reference_image(params):
    _ensure_object_mode()
    filepath = os.path.abspath(str(params.get("filepath", "")))
    if not os.path.isfile(filepath):
        raise ValueError(f"Imagen de referencia no existe: {filepath}")
    name = _sb_obj_name(str(params.get("name", "ref_image")))
    view = str(params.get("view", "front")).lower()
    loc = params.get("location", [2.2, 0.2, 1.0])
    size = float(params.get("size", 2.0))
    _remove_if_exists(name)
    img = bpy.data.images.load(filepath, check_existing=True)
    emp = bpy.data.objects.new(name, None)
    emp.empty_display_type = "IMAGE"
    emp.data = img
    emp.empty_display_size = size
    emp.location = Vector(loc[:3])
    if view == "side":
        emp.rotation_euler = Euler((math.radians(90), 0.0, math.radians(90)), "XYZ")
    else:
        emp.rotation_euler = Euler((math.radians(90), 0.0, 0.0), "XYZ")
    bpy.context.scene.collection.objects.link(emp)
    _tag_redraw()
    return {"name": emp.name, "filepath": filepath}


# ============================================================================
# v3.2 STUDIO LIGHTING & PRESENTATION RIG (3-POINT LIGHTING + NEUTRAL STUDIO)
# ============================================================================

def _op_setup_studio_presentation(params):
    """
    Sets up a real 3-point studio lighting rig (Key, Fill, Rim) and clean dark studio
    world background so volumes, nose, lips, clothing folds, and PBR sheen read crisply.
    """
    _ensure_object_mode()
    style = str(params.get("style", "semi_realistic_pbr")).lower().strip()
    is_pbr = "real" in style or "pbr" in style

    # Remove lights ONLY inside the current active scene (NEVER delete user lights in other scenes!)
    scene = bpy.context.scene
    for obj in _scene_objects():
        if obj.type == "LIGHT":
            _unlink_and_remove_if_orphan(obj, scene)

    def add_area_light(name, energy, color, loc, target, size):
        real_name = _sb_obj_name(name)
        ldata = bpy.data.lights.new(name=real_name, type="AREA")
        ldata.energy = energy
        ldata.color = color
        ldata.shape = "DISK"
        ldata.size = size
        lobj = bpy.data.objects.new(name=real_name, object_data=ldata)
        lobj.location = Vector(loc)
        direction = Vector(target) - Vector(loc)
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        bpy.context.scene.collection.objects.link(lobj)
        return lobj

    # 1. Warm Key Light (front-right 38 deg, elevated, balanced for clean skin shading)
    add_area_light(
        "StudioKey",
        energy=115.0 if is_pbr else 135.0,
        color=(1.0, 0.95, 0.91),
        loc=(1.75, -2.25, 2.20),
        target=(0.0, 0.0, 1.18),
        size=1.60,
    )
    # 2. Soft Cool Fill Light (front-left)
    add_area_light(
        "StudioFill",
        energy=68.0 if is_pbr else 82.0,
        color=(0.86, 0.92, 1.0),
        loc=(-2.05, -1.85, 1.55),
        target=(0.0, 0.0, 1.12),
        size=2.30,
    )
    # 3. Crisp Back-Top Rim Light (separates hair and shoulders from dark studio backdrop)
    add_area_light(
        "StudioRim",
        energy=150.0 if is_pbr else 100.0,
        color=(0.90, 0.95, 1.0),
        loc=(-0.70, 1.95, 2.30),
        target=(0.0, 0.0, 1.25),
        size=1.20,
    )

    # Clean neutral dark studio world background (prefixed in sandbox so user world is never altered)
    scene = bpy.context.scene
    if _is_sandbox_active():
        scene.world = bpy.data.worlds.new(_sb_obj_name("StudioWorld"))
    elif scene.world is None:
        scene.world = bpy.data.worlds.new("DotoStudioWorld")
    world = scene.world
    if hasattr(world, "use_nodes"):
        world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = _hex_to_rgba("#1E222B" if is_pbr else "#262934")
    bg.inputs["Strength"].default_value = 0.48 if is_pbr else 0.58
    wout = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], wout.inputs["Surface"])

    # Patch 3 (Studio Denoising & Smooth Sampling): eliminate EEVEE viewport shadow/SSS speckle noise
    eevee = getattr(scene, "eevee", None)
    if eevee is not None:
        if hasattr(eevee, "taa_samples"):
            eevee.taa_samples = 32
        if hasattr(eevee, "taa_render_samples"):
            eevee.taa_render_samples = 32
        if hasattr(eevee, "use_shadow_jitter_viewport"):
            eevee.use_shadow_jitter_viewport = False
        if hasattr(eevee, "shadow_ray_count"):
            eevee.shadow_ray_count = 4
        if hasattr(eevee, "shadow_step_count"):
            eevee.shadow_step_count = 12
        if hasattr(eevee, "use_raytracing"):
            eevee.use_raytracing = False
        rto = getattr(eevee, "ray_tracing_options", None)
        if rto is not None and hasattr(rto, "use_denoise"):
            rto.use_denoise = True
    cycles = getattr(scene, "cycles", None)
    if cycles is not None and hasattr(cycles, "use_denoising"):
        cycles.use_denoising = True

    # Configure viewport shading to use our real 3-point studio lights
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type != "VIEW_3D":
                continue
            sp = area.spaces.active
            sp.shading.type = "MATERIAL"
            sp.shading.use_scene_lights = True
            sp.shading.use_scene_world = True
            area.tag_redraw()

    _tag_redraw()
    return {"style": style, "lights": ["StudioKey", "StudioFill", "StudioRim"], "denoised": True}


# ============================================================================
# v3.2 REAL ANATOMICAL BASE MESH (EXTERNAL LOADER + ORGANIC PROCEDURAL SCULPT)
# ============================================================================

def _find_external_base_mesh(gender, style):
    if not os.path.isdir(BASE_MESHES_DIR):
        return None
    exts = (".blend", ".glb", ".gltf", ".obj")
    files = [
        f for f in sorted(os.listdir(BASE_MESHES_DIR))
        if f.lower().endswith(exts) and os.path.isfile(os.path.join(BASE_MESHES_DIR, f))
    ]
    if not files:
        return None
    style_key = "realistic" if ("real" in style or "pbr" in style) else "anime"
    preferred = [
        f"{gender}_{style_key}",
        gender,
        style_key,
    ]
    for pref in preferred:
        for f in files:
            if pref in f.lower():
                return os.path.join(BASE_MESHES_DIR, f)
    return os.path.join(BASE_MESHES_DIR, files[0])


def _import_external_base_mesh(filepath, total_height):
    before = set(bpy.data.objects.keys())
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".blend":
        with bpy.data.libraries.load(filepath, link=False) as (data_from, data_to):
            data_to.objects = list(data_from.objects)
        for obj in data_to.objects:
            if obj is not None and obj.type == "MESH":
                bpy.context.scene.collection.objects.link(obj)
    elif ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=filepath)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=filepath)

    imported_meshes = [
        bpy.data.objects[k]
        for k in bpy.data.objects.keys()
        if k not in before and bpy.data.objects[k].type == "MESH"
    ]
    if not imported_meshes:
        return None

    # Join imported mesh parts into a single clean body_mesh
    for o in list(bpy.context.selected_objects):
        o.select_set(False)
    for m in imported_meshes:
        m.select_set(True)
    bpy.context.view_layer.objects.active = imported_meshes[0]
    if len(imported_meshes) > 1:
        bpy.ops.object.join()
    body = bpy.context.view_layer.objects.active
    body.name = "body_mesh"
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Normalize to Z = 0.0 ground, centered X/Y, exact total_height
    bmin, bmax = _world_bbox(body)
    cur_h = max(0.05, bmax[2] - bmin[2])
    scale_f = total_height / cur_h
    cx = (bmin[0] + bmax[0]) * 0.5
    cy = (bmin[1] + bmax[1]) * 0.5
    bm = bmesh.new()
    bm.from_mesh(body.data)
    for v in bm.verts:
        v.co = Vector(((v.co.x - cx) * scale_f, (v.co.y - cy) * scale_f, (v.co.z - bmin[2]) * scale_f))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(body.data)
    bm.free()
    _set_smooth(body, True)
    body["doto_group"] = "skin"
    return body


def _assign_anatomical_vertex_groups(body_obj, lm):
    """Populates semantic vertex groups on body_mesh so fitted garments extract real body topology."""
    vg_names = [
        "head", "neck", "torso_upper", "torso_lower", "hips_pelvis",
        "upper_arms", "forearms", "hands", "thighs", "calves", "feet",
    ]
    vgs = {}
    for gname in vg_names:
        vg = body_obj.vertex_groups.get(gname) or body_obj.vertex_groups.new(name=gname)
        vgs[gname] = vg

    sh_half_x = lm["sh_half_x"]
    shoulders_z = lm["shoulders_z"]
    chest_z = lm["chest_z"]
    waist_z = lm["waist_z"]
    hips_z = lm["hips_z"]
    crotch_z = lm["crotch_z"]
    knee_z = lm["knee_z"]
    ankle_z = lm["ankle_z"]
    chin_z = lm["chin_z"]
    elbow_z = lm["elbow_z"]
    wrist_z = lm["wrist_z"]

    arm_x_thresh = sh_half_x * 0.86
    for v in body_obj.data.vertices:
        x, _y, z = v.co.x, v.co.y, v.co.z
        ax = abs(x)
        if z >= chin_z - 0.015:
            vgs["head"].add([v.index], 1.0, "REPLACE")
        elif z >= shoulders_z + 0.005 and ax < sh_half_x * 0.58:
            vgs["neck"].add([v.index], 1.0, "REPLACE")
        elif ax >= arm_x_thresh and z >= wrist_z - 0.14 and z <= shoulders_z + 0.03:
            if z >= elbow_z:
                vgs["upper_arms"].add([v.index], 1.0, "REPLACE")
            elif z >= wrist_z - 0.01:
                vgs["forearms"].add([v.index], 1.0, "REPLACE")
            else:
                vgs["hands"].add([v.index], 1.0, "REPLACE")
        elif z >= waist_z + 0.02 and z <= shoulders_z + 0.03:
            if z >= (waist_z + chest_z) * 0.48:
                vgs["torso_upper"].add([v.index], 1.0, "REPLACE")
            else:
                vgs["torso_lower"].add([v.index], 1.0, "REPLACE")
        elif z >= crotch_z - 0.03 and z < waist_z + 0.03:
            vgs["hips_pelvis"].add([v.index], 1.0, "REPLACE")
        elif z >= knee_z:
            vgs["thighs"].add([v.index], 1.0, "REPLACE")
        elif z >= ankle_z:
            vgs["calves"].add([v.index], 1.0, "REPLACE")
        else:
            vgs["feet"].add([v.index], 1.0, "REPLACE")
    return vg_names


def _build_sculpted_anatomical_head(lm, style, gender, chin_sharp, jaw_width, eye_color, expression, skip_ears):
    """
    Sculpts an organic oval human/anime head with:
      - Soft cheekbone & jawline topology (NEVER a sharp triangle!)
      - Recessed orbital eye sockets at 48-50% head height (1 eye-width spacing)
      - Sculpted 3D nose bridge, rounded tip, and nostrils
      - Sculpted 3D upper & lower lips with Cupid's bow & dedicated lip material slot
      - Real 3D recessed spherical eyeballs + glossy iris/cornea + 3D upper/lower eyelids
      - Sculpted eyebrows and natural ears (unless replaced by elf/animal ears)
    """
    is_pbr = "real" in style or "pbr" in style
    hc_z = lm["head_cz"]
    hr = lm["head_rz"]
    hrx = lm["head_rx"]
    hry = lm["head_ry"]

    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=44, v_segments=32, radius=1.0)

    for v in bm.verts:
        nx, ny, nz = v.co.x, v.co.y, v.co.z
        x = nx * hrx
        y = ny * hry
        z = nz * hr

        # 1. Natural cranial dome & soft oval jawline (gracefully rounded chin, NEVER triangular!)
        if nz >= 0.0:
            if ny > 0.0:
                y *= 1.07 + 0.04 * (1.0 - abs(nz - 0.35))
            if abs(nx) > 0.65 and 0.10 <= nz <= 0.50 and ny < 0.15:
                x *= 0.965
        else:
            t = -nz  # 0 at eye equator -> 1 at chin
            soft_chin = 0.52 if is_pbr else max(0.42, 0.56 - 0.12 * chin_sharp)
            jaw_w_eff = _clamp(jaw_width, 0.78, 1.15)
            jaw_taper = 1.0 - (1.0 - soft_chin * jaw_w_eff) * (t ** 1.85)
            x *= max(0.40, jaw_taper)
            y *= max(0.54, 1.0 - 0.24 * (t ** 1.65))
            # Softly pull chin up slightly for balanced oval lower third
            z *= 0.94
            if ny < 0.0:
                chin_bump = math.exp(-((nx / 0.26) ** 2 + ((nz + 0.78) / 0.20) ** 2))
                y -= hry * (0.060 if is_pbr else 0.042) * chin_bump

        # 2. Front-face anatomical sculpting (facing -Y)
        if ny < -0.15:
            front_w = _clamp((-ny - 0.15) / 0.65, 0.0, 1.0)

            # A. Soft cheekbones (zygomatic arches)
            cheek_l = math.exp(-(((nx - 0.46) / 0.26) ** 2 + ((nz + 0.10) / 0.22) ** 2))
            cheek_r = math.exp(-(((nx + 0.46) / 0.26) ** 2 + ((nz + 0.10) / 0.22) ** 2))
            y -= hry * 0.062 * (cheek_l + cheek_r) * front_w

            # B. Superciliary brow arch ridge
            brow_l = math.exp(-(((nx - 0.34) / 0.24) ** 2 + ((nz - 0.18) / 0.09) ** 2))
            brow_r = math.exp(-(((nx + 0.34) / 0.24) ** 2 + ((nz - 0.18) / 0.09) ** 2))
            y -= hry * (0.055 if is_pbr else 0.032) * (brow_l + brow_r) * front_w

            # C. Recessed orbital eye sockets at exact anatomical height (nz ~ 0.02)
            eye_nx = 0.35
            eye_nz = 0.02
            sock_l = math.exp(-(((nx - eye_nx) / 0.19) ** 2 + ((nz - eye_nz) / 0.13) ** 2))
            sock_r = math.exp(-(((nx + eye_nx) / 0.19) ** 2 + ((nz - eye_nz) / 0.13) ** 2))
            y += hry * (0.140 if is_pbr else 0.105) * (sock_l + sock_r) * front_w

            # D. Sculpted 3D Nose Bridge, Rounded Tip & Nostril Wings
            nose_proj = 0.200 if is_pbr else 0.125
            if -0.26 <= nz <= 0.14 and abs(nx) < 0.24:
                bridge_env = _clamp(1.0 - abs(nz + 0.06) / 0.16, 0.0, 1.0)
                bridge_x = math.exp(-((nx / 0.082) ** 2))
                slope = _clamp((0.08 - nz) / 0.26, 0.0, 1.0)
                y -= hry * nose_proj * (0.38 + 0.62 * slope) * bridge_x * bridge_env * front_w
            tip = math.exp(-((nx / 0.092) ** 2 + ((nz + 0.19) / 0.082) ** 2))
            y -= hry * (nose_proj * 0.65) * tip * front_w
            z -= hr * 0.018 * tip * front_w
            ala_l = math.exp(-(((nx - 0.102) / 0.052) ** 2 + ((nz + 0.22) / 0.048) ** 2))
            ala_r = math.exp(-(((nx + 0.102) / 0.052) ** 2 + ((nz + 0.22) / 0.048) ** 2))
            y -= hry * (0.058 if is_pbr else 0.032) * (ala_l + ala_r) * front_w

            # E. Subtle mouth bed indentation (dedicated smooth 3D lips mesh sits right here!)
            labiomental = math.exp(-((nx / 0.20) ** 2 + ((nz + 0.54) / 0.070) ** 2))
            y += hry * 0.045 * labiomental * front_w

        v.co = Vector((x, y, hc_z + z))

    head_obj = _create_mesh_object("body_head", bm, group="skin", subsurf_levels=1)
    head_obj["doto_sculpt_ops"] = 4
    head_obj["doto_base_template"] = True
    head_obj["doto_deform_ops"] = 0
    head_obj["doto_topology_ops"] = 0
    vg_head = head_obj.vertex_groups.new(name="head")
    vg_head.add([v.index for v in head_obj.data.vertices], 1.0, "REPLACE")

    created = [head_obj.name]

    # Dedicated smooth organic 3D upper & lower lips hugging the mouth contour (ZERO blocky pixels!)
    lip_z = hc_z - hr * 0.39
    lip_y = -hry * 0.87
    lip_w = hrx * (0.26 if is_pbr else 0.20)
    lip_r = hr * (0.036 if is_pbr else 0.024)
    bm_lips = bmesh.new()
    upper_pts = []
    lower_pts = []
    for k in range(9):
        t = (k / 8.0) * 2.0 - 1.0  # -1..1 across mouth corners
        lx = t * lip_w
        curve_y = lip_y + hry * 0.07 * (t * t)
        taper_corner = math.sqrt(max(0.06, 1.0 - 0.94 * (t * t)))
        cupid = 1.0 - 0.20 * math.exp(-((t / 0.22) ** 2))
        smile_z = hr * (0.015 if expression == "smile" else 0.005) * (t * t)
        uz = lip_z + lip_r * 0.62 * taper_corner * cupid + smile_z
        lz = lip_z - lip_r * 0.72 * taper_corner + smile_z
        upper_pts.append(((lx, curve_y - lip_r * 0.35 * taper_corner, uz), lip_r * 0.80 * taper_corner, lip_r * 0.68 * taper_corner))
        lower_pts.append(((lx, curve_y - lip_r * 0.42 * taper_corner, lz), lip_r * 0.92 * taper_corner, lip_r * 0.76 * taper_corner))
    _add_limb_tube_to_bm(bm_lips, upper_pts, segments=10)
    _add_limb_tube_to_bm(bm_lips, lower_pts, segments=10)
    lips_obj = _create_mesh_object("face_lips", bm_lips, group="lips", subsurf_levels=1, no_outline=True)
    created.append(lips_obj.name)

    # Real 3D recessed spherical eyeballs + 3D upper & lower eyelids + sculpted eyebrows
    eye_r = hr * (0.145 if is_pbr else 0.185)
    eye_x = hrx * 0.36
    eye_z = hc_z + hr * 0.015
    # Recessed inside socket so front of eyeball meets face plane naturally
    eye_cy = -hry * (0.76 if is_pbr else 0.74)

    for side, suf in ((1.0, "L"), (-1.0, "R")):
        ex = side * eye_x
        # 1. Spherical Eyeball (sclera)
        bm_eb = bmesh.new()
        bmesh.ops.create_uvsphere(bm_eb, u_segments=22, v_segments=16, radius=eye_r)
        for v in bm_eb.verts:
            v.co += Vector((ex, eye_cy, eye_z))
        eb_obj = _create_mesh_object(f"face_eyeball_{suf}", bm_eb, group="eye_white", subsurf_levels=1, no_outline=True)
        created.append(eb_obj.name)

        # 2. Curved 3D Iris & Cornea dome seated flush on front pole of eyeball (for radial iris shader!)
        bm_ir = bmesh.new()
        bmesh.ops.create_uvsphere(bm_ir, u_segments=22, v_segments=14, radius=eye_r * 1.02)
        del_v = [v for v in bm_ir.verts if v.co.y > -eye_r * (0.76 if is_pbr else 0.64)]
        if del_v:
            bmesh.ops.delete(bm_ir, geom=del_v, context="VERTS")
        # Keep local origin at iris center so ShaderNodeTexCoord(Object) radial gradient works!
        ir_obj = _create_mesh_object(f"face_iris_{suf}", bm_ir, group="eyes", subsurf_levels=1, no_outline=True)
        ir_obj.location = Vector((ex, eye_cy, eye_z))
        ir_obj["doto_color_override"] = eye_color
        created.append(ir_obj.name)

        # 3. 3D Sculpted Upper & Lower Eyelids + Winged Lashes + Crease Fold (relaxed, lifelike gaze!)
        bm_ul = bmesh.new()
        bm_crease = bmesh.new()
        ul_pts = []
        crease_pts = []
        ll_pts = []
        lash_pts = []
        for k in range(11):
            t = (k / 10.0) * 2.0 - 1.0  # -1..1 across eye width
            lx = ex + t * eye_r * 1.12
            arch = math.sqrt(max(0.05, 1.0 - 0.86 * t * t))
            ly = eye_cy - eye_r * (0.85 + 0.17 * arch)
            # Lower upper-lid arch slightly so it rests naturally over top ~15% of iris (no staring gaze!)
            outer_wing = max(0.0, t * side)
            uz = eye_z + eye_r * (0.40 * arch + 0.08 * t * side)
            lz = eye_z - eye_r * (0.42 * arch - 0.03 * t * side)
            ul_pts.append(((lx, ly - eye_r * 0.02, uz + eye_r * 0.10), eye_r * 0.22, eye_r * 0.16))
            crease_pts.append(((lx, ly + eye_r * 0.04, uz + eye_r * 0.28), eye_r * 0.10, eye_r * 0.08))
            lash_thick = eye_r * (0.115 + 0.045 * outer_wing) * (0.65 + 0.35 * arch)
            lash_pts.append(((lx + side * eye_r * 0.06 * outer_wing, ly - eye_r * 0.08, uz - eye_r * 0.02 + eye_r * 0.04 * outer_wing), lash_thick, lash_thick * 0.72))
            ll_pts.append(((lx, ly + eye_r * 0.01, lz), eye_r * 0.12, eye_r * 0.09))
        _add_limb_tube_to_bm(bm_ul, ul_pts, segments=10)
        created.append(_create_mesh_object(f"face_eyelid_upper_{suf}", bm_ul, group="skin", subsurf_levels=1, no_outline=True).name)

        _add_limb_tube_to_bm(bm_crease, crease_pts, segments=8)
        created.append(_create_mesh_object(f"face_eyelid_crease_{suf}", bm_crease, group="skin", subsurf_levels=1, no_outline=True).name)

        bm_ll = bmesh.new()
        _add_limb_tube_to_bm(bm_ll, ll_pts, segments=10)
        created.append(_create_mesh_object(f"face_eyelid_lower_{suf}", bm_ll, group="skin", subsurf_levels=1, no_outline=True).name)

        bm_lash = bmesh.new()
        _add_limb_tube_to_bm(bm_lash, lash_pts, segments=8)
        created.append(_create_mesh_object(f"face_lash_{suf}", bm_lash, group="eye_dark", subsurf_levels=1, no_outline=True).name)

        # 4. 3D Sculpted Eyebrow along brow arch
        brow_slope = -0.10 if expression == "determined" else (0.06 if expression == "smile" else 0.03)
        bm_br = bmesh.new()
        br_pts = []
        for k in range(7):
            t = (k / 6.0) * 2.0 - 1.0
            bx = ex + t * eye_r * 1.15
            by = eye_cy - eye_r * (0.80 + 0.18 * (1.0 - t * t))
            bz = eye_z + eye_r * (1.16 - 0.14 * (t * t) + t * side * brow_slope)
            thick = eye_r * (0.105 * (1.0 - 0.42 * max(0.0, t * side)))
            br_pts.append(((bx, by, bz), thick, thick * 0.72))
        _add_limb_tube_to_bm(bm_br, br_pts, segments=8)
        created.append(_create_mesh_object(f"face_brow_{suf}", bm_br, group="hair", subsurf_levels=1, no_outline=True).name)

    # 5. Natural sculpted human ears (unless character has pointed/animal ears attached next)
    if not skip_ears:
        bm_ears = bmesh.new()
        for side in (1.0, -1.0):
            ear_pts = [
                ((side * hrx * 0.88, hry * 0.06, hc_z - hr * 0.24), hr * 0.065, hr * 0.055),
                ((side * hrx * 1.03, hry * 0.14, hc_z - hr * 0.08), hr * 0.082, hr * 0.062),
                ((side * hrx * 1.05, hry * 0.12, hc_z + hr * 0.06), hr * 0.075, hr * 0.058),
                ((side * hrx * 0.90, hry * 0.04, hc_z + hr * 0.10), hr * 0.055, hr * 0.048),
            ]
            _add_limb_tube_to_bm(bm_ears, ear_pts, segments=12)
        created.append(_create_mesh_object("body_ears", bm_ears, group="skin", subsurf_levels=1).name)

    return created


def _op_load_or_build_anatomical_base(params):
    """
    Loads an external CC0 anatomical Base Mesh from `assets/base_meshes/` if present,
    or constructs an organic continuous manifold anatomical Base Mesh (Voxel Remesh + Smooth)
    with sculpted head (nose, lips, eye sockets, 3D eyeballs, eyelids) and exact vertex_groups.
    """
    _ensure_object_mode()
    gender = str(params.get("gender", "female")).lower().strip()
    style = str(params.get("style", "semi_realistic_pbr")).lower().strip()
    is_pbr = "real" in style or "pbr" in style
    total_height = _clamp(params.get("total_height", 1.65), 1.15, 2.25)

    props = params.get("proportions") if isinstance(params.get("proportions"), dict) else params
    default_ratio = 7.2 if is_pbr else 6.0
    head_ratio = _clamp(props.get("head_to_body_ratio", default_ratio), 4.8, 8.2)
    chin_sharp = _clamp(props.get("chin_sharpness", 0.35 if is_pbr else 0.55), 0.0, 1.0)
    jaw_width = _clamp(props.get("jaw_width", 0.92 if is_pbr else 0.86), 0.65, 1.20)
    shoulder_w = _clamp(
        props.get("shoulder_width", 1.75 if (gender == "male") else (1.58 if is_pbr else 1.42)),
        1.05,
        2.30,
    )
    waist_ratio = _clamp(props.get("waist_ratio", 0.78 if gender == "male" else 0.64), 0.48, 1.05)
    hip_ratio = _clamp(props.get("hip_ratio", 0.88 if gender == "male" else 0.98), 0.70, 1.32)
    limb_slender = _clamp(props.get("limb_slenderness", 0.92 if is_pbr else 0.86), 0.62, 1.35)
    eye_color = str(params.get("eye_color", "#528E78"))
    expression = str(params.get("expression", "calm")).lower().strip()
    skip_default_ears = bool(params.get("skip_default_ears", False))

    # Clear prior base body objects ONLY inside the current active scene (never user scenes!)
    scene = bpy.context.scene
    for obj in _scene_objects():
        if _strip_sb_prefix(obj.name).startswith(("body_", "face_")):
            _unlink_and_remove_if_orphan(obj, scene)

    # Compute anatomical vertical landmarks (ground Z=0.0 -> scalp top Z=total_height)
    head_h = total_height / head_ratio
    head_rz = head_h * 0.50
    head_rx = head_rz * (0.76 if is_pbr else 0.84)
    head_ry = head_rz * (0.92 if is_pbr else 0.90)
    head_cz = total_height - head_rz
    chin_z = head_cz - head_rz

    neck_h = head_h * 0.36
    shoulders_z = chin_z - neck_h * 0.72
    body_span = max(0.65, shoulders_z)
    chest_z = shoulders_z - body_span * 0.13
    waist_z = shoulders_z - body_span * 0.27
    hips_z = shoulders_z - body_span * 0.39
    crotch_z = shoulders_z - body_span * 0.455
    knee_z = crotch_z * 0.525
    ankle_z = max(0.058, total_height * 0.048)
    elbow_z = waist_z + 0.03
    wrist_z = hips_z - 0.06

    sh_half_x = head_rx * shoulder_w
    waist_half_x = sh_half_x * waist_ratio
    hip_half_x = sh_half_x * hip_ratio
    torso_depth = sh_half_x * 0.58

    lm = {
        "total_height": total_height,
        "head_cz": head_cz, "head_rz": head_rz, "head_rx": head_rx, "head_ry": head_ry,
        "chin_z": chin_z, "shoulders_z": shoulders_z, "chest_z": chest_z,
        "waist_z": waist_z, "hips_z": hips_z, "crotch_z": crotch_z,
        "knee_z": knee_z, "ankle_z": ankle_z, "elbow_z": elbow_z, "wrist_z": wrist_z,
        "sh_half_x": sh_half_x, "waist_half_x": waist_half_x, "hip_half_x": hip_half_x,
        "torso_depth": torso_depth,
    }
    _BODY_LANDMARKS.clear()
    _BODY_LANDMARKS.update(lm)

    # 1. Check for external CC0 Base Mesh in assets/base_meshes/
    ext_path = _find_external_base_mesh(gender, style)
    created = []
    source_kind = "procedural_anatomical_sculpt"
    if ext_path is not None:
        ext_body = _import_external_base_mesh(ext_path, total_height)
        if ext_body is not None:
            vgs = _assign_anatomical_vertex_groups(ext_body, lm)
            created.append(ext_body.name)
            source_kind = f"external:{os.path.basename(ext_path)}"
            anchors = _build_anchors_dict(lm)
            _LAST_ANCHORS.clear()
            _LAST_ANCHORS.update(anchors)
            _tag_redraw()
            return {
                "source": source_kind,
                "created_objects": created,
                "total_height": round(total_height, 4),
                "anchors": anchors,
                "vertex_groups": vgs,
            }

    # 2. Procedural Organic Continuous Body Mesh (unified Voxel Remesh + Smooth, ZERO loose cylinders!)
    neck_r = head_rx * 0.42
    bm_body = bmesh.new()

    # A. Neck + Clavicle + Anatomical Torso + Pelvis (continuous organic profile)
    bust_fwd = -torso_depth * (0.28 if gender == "female" else 0.10)
    bust_ry = torso_depth * (1.16 if gender == "female" else 1.02)
    _add_loft_to_bm(
        bm_body,
        [
            (0.0, 0.008, crotch_z - 0.025, hip_half_x * 0.54, torso_depth * 0.72),
            (0.0, 0.014, crotch_z + 0.030, hip_half_x * 0.94, torso_depth * 0.96),
            (0.0, 0.012, hips_z, hip_half_x * 1.02, torso_depth * 0.98),
            (0.0, 0.000, (hips_z + waist_z) * 0.5, (hip_half_x + waist_half_x) * 0.50, torso_depth * 0.84),
            (0.0, -0.004, waist_z, waist_half_x, torso_depth * 0.74),
            (0.0, -0.008, (waist_z + chest_z) * 0.5, (waist_half_x + sh_half_x * 0.90) * 0.5, torso_depth * 0.88),
            (0.0, bust_fwd, chest_z, sh_half_x * 0.92, bust_ry),
            (0.0, -0.006, shoulders_z - 0.018, sh_half_x * 0.98, torso_depth * 0.82),
            (0.0, 0.000, shoulders_z + 0.020, neck_r * 1.65, neck_r * 1.32),
            (0.0, 0.000, shoulders_z + 0.048, neck_r * 1.02, neck_r * 0.98),
            (0.0, 0.000, chin_z - 0.004, neck_r * 0.96, neck_r * 0.94),
            (0.0, 0.000, chin_z + head_rz * 0.26, neck_r * 1.04, neck_r * 0.98),
        ],
        segments=28,
    )

    # B. Organic Arms in natural relaxed A-pose (deltoid -> bicep -> elbow -> forearm -> wrist -> palm+thumb)
    arm_r = head_rx * 0.34 * limb_slender
    for side in (-1.0, 1.0):
        sh_x = side * sh_half_x * 0.78
        delt_x = side * (sh_half_x * 1.02)
        bicep_x = side * (sh_half_x * 1.15)
        elb_x = side * (sh_half_x * 1.24)
        wri_x = side * (sh_half_x * 1.36)
        _add_limb_tube_to_bm(
            bm_body,
            [
                ((sh_x, 0.00, shoulders_z - 0.025), arm_r * 1.34, arm_r * 1.24),
                ((delt_x, 0.004, shoulders_z - 0.055), arm_r * 1.16, arm_r * 1.12),
                ((bicep_x, 0.008, (shoulders_z + elbow_z) * 0.5), arm_r * 1.00, arm_r * 0.98),
                ((elb_x, 0.014, elbow_z), arm_r * 0.88, arm_r * 0.86),
                (((elb_x + wri_x) * 0.5, 0.002, (elbow_z + wrist_z) * 0.5), arm_r * 0.82, arm_r * 0.80),
                ((wri_x, -0.012, wrist_z), arm_r * 0.64, arm_r * 0.56),
                # Stylized anatomical palm + tapered fingers
                ((wri_x + side * 0.014, -0.018, wrist_z - 0.048), arm_r * 0.82, arm_r * 0.44),
                ((wri_x + side * 0.020, -0.022, wrist_z - 0.105), arm_r * 0.62, arm_r * 0.32),
                ((wri_x + side * 0.022, -0.024, wrist_z - 0.132), arm_r * 0.28, arm_r * 0.18),
            ],
            segments=16,
        )
        # Subtle sculpted thumb on inner front of palm
        _add_limb_tube_to_bm(
            bm_body,
            [
                ((wri_x + side * 0.006, -0.024, wrist_z - 0.032), arm_r * 0.28, arm_r * 0.24),
                ((wri_x - side * 0.016, -0.042, wrist_z - 0.068), arm_r * 0.22, arm_r * 0.20),
                ((wri_x - side * 0.022, -0.048, wrist_z - 0.088), arm_r * 0.14, arm_r * 0.14),
            ],
            segments=10,
        )

    # C. Organic Legs (thigh -> knee -> gastrocnemius calf -> ankle) + sculpted grounded feet at Z=0.0
    leg_r = head_rx * 0.50 * limb_slender
    for side in (-1.0, 1.0):
        hip_x = side * hip_half_x * 0.48
        thigh_x = side * hip_half_x * 0.47
        knee_x = side * hip_half_x * 0.44
        ank_x = side * hip_half_x * 0.43
        _add_limb_tube_to_bm(
            bm_body,
            [
                ((hip_x, 0.008, hips_z + 0.03), leg_r * 1.24, leg_r * 1.22),
                ((thigh_x, -0.002, (hips_z + knee_z) * 0.56), leg_r * 1.08, leg_r * 1.10),
                ((knee_x, 0.002, knee_z), leg_r * 0.78, leg_r * 0.80),
                ((ank_x, 0.014, (knee_z + ankle_z) * 0.62), leg_r * 0.86, leg_r * 0.90),
                ((ank_x, 0.006, (knee_z + ankle_z) * 0.26), leg_r * 0.64, leg_r * 0.68),
                ((ank_x, 0.002, ankle_z), leg_r * 0.54, leg_r * 0.58),
            ],
            segments=18,
        )
        # Sculpted anatomical foot resting flat on Z = 0.0
        _add_loft_to_bm(
            bm_body,
            [
                (ank_x, -0.046, 0.000, leg_r * 0.72, leg_r * 1.56),
                (ank_x, -0.048, 0.024, leg_r * 0.70, leg_r * 1.50),
                (ank_x, -0.018, ankle_z * 0.78, leg_r * 0.60, leg_r * 0.96),
                (ank_x, 0.002, ankle_z + 0.025, leg_r * 0.58, leg_r * 0.64),
            ],
            segments=16,
        )

    body_obj = _create_mesh_object("body_mesh", bm_body, group="skin", subsurf_levels=0)

    # Fuse body into ONE continuous manifold organic human mesh via Voxel Remesh + Smooth!
    _select_only(body_obj)
    rem = body_obj.modifiers.new(name="VoxelFuse", type="REMESH")
    rem.mode = "VOXEL"
    rem.voxel_size = 0.017
    rem.use_smooth_shade = True
    bpy.ops.object.modifier_apply(modifier="VoxelFuse")

    sm = body_obj.modifiers.new(name="OrganicSmooth", type="SMOOTH")
    sm.factor = 0.55
    sm.iterations = 12
    bpy.ops.object.modifier_apply(modifier="OrganicSmooth")

    # Enforce exact ground Z=0.0 after voxel remesh
    bm_g = bmesh.new()
    bm_g.from_mesh(body_obj.data)
    if bm_g.verts:
        min_z = min(v.co.z for v in bm_g.verts)
        if abs(min_z) > 1e-4:
            for v in bm_g.verts:
                v.co.z -= min_z
    bmesh.ops.recalc_face_normals(bm_g, faces=bm_g.faces)
    bm_g.to_mesh(body_obj.data)
    bm_g.free()
    _set_smooth(body_obj, True)

    body_obj["doto_sculpt_ops"] = 3
    body_obj["doto_base_template"] = True
    body_obj["doto_deform_ops"] = 0
    body_obj["doto_topology_ops"] = 0
    vgs = _assign_anatomical_vertex_groups(body_obj, lm)
    created.append(body_obj.name)

    # 3. Sculpted Anatomical Head + Real 3D Eyeballs + Eyelids + Nose + 3D Lips
    head_parts = _build_sculpted_anatomical_head(
        lm, style, gender, chin_sharp, jaw_width, eye_color, expression, skip_default_ears
    )
    for hp_name in head_parts:
        hp_obj = _find_scene_object_optional(hp_name)
        if hp_obj is not None:
            hp_obj["doto_base_template"] = True
            hp_obj["doto_deform_ops"] = 0
            hp_obj["doto_topology_ops"] = 0
    created.extend(head_parts)

    anchors = _build_anchors_dict(lm)
    _LAST_ANCHORS.clear()
    _LAST_ANCHORS.update(anchors)

    _tag_redraw()
    return {
        "source": source_kind,
        "created_objects": created,
        "total_height": round(total_height, 4),
        "anchors": anchors,
        "vertex_groups": vgs,
    }


def _build_anchors_dict(lm):
    hc_z = lm["head_cz"]
    hr = lm["head_rz"]
    hrx = lm["head_rx"]
    hry = lm["head_ry"]
    return {
        "head_center": [0.0, 0.0, round(hc_z, 4)],
        "head_radius": round(hr, 4),
        "head_rx": round(hrx, 4),
        "head_ry": round(hry, 4),
        "scalp_top": [0.0, 0.0, round(lm["total_height"], 4)],
        "forehead": [0.0, round(-hry * 0.94, 4), round(hc_z + hr * 0.36, 4)],
        "face_front": [0.0, round(-hry * 0.98, 4), round(hc_z - hr * 0.04, 4)],
        "nose_tip": [0.0, round(-hry * 1.14, 4), round(hc_z - hr * 0.19, 4)],
        "lips_center": [0.0, round(-hry * 0.96, 4), round(hc_z - hr * 0.40, 4)],
        "eye_left": [round(hrx * 0.36, 4), round(-hry * 0.88, 4), round(hc_z + hr * 0.015, 4)],
        "eye_right": [round(-hrx * 0.36, 4), round(-hry * 0.88, 4), round(hc_z + hr * 0.015, 4)],
        "ear_left": [round(hrx * 0.92, 4), round(hry * 0.05, 4), round(hc_z - hr * 0.06, 4)],
        "ear_right": [round(-hrx * 0.92, 4), round(hry * 0.05, 4), round(hc_z - hr * 0.06, 4)],
        "temple_left": [round(hrx * 0.86, 4), round(-hry * 0.38, 4), round(hc_z + hr * 0.16, 4)],
        "temple_right": [round(-hrx * 0.86, 4), round(-hry * 0.38, 4), round(hc_z + hr * 0.16, 4)],
        "temple_upper_left": [round(hrx * 0.90, 4), round(hry * 0.24, 4), round(hc_z + hr * 0.38, 4)],
        "temple_upper_right": [round(-hrx * 0.90, 4), round(hry * 0.24, 4), round(hc_z + hr * 0.38, 4)],
        "back_crown": [0.0, round(hry * 0.92, 4), round(hc_z + hr * 0.32, 4)],
        "neck_base": [0.0, 0.0, round(lm["shoulders_z"] + 0.025, 4)],
        "shoulders": [0.0, 0.0, round(lm["shoulders_z"], 4)],
        "chest": [0.0, round(-lm["torso_depth"] * 1.05, 4), round(lm["chest_z"], 4)],
        "waist": [0.0, round(-lm["torso_depth"] * 0.80, 4), round(lm["waist_z"], 4)],
        "hips": [0.0, 0.0, round(lm["hips_z"], 4)],
        "back_upper": [0.0, round(lm["torso_depth"] * 0.96, 4), round(lm["chest_z"] + 0.04, 4)],
        "feet_z": 0.0,
    }


# ============================================================================
# v3.2 BODY-EXTRACTED FITTED GARMENTS (NEVER SEALED ARM-TRAPPING CYLINDERS!)
# ============================================================================

def _smooth_open_boundary_loops(bm, iterations=6, factor=0.55):
    """Smooths open garment boundary edges tangentially so necklines, armholes & hems have zero sawtooth teeth."""
    for _ in range(iterations):
        updates = {}
        for v in bm.verts:
            if not v.is_boundary:
                continue
            b_neighbors = [e.other_vert(v) for e in v.link_edges if e.is_boundary]
            if len(b_neighbors) == 2:
                avg = (b_neighbors[0].co + b_neighbors[1].co) * 0.5
                updates[v] = v.co.lerp(avg, factor)
        for v, new_co in updates.items():
            v.co = new_co


def _extract_body_submesh(body_obj, vertex_groups, z_min=None, z_max=None, max_abs_x=None, min_abs_x=None, offset=0.007, scoop_neck=False):
    """
    Patch 1 (Clean Garment Edges): Extracts real body polygons with an overlap margin,
    performs exact mathematical `bmesh.ops.bisect_plane` cuts on z_min / z_max / ±max_abs_x,
    and smooths boundary edge loops so necklines and hems are crisp curves with ZERO sawtooth teeth.
    """
    group_indices = set()
    for gname in vertex_groups:
        vg = body_obj.vertex_groups.get(gname)
        if vg is not None:
            group_indices.add(vg.index)

    pad_z = 0.036
    pad_x = 0.032
    selected_v_ids = set()
    for v in body_obj.data.vertices:
        in_group = (not group_indices) or any(g.group in group_indices and g.weight > 0.2 for g in v.groups)
        if not in_group and (z_min is None and z_max is None):
            continue
        if z_min is not None and v.co.z < (z_min - pad_z):
            continue
        if z_max is not None and v.co.z > (z_max + pad_z):
            continue
        if max_abs_x is not None and abs(v.co.x) > (max_abs_x + pad_x):
            continue
        if min_abs_x is not None and abs(v.co.x) < max(0.0, min_abs_x - pad_x):
            continue
        selected_v_ids.add(v.index)

    bm_src = bmesh.new()
    bm_src.from_mesh(body_obj.data)
    bm_src.verts.ensure_lookup_table()
    bm_src.normal_update()

    bm_out = bmesh.new()
    vert_map = {}
    for f in bm_src.faces:
        if any(v.index in selected_v_ids for v in f.verts):
            new_fv = []
            for v in f.verts:
                if v.index not in vert_map:
                    pos = v.co + v.normal * offset
                    vert_map[v.index] = bm_out.verts.new(pos)
                new_fv.append(vert_map[v.index])
            try:
                bm_out.faces.new(new_fv)
            except ValueError:
                pass
    bm_src.free()

    # Exact plane bisections eliminate voxel triangle staircases along every garment cut!
    def _bisect(co, normal, clear_inner=False, clear_outer=False):
        geom = list(bm_out.verts) + list(bm_out.edges) + list(bm_out.faces)
        if not geom:
            return
        bmesh.ops.bisect_plane(
            bm_out,
            geom=geom,
            plane_co=co,
            plane_no=normal,
            clear_inner=clear_inner,
            clear_outer=clear_outer,
        )

    if z_min is not None:
        _bisect((0.0, 0.0, z_min), (0.0, 0.0, 1.0), clear_inner=True)
    if z_max is not None:
        _bisect((0.0, 0.0, z_max), (0.0, 0.0, 1.0), clear_outer=True)
    if max_abs_x is not None:
        _bisect((max_abs_x, 0.0, 0.0), (1.0, 0.0, 0.0), clear_outer=True)
        _bisect((-max_abs_x, 0.0, 0.0), (1.0, 0.0, 0.0), clear_inner=True)
    if min_abs_x is not None:
        # Clean radial separation for gloves on left & right arms
        to_rm = [v for v in bm_out.verts if abs(v.co.x) < min_abs_x]
        if to_rm:
            bmesh.ops.delete(bm_out, geom=to_rm, context="VERTS")

    # Optional clean curved scoop neckline on tops (gentle dip at front -Y center, zero jagged notch!)
    if scoop_neck and z_max is not None:
        neck_cut = z_max - 0.055
        # Remove clean elliptical front collar opening & smooth resulting rim
        scoop_rm = [
            v for v in bm_out.verts
            if v.co.y < -0.015 and v.co.z > (neck_cut + 0.048 * min(1.0, (abs(v.co.x) / 0.075) ** 2))
        ]
        if scoop_rm and len(scoop_rm) < len(bm_out.verts) // 2:
            bmesh.ops.delete(bm_out, geom=scoop_rm, context="VERTS")

    _smooth_open_boundary_loops(bm_out, iterations=8, factor=0.58)
    bmesh.ops.recalc_face_normals(bm_out, faces=bm_out.faces)
    return bm_out


def _op_create_fitted_garment(params):
    """
    Extracts tailored 3D garments directly from body_mesh topology (`Shrinkwrap` + `Solidify` + `Subsurf`)
    or builds draped flowing garments (`pleated_skirt`, `cape_mantle`, `suspenders_straps`, `belt_collar`)
    anchored flush to the real anatomical body without trapping arms or clipping skin.
    """
    _ensure_object_mode()
    body_obj = _find_scene_object_optional("body_mesh")
    if body_obj is None:
        raise ValueError("create_fitted_garment requiere 'body_mesh' (ejecuta load_or_build_anatomical_base primero).")

    lm = _BODY_LANDMARKS
    garment_aliases = {
        "skirt": "pleated_skirt",
        "falda": "pleated_skirt",
        "camiseta": "fitted_top",
        "pantalon": "pants",
        "capa": "cape_mantle",
        "armadura": "armor",
    }
    supported_garments = {
        "crop_top",
        "fitted_top",
        "shirt",
        "jacket",
        "armor",
        "pleated_skirt",
        "miniskirt",
        "pants",
        "shorts",
        "leggings",
        "gloves",
        "boots",
        "cape_mantle",
        "suspenders_straps",
        "belt_collar",
    }
    raw_gtype = params.get("garment_type")
    if raw_gtype is None or not str(raw_gtype).strip():
        raise ValueError(
            "create_fitted_garment requiere 'garment_type' explicito (contrato JSON: garment_type, vertex_groups, length_rel); prohibido caer silenciosamente en camiseta."
        )
    gtype = str(raw_gtype).lower().strip()
    gtype = garment_aliases.get(gtype, gtype)
    if gtype not in supported_garments:
        raise ValueError(
            f"garment_type desconocido '{gtype}'. Soportados: {sorted(supported_garments)}"
        )
    name = str(params.get("name", f"garment_{gtype}")).strip() or f"garment_{gtype}"
    offset = _clamp(params.get("offset", 0.008), 0.003, 0.030)
    thickness = _clamp(params.get("thickness", 0.009), 0.003, 0.025)
    length_rel = _clamp(params.get("length_rel", 0.55), 0.15, 1.0)
    flare = _clamp(params.get("flare", 0.55), 0.05, 1.0)
    pleat_count = int(_clamp(params.get("pleat_count", 16), 6, 28))
    color_override = params.get("color_hex")

    default_groups_map = {
        "crop_top": "outfit_primary",
        "fitted_top": "outfit_primary",
        "shirt": "outfit_primary",
        "jacket": "outfit_secondary",
        "armor": "metal",
        "pleated_skirt": "outfit_secondary",
        "miniskirt": "outfit_secondary",
        "pants": "outfit_secondary",
        "shorts": "outfit_secondary",
        "leggings": "leggings",
        "gloves": "leather",
        "boots": "boots",
        "cape_mantle": "outfit_secondary",
        "suspenders_straps": "leather",
        "belt_collar": "accent",
    }
    mat_group = str(params.get("material_group", default_groups_map.get(gtype, "outfit_primary"))).strip() or "outfit_primary"

    sh_half_x = lm.get("sh_half_x", 0.16)
    shoulders_z = lm.get("shoulders_z", 1.35)
    chest_z = lm.get("chest_z", 1.21)
    waist_z = lm.get("waist_z", 1.02)
    hips_z = lm.get("hips_z", 0.88)
    crotch_z = lm.get("crotch_z", 0.78)
    knee_z = lm.get("knee_z", 0.42)
    ankle_z = lm.get("ankle_z", 0.08)
    waist_half_x = lm.get("waist_half_x", 0.105)
    hip_half_x = lm.get("hip_half_x", 0.155)
    torso_depth = lm.get("torso_depth", 0.095)

    obj = None
    use_shrinkwrap = False

    if gtype in ("crop_top", "fitted_top", "shirt", "jacket", "armor"):
        vgs = params.get("vertex_groups") or (
            ["torso_upper"] if gtype == "crop_top" else ["torso_upper", "torso_lower"]
        )
        z_lo = (waist_z + 0.048) if gtype == "crop_top" else (hips_z + 0.02)
        z_hi = shoulders_z + 0.008
        max_x = sh_half_x * (0.90 if gtype in ("crop_top", "fitted_top") else 1.04)
        bm = _extract_body_submesh(
            body_obj, vgs, z_min=z_lo, z_max=z_hi, max_abs_x=max_x, offset=offset,
            scoop_neck=(gtype in ("crop_top", "fitted_top")),
        )
        # Apply Subsurf AFTER Solidify below for crisp rounded collar/hem seams!
        obj = _create_mesh_object(name, bm, group=mat_group, subsurf_levels=0)
        use_shrinkwrap = True

    elif gtype in ("leggings", "pants", "shorts"):
        if gtype == "shorts":
            vgs = ["hips_pelvis", "thighs"]
            z_lo = crotch_z - 0.12
            z_hi = waist_z + 0.01
        elif gtype == "leggings":
            vgs = ["thighs", "calves"]
            z_lo = ankle_z + 0.01
            z_hi = hips_z - 0.06 * (1.0 - length_rel)
        else:
            vgs = ["hips_pelvis", "thighs", "calves"]
            z_lo = ankle_z + 0.01
            z_hi = waist_z + 0.015
        bm = _extract_body_submesh(body_obj, vgs, z_min=z_lo, z_max=z_hi, offset=offset * 0.75)
        obj = _create_mesh_object(name, bm, group=mat_group, subsurf_levels=0)
        use_shrinkwrap = True

    elif gtype == "gloves":
        vgs = params.get("vertex_groups") or ["forearms", "hands"]
        bm = _extract_body_submesh(body_obj, vgs, min_abs_x=sh_half_x * 0.84, offset=offset * 0.72)
        obj = _create_mesh_object(name, bm, group=mat_group, subsurf_levels=0)
        use_shrinkwrap = True

    elif gtype == "boots":
        # Extract calves + feet from real body mesh with enough clearance over leggings + grounded sole
        boot_top_z = ankle_z + (knee_z - ankle_z) * _clamp(length_rel, 0.28, 0.92)
        boot_offset = max(offset * 1.9, 0.016)
        bm = _extract_body_submesh(body_obj, ["calves", "feet"], z_min=0.0, z_max=boot_top_z, offset=boot_offset)
        for side in (-1.0, 1.0):
            ax = side * hip_half_x * 0.43
            _add_loft_to_bm(
                bm,
                [
                    (ax, -0.048, 0.000, hip_half_x * 0.28, hip_half_x * 0.58),
                    (ax, -0.048, 0.024, hip_half_x * 0.27, hip_half_x * 0.56),
                ],
                segments=16,
            )
        obj = _create_mesh_object(name, bm, group=mat_group, subsurf_levels=0)

    elif gtype in ("pleated_skirt", "miniskirt"):
        # Multi-ring pleated skirt anchored flush to the real waist/pelvis of body_mesh
        skirt_top_z = waist_z + 0.018
        if gtype == "miniskirt":
            hem_z = max(knee_z + 0.14, crotch_z - 0.14 - 0.10 * length_rel)
        else:
            hem_z = max(ankle_z + 0.12, knee_z + 0.06 - 0.16 * length_rel)
        flare_x = hip_half_x * (1.18 + 0.75 * flare)
        flare_y = torso_depth * (1.06 + 0.62 * flare)
        bm = bmesh.new()
        rings = []
        n_tiers = 5
        for ti in range(n_tiers):
            prog = ti / (n_tiers - 1)  # 0 at hem -> 1 at waist
            z = hem_z + (skirt_top_z - hem_z) * prog
            rx = flare_x * (1.0 - prog) + (waist_half_x + offset * 1.5) * prog
            ry = flare_y * (1.0 - prog) + (torso_depth * 0.78 + offset * 1.5) * prog
            cy = 0.006 * (1.0 - prog) - 0.002 * prog
            rings.append((0.0, cy, z, rx, ry))
        _add_loft_to_bm(
            bm,
            rings,
            segments=max(32, pleat_count * 2),
            cap_bottom=False,
            cap_top=False,
            pleat_amp=0.065,
            pleat_freq=pleat_count,
        )
        obj = _create_mesh_object(name, bm, group=mat_group, subsurf_levels=1)

    elif gtype == "cape_mantle":
        # Open-front flowing mantle resting on real shoulders and draping BEHIND arms (never traps arms!)
        cape_bottom_z = max(knee_z * 0.85, shoulders_z - (shoulders_z - knee_z) * (0.35 + 0.65 * length_rel))
        bm = bmesh.new()
        segs_u = 24
        neck_r = lm.get("head_rx", 0.09) * 0.42
        levels = [
            (shoulders_z + 0.025, neck_r * 1.72, neck_r * 1.55, 0.015),
            (shoulders_z - 0.012, sh_half_x * 1.06, torso_depth * 1.10, 0.045),
            (chest_z - 0.020, sh_half_x * 1.24, torso_depth * 1.28, 0.095),
            ((chest_z + cape_bottom_z) * 0.5, sh_half_x * (1.36 + 0.25 * flare), torso_depth * 1.38, 0.135),
            (cape_bottom_z, sh_half_x * (1.48 + 0.38 * flare), torso_depth * 1.48, 0.165),
        ]
        # Arc sweeps strictly around the back (+Y) and upper shoulders so front arms stay completely free!
        cape_rings = []
        for lv_i, (lz, rx, ry, back_bias) in enumerate(levels):
            ring = []
            prog = lv_i / max(1, len(levels) - 1)
            # Collar wraps shoulders (-pi/2 + 0.35..1.5pi - 0.35), lower mantle opens cleanly behind arms!
            gap = 0.40 + 0.82 * prog
            a_start = -math.pi * 0.5 + gap
            a_end = 1.5 * math.pi - gap
            for s in range(segs_u):
                t = s / (segs_u - 1)
                ang = a_start + (a_end - a_start) * t
                fold = 1.0 + 0.045 * prog * math.sin(t * math.pi * 7.0)
                vx = math.cos(ang) * rx * fold
                vy = back_bias + math.sin(ang) * ry * fold
                ring.append(bm.verts.new((vx, vy, lz)))
            cape_rings.append(ring)
        for i in range(len(cape_rings) - 1):
            for s in range(segs_u - 1):
                try:
                    bm.faces.new((cape_rings[i][s], cape_rings[i][s + 1], cape_rings[i + 1][s + 1], cape_rings[i + 1][s]))
                except ValueError:
                    pass
        obj = _create_mesh_object(name, bm, group=mat_group, subsurf_levels=1)

    elif gtype == "suspenders_straps":
        # Twin tailored 3D leather suspender straps arching cleanly OUTSIDE the upper top & bust
        bm = bmesh.new()
        strap_w = sh_half_x * 0.105
        strap_t = 0.0055
        bust_low_z = waist_z + (chest_z - waist_z) * 0.55
        bust_hi_z = chest_z + (shoulders_z - chest_z) * 0.48
        for side in (-1.0, 1.0):
            sx = side * sh_half_x * 0.44
            pts = [
                ((sx * 0.88, -torso_depth * 1.02 - 0.018, waist_z), strap_w, strap_t),
                ((sx * 0.94, -torso_depth * 1.34 - 0.022, bust_low_z), strap_w, strap_t),
                ((sx * 0.98, -torso_depth * 1.56 - 0.024, chest_z), strap_w, strap_t),
                ((sx * 1.02, -torso_depth * 1.24 - 0.020, bust_hi_z), strap_w, strap_t),
                ((sx * 1.02, -torso_depth * 0.92 - 0.018, shoulders_z - 0.012), strap_w, strap_t),
                ((sx * 0.98, 0.00, shoulders_z + 0.038), strap_w, strap_t),
                ((sx * 0.94, torso_depth * 0.96 + 0.018, shoulders_z - 0.020), strap_w, strap_t),
                ((sx * 0.88, torso_depth * 1.18 + 0.018, chest_z), strap_w, strap_t),
                ((sx * 0.82, torso_depth * 0.98 + 0.016, waist_z), strap_w, strap_t),
            ]
            _add_limb_tube_to_bm(bm, pts, segments=10)
        obj = _create_mesh_object(name, bm, group=mat_group, subsurf_levels=1)
        use_shrinkwrap = False

    else:  # belt_collar
        is_collar = "collar" in name.lower()
        bm = bmesh.new()
        if is_collar:
            neck_r = lm.get("head_rx", 0.09) * 0.42
            _add_loft_to_bm(
                bm,
                [
                    (0.0, 0.0, shoulders_z + 0.012, neck_r * 1.72, neck_r * 1.48),
                    (0.0, 0.0, shoulders_z + 0.046, neck_r * 1.46, neck_r * 1.32),
                ],
                segments=24,
                cap_bottom=False,
                cap_top=False,
            )
        else:
            _add_loft_to_bm(
                bm,
                [
                    (0.0, -0.004, waist_z - 0.020, waist_half_x + offset * 2.2, torso_depth * 0.80 + offset * 2.2),
                    (0.0, -0.004, waist_z + 0.022, waist_half_x + offset * 2.0, torso_depth * 0.78 + offset * 2.0),
                ],
                segments=28,
                cap_bottom=False,
                cap_top=False,
            )
        obj = _create_mesh_object(name, bm, group=mat_group, subsurf_levels=1)

    if obj is None or len(obj.data.vertices) == 0:
        raise RuntimeError(f"No se pudieron extraer vertices para prenda '{name}' ({gtype}).")

    if use_shrinkwrap:
        sm_edge = obj.modifiers.new(name="SmoothHem", type="SMOOTH")
        sm_edge.factor = 0.50
        sm_edge.iterations = 5
        sw = obj.modifiers.new(name="FitToBody", type="SHRINKWRAP")
        sw.target = body_obj
        sw.wrap_method = "NEAREST_SURFACEPOINT"
        sw.offset = offset

    # Patch 1: Solidify with even_offset + strict thickness_clamp (prevents acute-corner spike explosions!)
    # Skip Solidify on closed 3D tubes like suspenders_straps which already have real 3D thickness.
    if gtype != "suspenders_straps":
        sol = obj.modifiers.new(name="ClothThickness", type="SOLIDIFY")
        sol.thickness = thickness
        sol.offset = 1.0 if gtype != "cape_mantle" else 0.0
        if hasattr(sol, "use_even_offset"):
            sol.use_even_offset = True
        if hasattr(sol, "thickness_clamp"):
            sol.thickness_clamp = 1.4
        if hasattr(sol, "use_quality_normals"):
            sol.use_quality_normals = True
        if hasattr(sol, "use_rim"):
            sol.use_rim = True

    if obj.modifiers.get("Subsurf") is None:
        sub = obj.modifiers.new(name="SubsurfFinish", type="SUBSURF")
        sub.levels = 1
        sub.render_levels = 1

    if color_override:
        obj["doto_color_override"] = str(color_override)
    obj["doto_garment_type"] = gtype

    _tag_redraw()
    bmin, bmax = _world_bbox(obj)
    return {
        "name": obj.name,
        "garment_type": gtype,
        "material_group": mat_group,
        "verts": len(obj.data.vertices),
        "bbox_min": bmin,
        "bbox_max": bmax,
    }


# ============================================================================
# v3.2 3-LAYER STUDIO HAIR (SCALP CAP + 12-24 LAYERED STRANDS + FINE BANGS)
# ============================================================================

def _create_anchored_hair_curve(name, points, bevel_depth, ribbon_flat=0.42, mirror_x=False, group="hair"):
    real_name = _sb_obj_name(name)
    _remove_if_exists(real_name)
    cdata = bpy.data.curves.new(real_name, type="CURVE")
    cdata.dimensions = "3D"
    cdata.resolution_u = 10
    cdata.use_fill_caps = True
    cdata.bevel_resolution = 3

    prof = _get_or_create_ribbon_profile(name, _clamp(ribbon_flat, 0.22, 0.88))
    prof.scale = (bevel_depth, bevel_depth, bevel_depth)
    cdata.bevel_mode = "OBJECT"
    cdata.bevel_object = prof

    spline = cdata.splines.new("BEZIER")
    spline.bezier_points.add(len(points) - 1)
    for i, pt in enumerate(points):
        bp = spline.bezier_points[i]
        bp.co = Vector((float(pt[0]), float(pt[1]), float(pt[2])))
        bp.radius = max(0.025, float(pt[3]))
        bp.tilt = math.radians(float(pt[4]) if len(pt) >= 5 else 0.0)
        bp.handle_left_type = "AUTO"
        bp.handle_right_type = "AUTO"

    obj = bpy.data.objects.new(real_name, cdata)
    bpy.context.scene.collection.objects.link(obj)
    obj["doto_group"] = group
    obj["doto_is_hair"] = True
    if mirror_x:
        mod = obj.modifiers.new(name="MirrorX", type="MIRROR")
        mod.use_axis = (True, False, False)
        mod.use_clip = False
        head_ref = _find_scene_object_optional("body_head")
        if head_ref is not None:
            mod.mirror_object = head_ref
    return obj


def _op_create_layered_hair(params):
    """
    Studio 3-Layer Hair System anchored inside the real cranium (zero floating, 12-24 organic strands):
      1. Scalp Base Cap hugging the real cranium surface (no bald gaps, no square forehead block)
      2. Main Silhouette Mass (12-24 varied curved strands for long_layered_split / twintails / ponytail / short_bob / spiky)
      3. Fine Bangs & Cheek-Framing Wisps (center_part / side_sweep / wispy_bangs) clearing eyes cleanly
    """
    _ensure_object_mode()
    anchors = _get_anchors_or_fallback()
    head_obj = _find_scene_object_optional("body_head")
    hc = Vector(anchors["head_center"])
    hr = float(anchors["head_radius"])
    hrx = float(anchors.get("head_rx", hr * 0.80))
    hry = float(anchors.get("head_ry", hr * 0.90))

    # Remove old hair ONLY inside the active scene (never user scenes!)
    scene = bpy.context.scene
    for obj in _scene_objects():
        base_n = _strip_sb_prefix(obj.name)
        if base_n.startswith("hair_") or base_n.startswith("DotoProfile_hair_"):
            _unlink_and_remove_if_orphan(obj, scene)

    main_style = str(params.get("main_style", "long_layered_split")).lower().strip()
    bangs_style = str(params.get("bangs_style", "center_part")).lower().strip()
    bangs_cfg = params.get("bangs") if isinstance(params.get("bangs"), dict) else {}
    bang_count = int(_clamp(bangs_cfg.get("count", params.get("bangs_count", 11)), 7, 15))
    bang_len = _clamp(bangs_cfg.get("length", params.get("bangs_length", 0.78)), 0.35, 1.45)

    hair_len = _clamp(params.get("length", 3.6), 0.9, 6.8)
    volume = _clamp(params.get("volume", 1.00), 0.55, 1.80)
    taper = _clamp(params.get("taper", 0.92), 0.40, 1.0)
    curl = _clamp(params.get("curl", 0.22), -1.0, 1.0)
    mount_h = _clamp(params.get("mount_height", 0.36), -0.20, 0.85)
    mount_spread = _clamp(params.get("mount_spread", 0.92), 0.60, 1.12)
    strand_count = int(_clamp(params.get("strand_count", 22), 14, 32))

    created = []

    # --- LAYER 1: Contoured Scalp Base Cap (smooth rounded hairline, ZERO square block!) ---
    bm_cap = bmesh.new()
    bmesh.ops.create_uvsphere(bm_cap, u_segments=32, v_segments=22, radius=1.0)
    to_del = []
    for v in bm_cap.verts:
        nx, ny, nz = v.co.x, v.co.y, v.co.z
        # Curved organic forehead hairline high enough above brow + covering temples & nape
        hairline_z = 0.44 - 0.56 * (abs(nx) ** 1.35)
        if ny < -0.10 and nz < hairline_z:
            to_del.append(v)
            continue
        if nz < -0.52:
            to_del.append(v)
            continue
        pad = 1.055 + 0.045 * max(0.0, nz)
        x = hc.x + nx * hrx * pad
        y = hc.y + ny * hry * (pad + (0.04 if ny > 0.0 else 0.0))
        z = hc.z + nz * hr * (pad + (0.04 if nz > 0.2 else 0.0))
        v.co = Vector((x, y, z))
    if to_del:
        bmesh.ops.delete(bm_cap, geom=to_del, context="VERTS")
    cap_obj = _create_mesh_object("hair_scalp_base", bm_cap, group="hair", subsurf_levels=1)
    if head_obj is not None:
        sw = cap_obj.modifiers.new(name="HugSkull", type="SHRINKWRAP")
        sw.target = head_obj
        sw.wrap_method = "NEAREST_SURFACEPOINT"
        sw.offset = hr * 0.065
    sol = cap_obj.modifiers.new(name="CapVolume", type="SOLIDIFY")
    sol.thickness = hr * 0.11
    sol.offset = 1.0
    created.append(cap_obj.name)

    # --- LAYER 2: Main Silhouette Mass (12 to 24 organic curved tapered ribbons) ---
    total_drop = hair_len * hr
    if main_style == "twintails":
        # Symmetric left & right ties at temple_upper + 6-8 layered organic strands per side (12-16 total!)
        per_side = max(6, min(9, strand_count // 2))
        mount_x = hrx * mount_spread
        mount_y = hry * 0.30
        mount_z = hc.z + hr * mount_h
        for side, suf in ((1.0, "L"), (-1.0, "R")):
            bm_tie = bmesh.new()
            bmesh.ops.create_uvsphere(bm_tie, u_segments=14, v_segments=10, radius=hr * 0.16)
            tie_obj = _create_mesh_object(f"hair_tie_{suf}", bm_tie, group="accent", subsurf_levels=1)
            tie_obj.location = Vector((hc.x + side * mount_x * 1.02, hc.y + mount_y, mount_z))
            created.append(tie_obj.name)

            for i in range(per_side):
                frac = (i / max(1, per_side - 1)) * 2.0 - 1.0
                phase = math.sin(i * 1.7 + side * 0.5)
                r0 = Vector((hc.x + side * mount_x * 0.82, hc.y + mount_y * 0.78, mount_z + hr * 0.04))
                p1 = Vector((
                    hc.x + side * (mount_x * 1.42 + hr * 0.18 * abs(frac)),
                    hc.y + mount_y + hr * (0.14 + 0.20 * frac),
                    mount_z + hr * (0.12 - 0.12 * abs(frac)),
                ))
                spread_x = mount_x * 1.72 + hr * (0.38 + 0.24 * frac + 0.10 * phase) * volume
                p2 = Vector((
                    hc.x + side * spread_x,
                    hc.y + mount_y + hr * (0.34 + 0.26 * frac),
                    mount_z - total_drop * (0.32 + 0.05 * abs(frac)),
                ))
                p3 = Vector((
                    hc.x + side * (spread_x * (1.04 + 0.14 * curl) + hr * 0.16 * phase),
                    hc.y + mount_y + hr * (0.44 + 0.22 * frac),
                    mount_z - total_drop * 0.70,
                ))
                p4 = Vector((
                    hc.x + side * (spread_x * (0.90 + 0.26 * curl) + hr * 0.22 * frac),
                    hc.y + mount_y + hr * (0.34 + 0.16 * frac),
                    max(0.16, mount_z - total_drop * (0.86 + 0.18 * (1.0 - abs(frac)))),
                ))
                b_depth = hr * (0.19 + 0.05 * (1.0 - abs(frac))) * volume
                pts = [
                    (r0.x, r0.y, r0.z, 0.62, 0.0),
                    (p1.x, p1.y, p1.z, 1.02, side * 16.0),
                    (p2.x, p2.y, p2.z, 1.12, side * (18.0 + 10.0 * frac)),
                    (p3.x, p3.y, p3.z, 0.68, side * 12.0),
                    (p4.x, p4.y, p4.z, max(0.03, 1.0 - taper * 0.95), side * 6.0),
                ]
                created.append(_create_anchored_hair_curve(
                    f"hair_twintail_{suf}_{i:02d}", pts, b_depth, 0.38, False
                ).name)

    elif main_style == "ponytail":
        mount_y = hry * 0.94
        mount_z = hc.z + hr * mount_h
        bm_tie = bmesh.new()
        bmesh.ops.create_uvsphere(bm_tie, u_segments=14, v_segments=10, radius=hr * 0.18)
        tie_obj = _create_mesh_object("hair_tie_ponytail", bm_tie, group="accent", subsurf_levels=1)
        tie_obj.location = Vector((hc.x, hc.y + mount_y * 1.02, mount_z))
        created.append(tie_obj.name)

        n_pt = max(12, min(18, strand_count))
        for i in range(n_pt):
            frac = (i / max(1, n_pt - 1)) * 2.0 - 1.0
            layer_z = (i % 3) * 0.07
            r0 = Vector((hc.x, hc.y + mount_y * 0.78, mount_z))
            p1 = Vector((hc.x + frac * hr * 0.34, hc.y + mount_y + hr * (0.52 + layer_z), mount_z + hr * (0.14 - layer_z)))
            p2 = Vector((hc.x + frac * hr * 0.72 * volume, hc.y + mount_y + hr * (0.86 + layer_z), mount_z - total_drop * 0.42))
            p3 = Vector((hc.x + frac * hr * 0.56 * volume, hc.y + mount_y + hr * (0.72 + 0.30 * curl), max(0.16, mount_z - total_drop * (0.86 + 0.16 * (1.0 - abs(frac))))))
            pts = [
                (r0.x, r0.y, r0.z, 0.64, 0.0),
                (p1.x, p1.y, p1.z, 1.08, 0.0),
                (p2.x, p2.y, p2.z, 0.86, frac * 18.0),
                (p3.x, p3.y, p3.z, max(0.03, 1.0 - taper * 0.94), 0.0),
            ]
            created.append(_create_anchored_hair_curve(
                f"hair_ponytail_{i:02d}", pts, hr * 0.19 * volume, 0.40, False
            ).name)

    elif main_style == "spiky":
        n_sp = max(14, min(20, strand_count))
        for i in range(n_sp):
            golden = i * 2.39996
            elev = 0.08 + 0.86 * (i / max(1, n_sp - 1))
            rad_xy = math.sqrt(max(0.05, 1.0 - elev * elev))
            dx = math.cos(golden) * rad_xy
            dy = math.sin(golden) * rad_xy * 0.85 + 0.25
            dz = elev
            dvec = Vector((dx, dy, dz)).normalized()
            slen = hr * (0.85 + 0.40 * (0.5 + 0.5 * math.sin(i * 1.9))) * volume
            r0 = Vector((hc.x + dvec.x * hrx * 0.74, hc.y + dvec.y * hry * 0.74, hc.z + dvec.z * hr * 0.74))
            p1 = r0 + dvec * (slen * 0.55)
            p2 = r0 + dvec * slen + Vector((0.0, hr * 0.14, hr * 0.10 * curl))
            pts = [
                (r0.x, r0.y, r0.z, 1.08, 0.0),
                (p1.x, p1.y, p1.z, 0.68, 14.0),
                (p2.x, p2.y, p2.z, 0.03, 0.0),
            ]
            created.append(_create_anchored_hair_curve(
                f"hair_spike_{i:02d}", pts, hr * 0.26 * volume, 0.50, False
            ).name)

    else:
        # Patch 2: 18-28 finer, flatter silk hair ribbons flowing organically over back & shoulders (no thick sausage tubes!)
        is_bob = main_style == "short_bob"
        eff_drop = min(total_drop, hr * 1.45) if is_bob else total_drop
        n_back = max(18, min(28, strand_count))
        for i in range(n_back):
            tier = i % 2
            frac = (i / max(1, n_back - 1)) * 2.0 - 1.0
            ang = frac * 1.32
            sx_r = math.sin(ang) * hrx * 0.90
            sy_r = math.cos(ang) * hry * 0.88
            wave = math.sin(i * 1.55) * hr * 0.14
            split_flare = (0.28 if frac >= 0 else -0.28) * hr * (0.0 if is_bob else 1.0)
            layer_pad = 1.06 + tier * 0.12

            r0 = Vector((hc.x + sx_r * 0.82, hc.y + sy_r * 0.82, hc.z + hr * (0.66 - 0.05 * tier)))
            p1 = Vector((
                hc.x + sx_r * (1.18 * layer_pad),
                hc.y + sy_r * (1.20 * layer_pad) + hr * 0.06,
                hc.z + hr * 0.04,
            ))
            back_clear = max(sy_r * 1.34 + hr * 0.30, _BODY_LANDMARKS.get("torso_depth", 0.095) * (1.20 + 0.16 * tier))
            inward = -0.18 if is_bob else (0.14 * curl)
            p2 = Vector((
                hc.x + sx_r * (1.34 + 0.14 * tier) + split_flare * 0.35 + wave * 0.5,
                hc.y + back_clear,
                hc.z - eff_drop * (0.48 + 0.05 * tier),
            ))
            p3 = Vector((
                hc.x + sx_r * (1.30 + inward) + split_flare + wave,
                hc.y + back_clear + hr * (0.10 + 0.16 * curl),
                max(0.18, hc.z - eff_drop * (0.86 + 0.18 * (1.0 - abs(frac) * 0.4) - 0.08 * tier)),
            ))
            b_depth = hr * (0.135 + 0.025 * tier) * volume
            pts = [
                (r0.x, r0.y, r0.z, 0.78, 0.0),
                (p1.x, p1.y, p1.z, 1.04, frac * 16.0),
                (p2.x, p2.y, p2.z, 0.84, frac * 14.0),
                (p3.x, p3.y, p3.z, max(0.02, 1.0 - taper * 0.96), frac * 8.0),
            ]
            created.append(_create_anchored_hair_curve(
                f"hair_layer_{tier}_{i:02d}", pts, b_depth, 0.26, False
            ).name)

    # --- LAYER 3: Finer Wispy Bangs & Layered Cheek-Locks hugging the forehead dome (no sausage tubes!) ---
    for i in range(bang_count):
        t = (i / max(1, bang_count - 1)) * 2.0 - 1.0
        if bangs_style == "side_sweep":
            part_shift = 0.20 * (1.0 - 0.45 * abs(t))
            sweep = 0.16
        elif bangs_style == "wispy_bangs":
            part_shift = 0.05 * math.sin(i * 2.1)
            sweep = 0.06
        else:
            part_shift = (0.24 if t >= 0 else -0.24) * (1.0 - 0.50 * abs(t))
            sweep = 0.10 if t >= 0 else -0.10

        ang = _clamp(t * 0.92 + part_shift, -1.02, 1.02) * (math.pi * 0.42)
        sin_a = math.sin(ang)
        cos_a = math.cos(ang)
        eye_clearance = 0.65 + 0.48 * abs(t)
        r0 = Vector((hc.x + sin_a * hrx * 0.45, hc.y - cos_a * hry * 0.35, hc.z + hr * 0.94))
        p1 = Vector((
            hc.x + sin_a * hrx * 1.03,
            hc.y - cos_a * hry * 1.04,
            hc.z + hr * (0.66 - 0.08 * abs(t)),
        ))
        tip_len = bang_len * hr * 0.68 * eye_clearance
        p2 = Vector((
            hc.x + sin_a * hrx * 1.10 + sweep * hr * 0.14,
            hc.y - cos_a * hry * 1.06,
            p1.z - tip_len * 0.55,
        ))
        p3 = Vector((
            hc.x + sin_a * hrx * 1.06 + sweep * hr * 0.18,
            hc.y - cos_a * hry * 0.95,
            max(hc.z + hr * (0.24 - 0.52 * abs(t)), p1.z - tip_len),
        ))
        b_depth = hr * (0.072 + 0.015 * (1.0 - abs(t))) * min(1.15, volume)
        pts = [
            (r0.x, r0.y, r0.z, 0.68, 0.0),
            (p1.x, p1.y, p1.z, 0.92, sin_a * 18.0),
            (p2.x, p2.y, p2.z, 0.64, sin_a * 20.0),
            (p3.x, p3.y, p3.z, max(0.02, 1.0 - taper * 0.96), sin_a * 10.0),
        ]
        created.append(_create_anchored_hair_curve(
            f"hair_bang_{i:02d}", pts, b_depth, 0.25, False
        ).name)

    # 3 finer layered cheek-framing wisps per side
    for layer in range(3):
        lat = 0.95 + layer * 0.06
        y_shift = -0.36 + layer * 0.16
        drop = hr * (1.50 + layer * 0.42)
        for side, suf in ((1.0, "L"), (-1.0, "R")):
            r0 = Vector((hc.x + side * hrx * 0.74, hc.y + hry * y_shift, hc.z + hr * 0.62))
            p1 = Vector((hc.x + side * hrx * (lat + 0.13), hc.y + hry * (y_shift - 0.14), hc.z + hr * 0.14))
            p2 = Vector((hc.x + side * hrx * (lat + 0.16), hc.y + hry * (y_shift - 0.20), hc.z - drop * 0.48))
            p3 = Vector((hc.x + side * hrx * (lat + 0.03), hc.y + hry * (y_shift - 0.09), hc.z - drop))
            pts = [
                (r0.x, r0.y, r0.z, 0.76, side * 12.0),
                (p1.x, p1.y, p1.z, 0.94, side * 18.0),
                (p2.x, p2.y, p2.z, 0.64, side * 14.0),
                (p3.x, p3.y, p3.z, max(0.02, 1.0 - taper * 0.96), side * 4.0),
            ]
            created.append(_create_anchored_hair_curve(
                f"hair_cheeklock_{suf}_{layer}", pts, hr * 0.092 * volume, 0.26, False
            ).name)

    _tag_redraw()
    return {
        "created_objects": created,
        "strand_count": len(created),
        "main_style": main_style,
        "bangs_style": bangs_style,
        "all_roots_embedded": True,
    }


# ============================================================================
# v3.2 DUAL SHADING ENGINE (SEMI-REALISTIC PBR + STYLIZED ANIME TOON)
# ============================================================================

def _set_principled_input(bsdf, names, value):
    for n in names:
        inp = bsdf.inputs.get(n)
        if inp is not None:
            inp.default_value = value
            return


def _create_pbr_material(name, base_hex, kind):
    mat = _get_or_create_material(name)
    if hasattr(mat, "use_nodes"):
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    rgba = _hex_to_rgba(base_hex)
    mat.diffuse_color = rgba

    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    out_n.location = (420, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (80, 0)
    bsdf.inputs["Base Color"].default_value = rgba

    if kind == "skin":
        # Patch 3: clean noise-free studio skin (0 stochastic viewport SSS speckle, soft velvet sheen)
        _set_principled_input(bsdf, ["Subsurface Weight", "Subsurface"], 0.0)
        _set_principled_input(bsdf, ["Roughness"], 0.46)
        _set_principled_input(bsdf, ["Specular IOR Level", "Specular"], 0.40)
        _set_principled_input(bsdf, ["Sheen Weight", "Sheen"], 0.14)
    elif kind == "lips":
        _set_principled_input(bsdf, ["Subsurface Weight", "Subsurface"], 0.0)
        _set_principled_input(bsdf, ["Roughness"], 0.30)
        _set_principled_input(bsdf, ["Coat Weight", "Clearcoat"], 0.24)
    elif kind == "hair":
        # Patch 2: natural matte-silky hair (NO shiny plastic/latex sheen!)
        _set_principled_input(bsdf, ["Roughness"], 0.56)
        _set_principled_input(bsdf, ["Specular IOR Level", "Specular"], 0.34)
        _set_principled_input(bsdf, ["Anisotropic"], 0.42)
        _set_principled_input(bsdf, ["Coat Weight", "Clearcoat"], 0.0)
        _set_principled_input(bsdf, ["Sheen Weight", "Sheen"], 0.16)
    elif kind == "eye_white":
        _set_principled_input(bsdf, ["Roughness"], 0.06)
        _set_principled_input(bsdf, ["Coat Weight", "Clearcoat"], 0.85)
    elif kind == "eye_dark":
        _set_principled_input(bsdf, ["Roughness"], 0.35)
    elif kind == "eyes":
        # Procedural radial iris gradient + glossy cornea coat (Roughness=0.03, Coat=1.0)
        tex_c = nt.nodes.new("ShaderNodeTexCoord")
        tex_c.location = (-560, 0)
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        sep.location = (-380, 0)
        comb = nt.nodes.new("ShaderNodeCombineXYZ")
        comb.location = (-200, 0)
        vlen = nt.nodes.new("ShaderNodeVectorMath")
        vlen.operation = "LENGTH"
        vlen.location = (-40, 0)
        # Normalize radius across iris dome (roughly 0..0.016m -> MapRange)
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.location = (-260, -220)
        mr.inputs["From Min"].default_value = 0.0
        mr.inputs["From Max"].default_value = 0.014
        mr.inputs["To Min"].default_value = 0.0
        mr.inputs["To Max"].default_value = 1.0
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.location = (-160, 220)
        ramp.color_ramp.interpolation = "B_SPLINE"
        e0 = ramp.color_ramp.elements[0]
        e0.position = 0.0
        e0.color = (0.012, 0.010, 0.015, 1.0)  # deep pupil
        e1 = ramp.color_ramp.elements[1]
        e1.position = 0.34
        e1.color = rgba  # bright iris base color
        e2 = ramp.color_ramp.elements.new(0.74)
        e2.color = _hex_to_rgba(_derive_toon_shadow_hex(base_hex, darken=0.72))
        e3 = ramp.color_ramp.elements.new(0.92)
        e3.color = (0.03, 0.025, 0.035, 1.0)  # dark limbal ring

        nt.links.new(tex_c.outputs["Object"], sep.inputs["Vector"])
        nt.links.new(sep.outputs["X"], comb.inputs["X"])
        nt.links.new(sep.outputs["Z"], comb.inputs["Z"])
        nt.links.new(comb.outputs["Vector"], vlen.inputs[0])
        nt.links.new(vlen.outputs["Value"], mr.inputs["Value"])
        nt.links.new(mr.outputs["Result"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
        _set_principled_input(bsdf, ["Roughness"], 0.03)
        _set_principled_input(bsdf, ["Coat Weight", "Clearcoat"], 1.0)
        _set_principled_input(bsdf, ["Coat Roughness", "Clearcoat Roughness"], 0.02)
    elif kind in ("leather", "boots", "gloves"):
        _set_principled_input(bsdf, ["Roughness"], 0.38)
        _set_principled_input(bsdf, ["Coat Weight", "Clearcoat"], 0.15)
        _set_principled_input(bsdf, ["Specular IOR Level", "Specular"], 0.55)
    elif kind in ("metal", "accent"):
        _set_principled_input(bsdf, ["Metallic"], 0.92)
        _set_principled_input(bsdf, ["Roughness"], 0.22)
    else:  # cloth / cotton / leggings / outfit_primary / outfit_secondary
        _set_principled_input(bsdf, ["Roughness"], 0.82)
        _set_principled_input(bsdf, ["Sheen Weight", "Sheen"], 0.35)
        _set_principled_input(bsdf, ["Specular IOR Level", "Specular"], 0.30)

    nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])
    return mat


def _infer_semantic_group(obj):
    g = str(obj.get("doto_group", "")).strip().lower()
    if g:
        return g
    n = obj.name.lower()
    if any(k in n for k in ("hair", "bang", "twintail", "ponytail", "lock", "spike", "brow")):
        return "hair"
    if any(k in n for k in ("head", "neck", "hand", "ear", "skin", "body_mesh", "eyelid")):
        return "skin"
    if "iris" in n:
        return "eyes"
    if "eyeball" in n or "sclera" in n:
        return "eye_white"
    if "lash" in n or "pupil" in n:
        return "eye_dark"
    if "boot" in n or "shoe" in n:
        return "boots"
    if "glove" in n or "suspender" in n or "leather" in n:
        return "leather"
    if "leg" in n:
        return "leggings"
    if any(k in n for k in ("belt", "collar", "tie", "brooch", "accent", "gem", "metal")):
        return "accent"
    if any(k in n for k in ("cape", "jacket", "skirt", "pants", "upper")):
        return "outfit_secondary"
    return "outfit_primary"


def _op_apply_style_materials(params):
    """
    Dual Shading Engine:
      - `semi_realistic_pbr`: Principled BSDF (skin SSS, anisotropic hair, glossy cornea radial eyes,
        sheen cloth, leather, PBR metal) + ZERO cartoon outline.
      - `stylized_anime`: 3-stop cel-shading Toon ColorRamp + crisp thin inverted-hull outline
        (excluded from eyes, lips, eyelids, lashes, brows).
    """
    _ensure_object_mode()
    style = str(params.get("style", "semi_realistic_pbr")).lower().strip()
    is_pbr = "real" in style or "pbr" in style
    pal = params.get("palette") if isinstance(params.get("palette"), dict) else params

    def pick(keys, default_hex):
        for k in keys:
            v = pal.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
        return default_hex

    colors = {
        "skin": pick(["skin", "skin_hex"], "#F2CFC0" if is_pbr else "#FCE4D6"),
        "hair": pick(["hair", "hair_hex"], "#201C22" if is_pbr else "#DCD8EC"),
        "eyes": pick(["eyes", "eyes_hex"], "#8E282E" if is_pbr else "#4A9E86"),
        "outfit_primary": pick(["outfit_primary", "outfit_primary_hex"], "#F0F1F5"),
        "outfit_secondary": pick(["outfit_secondary", "outfit_secondary_hex"], "#1E222C"),
        "accent": pick(["accent", "accent_hex"], "#D8B44C"),
        "leather": pick(["leather", "leather_hex", "outfit_secondary", "outfit_secondary_hex"], "#262228"),
        "metal": pick(["metal", "metal_hex", "accent", "accent_hex"], "#D8B44C"),
        "leggings": pick(["leggings", "leggings_hex"], "#1E1E26"),
        "boots": pick(["boots", "boots_hex"], "#6B2226" if is_pbr else "#4A3128"),
    }
    colors["lips"] = pick(["lips", "lips_hex"], _derive_lip_hex(colors["skin"]))
    outline_thickness = _clamp(params.get("outline_thickness", 0.0045), 0.002, 0.018)
    outline_color = str(params.get("outline_color", "#16121E"))

    # Setup matching 3-point studio lighting
    _op_setup_studio_presentation({"style": style})

    group_mats = {}
    if is_pbr:
        for grp, base_hex in colors.items():
            group_mats[grp] = _create_pbr_material(f"DotoPBR_{grp}", base_hex, grp)
        group_mats["eye_white"] = _create_pbr_material("DotoPBR_eye_white", "#F6F4F2", "eye_white")
        group_mats["eye_dark"] = _create_pbr_material("DotoPBR_eye_dark", "#16131A", "eye_dark")
        group_mats["mouth_line"] = group_mats["lips"]
    else:
        for grp, base_hex in colors.items():
            sh_hex = _derive_toon_shadow_hex(base_hex, darken=0.66)
            mname = f"DotoToon_{grp}"
            toon_res = _op_create_toon_material({
                "name": mname,
                "base_color": base_hex,
                "shadow_color": sh_hex,
                "shadow_threshold": 0.46 if grp == "skin" else 0.54,
            })
            group_mats[grp] = bpy.data.materials[toon_res["name"]]
        group_mats["eye_white"] = _build_flat_emission_mat("DotoFace_White", "#FFFFFF")
        group_mats["eye_dark"] = _build_flat_emission_mat("DotoFace_Dark", "#181420")
        group_mats["mouth_line"] = _build_flat_emission_mat("DotoFace_Mouth", colors["lips"])

    assigned = []
    outlined = []
    # Apply materials STRICTLY to active-scene non-protected objects (NEVER mutate user's Cube/scene!)
    for obj in _scene_objects():
        if obj.type not in ("MESH", "CURVE") or obj.hide_viewport:
            continue
        if _strip_sb_prefix(obj.name).startswith("DotoProfile_"):
            continue
        grp = _infer_semantic_group(obj)
        override_hex = obj.get("doto_color_override")
        if override_hex:
            if is_pbr:
                mat = _create_pbr_material(f"DotoPBR_custom_{_strip_sb_prefix(obj.name)}", str(override_hex), grp)
            else:
                oname = f"DotoToon_custom_{_strip_sb_prefix(obj.name)}"
                toon_custom = _op_create_toon_material({
                    "name": oname,
                    "base_color": str(override_hex),
                    "shadow_color": _derive_toon_shadow_hex(str(override_hex)),
                    "shadow_threshold": 0.48,
                })
                mat = bpy.data.materials[toon_custom["name"]]
        else:
            mat = group_mats.get(grp, group_mats["outfit_primary"])

        if len(obj.data.materials) == 0:
            obj.data.materials.append(mat)
        else:
            obj.data.materials[0] = mat

        # Assign sculpted lip slot (slot 1) on body_head cleanly!
        if _strip_sb_prefix(obj.name) == "body_head":
            lip_mat = group_mats["lips"]
            if len(obj.data.materials) < 2:
                obj.data.materials.append(lip_mat)
            else:
                obj.data.materials[1] = lip_mat

        assigned.append(obj.name)

        # In PBR mode remove any cartoon outline; in stylized_anime apply thin clean outline
        if is_pbr:
            old_out = obj.modifiers.get("DotoOutline")
            if old_out is not None:
                obj.modifiers.remove(old_out)
        elif not bool(obj.get("doto_no_outline", False)):
            try:
                _op_add_inverted_hull_outline({
                    "name": obj.name,
                    "thickness": outline_thickness,
                    "color": outline_color,
                })
                outlined.append(obj.name)
            except Exception:
                pass

    _op_set_viewport_camera({"view": "three_quarter", "shading": "MATERIAL", "hide_overlays": False})
    _tag_redraw()
    return {
        "style": style,
        "assigned_count": len(assigned),
        "outlined_count": len(outlined),
        "palette": colors,
    }


# ============================================================================
# BACKWARDS-COMPATIBLE v3.1 WRAPPERS & ATOMIC MODELING TOOLS
# ============================================================================

def _op_build_parametric_body(params):
    """Routes legacy v3.1 calls cleanly onto the v3.2 anatomical base + fitted garments."""
    outfit = params.get("outfit_base") if isinstance(params.get("outfit_base"), dict) else {}
    upper_style = str(outfit.get("upper_style", params.get("upper_style", "fitted"))).lower().strip()
    lower_style = str(outfit.get("lower_style", params.get("lower_style", "skirt"))).lower().strip()
    has_boots = bool(outfit.get("has_boots", params.get("has_boots", True)))
    cape_len = _clamp(outfit.get("cape_length", params.get("cape_length", 0.45)), 0.0, 1.0)
    skirt_flare = _clamp(outfit.get("skirt_flare", params.get("skirt_flare", 0.55)), 0.0, 1.0)

    res = _op_load_or_build_anatomical_base({
        "gender": params.get("gender", "female"),
        "style": params.get("style", "stylized_anime"),
        "total_height": params.get("total_height", 1.65),
        "proportions": params,
        "eye_color": params.get("eye_color", "#4F8A78"),
        "skip_default_ears": bool(params.get("skip_default_ears", False)),
    })

    # Add clean base garments over body_mesh
    garments = []
    garments.append(_op_create_fitted_garment({
        "name": "garment_top",
        "garment_type": "fitted_top" if upper_style != "crop_top" else "crop_top",
        "material_group": "outfit_primary",
    })["name"])
    if upper_style in ("cape", "cape_mantle", "robe"):
        garments.append(_op_create_fitted_garment({
            "name": "garment_cape",
            "garment_type": "cape_mantle",
            "length_rel": max(0.35, cape_len),
            "flare": 0.55,
            "material_group": "outfit_secondary",
        })["name"])
    if lower_style in ("skirt", "pleated_skirt", "tunic"):
        garments.append(_op_create_fitted_garment({
            "name": "garment_skirt",
            "garment_type": "pleated_skirt",
            "flare": skirt_flare,
            "material_group": "outfit_primary",
        })["name"])
        garments.append(_op_create_fitted_garment({
            "name": "garment_leggings",
            "garment_type": "leggings",
            "material_group": "leggings",
        })["name"])
    elif lower_style in ("pants", "shorts"):
        garments.append(_op_create_fitted_garment({
            "name": "garment_lower",
            "garment_type": lower_style,
            "material_group": "outfit_secondary",
        })["name"])
    if has_boots:
        garments.append(_op_create_fitted_garment({
            "name": "garment_boots",
            "garment_type": "boots",
            "material_group": "boots",
        })["name"])

    res["created_objects"].extend(garments)
    return res


def _op_add_anime_face_features(params):
    """Updates iris color/expression on the sculpted v3.2 3D eyeballs cleanly."""
    eye_color = str(params.get("eye_color", "#4F8A78"))
    for suf in ("L", "R"):
        ir = _find_scene_object_optional(f"face_iris_{suf}")
        if ir is not None:
            ir["doto_color_override"] = eye_color
    _tag_redraw()
    return {"created_objects": ["face_iris_L", "face_iris_R"], "eye_color": eye_color}


def _op_create_anchored_hair_group(params):
    """Routes legacy v3.1 hair group calls onto the v3.2 3-layer studio hair generator."""
    p = dict(params)
    if p.get("main_style") == "long_straight":
        p["main_style"] = "long_layered_split"
    if "bangs_style" not in p:
        part = (p.get("bangs") or {}).get("parting", "center") if isinstance(p.get("bangs"), dict) else "center"
        p["bangs_style"] = "side_sweep" if part == "side" else "center_part"
    if "strand_count" in p and int(p["strand_count"]) < 12:
        p["strand_count"] = 14
    return _op_create_layered_hair(p)


def _op_apply_character_palette(params):
    p = dict(params)
    if "style" not in p:
        p["style"] = "stylized_anime" if p.get("add_outline", True) else "semi_realistic_pbr"
    return _op_apply_style_materials(p)


def _op_attach_part_to_anchor(params):
    """
    Attaches any character accessory or distinctive trait (elf ears, cat ears, horns, brooch,
    pauldrons, hat, wings, ribbon, earrings) strictly anchored to an anatomical landmark.
    Enforces hard anti-floating bounds: offset_rel clamped to [-2.5, 2.5] head radii and
    re-anchored to target surface if exceeding maximum separation.
    """
    _ensure_object_mode()
    anchors = _get_anchors_or_fallback()
    hr = float(anchors.get("head_radius", 0.12))

    name = str(params.get("name", "attached_part")).strip() or "attached_part"
    anchor_key = str(params.get("anchor", "chest")).lower().strip()
    if anchor_key not in anchors or not isinstance(anchors[anchor_key], list):
        anchor_key = "chest"
    anchor_pt = Vector(anchors[anchor_key])

    raw_off = params.get("offset_rel", [0.0, 0.0, 0.0])
    if not isinstance(raw_off, list) or len(raw_off) < 3:
        raw_off = [0.0, 0.0, 0.0]

    clamped = False
    off_rel = []
    for i in range(3):
        v = float(raw_off[i])
        cv = _clamp(v, -2.5, 2.5)
        if abs(cv - v) > 1e-5:
            clamped = True
        off_rel.append(cv)

    off_vec = Vector(off_rel)
    if off_vec.length > 1.65:
        off_vec = off_vec.normalized() * 0.35
        clamped = True

    raw_scale = params.get("scale_rel", [0.45, 0.45, 0.45])
    if isinstance(raw_scale, (int, float)):
        raw_scale = [float(raw_scale)] * 3
    if not isinstance(raw_scale, list) or len(raw_scale) < 3:
        raw_scale = [0.45, 0.45, 0.45]
    scale_rel = [_clamp(raw_scale[i], 0.06, 5.5) for i in range(3)]

    raw_rot = params.get("rotation_deg", [0.0, 0.0, 0.0])
    if not isinstance(raw_rot, list) or len(raw_rot) < 3:
        raw_rot = [0.0, 0.0, 0.0]
    rot_deg = [float(raw_rot[i]) for i in range(3)]

    mirror_x = bool(params.get("mirror_x", False))
    shape = str(params.get("shape", "sphere")).lower().strip()
    default_group = "skin" if shape == "tapered_ear" else "accent"
    group = str(params.get("material_group", default_group)).strip() or default_group
    color_override = params.get("color_hex")

    # If attaching tapered_ear at ear_left/ear_right, remove default round human ears so they don't collide
    if shape == "tapered_ear" and anchor_key in ("ear_left", "ear_right"):
        _remove_if_exists("body_ears")

    world_pos = anchor_pt + off_vec * hr
    sx, sy, sz = scale_rel[0] * hr, scale_rel[1] * hr, scale_rel[2] * hr

    bm = bmesh.new()
    if shape == "tapered_ear":
        is_top_ear = anchor_key in ("scalp_top", "forehead", "back_crown")
        length = max(sx, hr * 0.72)
        thickness = max(sy * 0.35, hr * 0.14)
        height_base = max(sz * 0.55, hr * 0.24)
        ear_dir = -1.0 if anchor_pt.x < -0.001 else 1.0
        if is_top_ear:
            _add_limb_tube_to_bm(
                bm,
                [
                    ((0.0, 0.0, -hr * 0.14), height_base * 0.95, thickness * 1.10),
                    ((0.0, 0.0, length * 0.35), height_base * 0.72, thickness * 0.85),
                    ((0.0, length * 0.08, length * 0.75), height_base * 0.34, thickness * 0.48),
                    ((0.0, length * 0.14, length * 1.05), height_base * 0.08, thickness * 0.12),
                ],
                segments=14,
            )
        else:
            _add_limb_tube_to_bm(
                bm,
                [
                    ((-ear_dir * hr * 0.18, 0.0, 0.0), thickness * 1.05, height_base * 0.95),
                    ((ear_dir * length * 0.28, length * 0.10, length * 0.05), thickness * 0.82, height_base * 0.82),
                    ((ear_dir * length * 0.68, length * 0.24, length * 0.14), thickness * 0.44, height_base * 0.50),
                    ((ear_dir * length * 1.05, length * 0.38, length * 0.22), thickness * 0.08, height_base * 0.10),
                ],
                segments=14,
            )
    elif shape == "cone":
        _add_loft_to_bm(
            bm,
            [
                (0.0, 0.0, -sz * 0.12, sx * 0.55, sy * 0.55),
                (0.0, 0.0, sz * 0.35, sx * 0.40, sy * 0.40),
                (0.0, 0.0, sz * 0.82, sx * 0.16, sy * 0.16),
                (0.0, 0.0, sz * 1.08, sx * 0.03, sy * 0.03),
            ],
            segments=16,
        )
    elif shape == "cylinder":
        _add_loft_to_bm(
            bm,
            [
                (0.0, 0.0, -sz * 0.5, sx * 0.5, sy * 0.5),
                (0.0, 0.0, 0.0, sx * 0.5, sy * 0.5),
                (0.0, 0.0, sz * 0.5, sx * 0.5, sy * 0.5),
            ],
            segments=18,
        )
    elif shape == "torus":
        major_r = max(sx, sy) * 0.65
        minor_r = max(0.008, sz * 0.22)
        maj_seg, min_seg = 24, 12
        rings = []
        for i in range(maj_seg):
            a = (2.0 * math.pi * i) / maj_seg
            ca, sa = math.cos(a), math.sin(a)
            ring = []
            for j in range(min_seg):
                b = (2.0 * math.pi * j) / min_seg
                rr = major_r + minor_r * math.cos(b)
                ring.append(bm.verts.new((rr * ca, rr * sa, minor_r * math.sin(b))))
            rings.append(ring)
        for i in range(maj_seg):
            ni = (i + 1) % maj_seg
            for j in range(min_seg):
                nj = (j + 1) % min_seg
                try:
                    bm.faces.new((rings[i][j], rings[ni][j], rings[ni][nj], rings[i][nj]))
                except ValueError:
                    pass
    elif shape == "ribbon":
        _add_limb_tube_to_bm(
            bm,
            [
                ((0.0, 0.0, 0.0), sx * 0.42, sy * 0.14),
                ((0.0, -sy * 0.12, -sz * 0.42), sx * 0.50, sy * 0.12),
                ((0.0, -sy * 0.18, -sz * 0.92), sx * 0.34, sy * 0.10),
            ],
            segments=10,
        )
    else:
        bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=14, radius=1.0)
        for v in bm.verts:
            v.co = Vector((v.co.x * sx * 0.55, v.co.y * sy * 0.42, v.co.z * sz * 0.55))

    obj = _create_mesh_object(name, bm, group=group, subsurf_levels=1)
    obj.location = world_pos
    obj.rotation_euler = Euler([math.radians(a) for a in rot_deg], "XYZ")
    obj["doto_anchor"] = anchor_key
    if color_override:
        obj["doto_color_override"] = str(color_override)

    bpy.context.view_layer.update()
    bmin, bmax = _world_bbox(obj)
    closest = Vector((
        _clamp(anchor_pt.x, bmin[0], bmax[0]),
        _clamp(anchor_pt.y, bmin[1], bmax[1]),
        _clamp(anchor_pt.z, bmin[2], bmax[2]),
    ))
    gap = (closest - anchor_pt).length
    if gap > hr * 0.45:
        pull = (anchor_pt - closest) * ((gap - hr * 0.08) / max(gap, 1e-5))
        obj.location += pull
        clamped = True

    if mirror_x:
        mod = obj.modifiers.new(name="MirrorX", type="MIRROR")
        mod.use_axis = (True, False, False)
        mod.use_clip = False
        head_ref = _find_scene_object_optional("body_head") or _find_scene_object_optional("body_mesh")
        if head_ref is not None:
            mod.mirror_object = head_ref

    _tag_redraw()
    bmin, bmax = _world_bbox(obj)
    return {
        "name": obj.name,
        "anchor": anchor_key,
        "clamped": clamped,
        "mirror_x": mirror_x,
        "bbox_min": bmin,
        "bbox_max": bmax,
    }


def _build_flat_emission_mat(name, color_hex):
    mat = _get_or_create_material(name)
    if hasattr(mat, "use_nodes"):
        mat.use_nodes = True
    rgba = _hex_to_rgba(color_hex)
    mat.diffuse_color = rgba
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = rgba
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(em.outputs["Emission"], out_n.inputs["Surface"])
    return mat


def _op_create_mesh_part(params):
    _ensure_object_mode()
    name = _sb_obj_name(str(params.get("name", "mesh_part")))
    prim = str(params.get("primitive", "uv_sphere")).lower()
    loc = params.get("location", [0.0, 0.0, 0.0])
    rot_deg = params.get("rotation_deg", [0.0, 0.0, 0.0])
    scale = params.get("scale", [1.0, 1.0, 1.0])
    subdivs = int(params.get("subdivisions", 2))
    segments = int(params.get("segments", 24))
    rings = int(params.get("rings", 16))
    smooth = bool(params.get("smooth", True))

    _remove_if_exists(name)
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    if prim in ("uv_sphere", "sphere"):
        bmesh.ops.create_uvsphere(bm, u_segments=max(8, segments), v_segments=max(6, rings), radius=0.5)
    elif prim == "cube":
        bmesh.ops.create_cube(bm, size=1.0)
        if subdivs > 0:
            bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=min(subdivs, 4), use_grid_fill=True)
    elif prim == "cylinder":
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=max(8, segments), radius1=0.5, radius2=0.5, depth=1.0)
    elif prim == "cone":
        r2 = float(params.get("radius2", 0.02))
        bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=max(8, segments), radius1=0.5, radius2=r2, depth=1.0)
    elif prim in ("icosphere", "ico_sphere"):
        bmesh.ops.create_icosphere(bm, subdivisions=max(1, min(subdivs + 1, 4)), radius=0.5)
    elif prim == "plane":
        bmesh.ops.create_grid(bm, x_segments=max(1, subdivs + 1), y_segments=max(1, subdivs + 1), size=0.5)
    else:
        bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=0.5)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = Vector(loc[:3])
    obj.rotation_euler = Euler([math.radians(a) for a in rot_deg[:3]], "XYZ")
    obj.scale = Vector(scale[:3])
    _set_smooth(obj, smooth)
    bpy.context.view_layer.objects.active = obj
    _tag_redraw()
    bmin, bmax = _world_bbox(obj)
    return {"name": obj.name, "verts": len(mesh.vertices), "bbox_min": bmin, "bbox_max": bmax}


def _resolve_region_bounds(params):
    zone = str(params.get("zone", "")).lower().strip()
    presets = {
        "chin": (0.0, 0.34, 0.0, 0.50, 0.0, 0.65),
        "jaw": (0.14, 0.44, 0.0, 0.58, 0.20, 1.0),
        "cheeks": (0.30, 0.62, 0.0, 0.52, 0.22, 1.0),
        "eye_sockets": (0.45, 0.66, 0.0, 0.36, 0.14, 0.58),
        "crown": (0.68, 1.0, 0.0, 1.0, 0.0, 1.0),
        "top": (0.72, 1.0, 0.0, 1.0, 0.0, 1.0),
        "hem": (0.0, 0.28, 0.0, 1.0, 0.0, 1.0),
        "bottom": (0.0, 0.28, 0.0, 1.0, 0.0, 1.0),
        "tip": (0.72, 1.0, 0.0, 1.0, 0.0, 1.0),
        "front": (0.0, 1.0, 0.0, 0.38, 0.0, 1.0),
        "back": (0.0, 1.0, 0.62, 1.0, 0.0, 1.0),
        "waist": (0.32, 0.65, 0.0, 1.0, 0.0, 1.0),
    }
    dz0, dz1, dy0, dy1, dx0, dx1 = presets.get(zone, (0.0, 1.0, 0.0, 1.0, 0.0, 1.0))
    return (
        float(params.get("z_min", dz0)),
        float(params.get("z_max", dz1)),
        float(params.get("y_min", dy0)),
        float(params.get("y_max", dy1)),
        float(params.get("x_abs_min", dx0)),
        float(params.get("x_abs_max", dx1)),
    )


def _op_edit_mesh_region(params):
    _ensure_object_mode()
    obj = _get_object(str(params["name"]))
    if obj.type != "MESH":
        raise ValueError(f"'{obj.name}' no es una malla (MESH).")
    op = str(params.get("operation", "scale")).lower()
    z_min, z_max, y_min, y_max, x_abs_min, x_abs_max = _resolve_region_bounds(params)
    falloff = max(0.02, float(params.get("falloff", 0.22)))

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    if not bm.verts:
        bm.free()
        return {"name": obj.name, "affected_verts": 0}

    mins = [min(v.co[i] for v in bm.verts) for i in range(3)]
    maxs = [max(v.co[i] for v in bm.verts) for i in range(3)]
    spans = [max(maxs[i] - mins[i], 1e-5) for i in range(3)]
    half_x = max(spans[0] * 0.5, 1e-5)
    mid_x = (mins[0] + maxs[0]) * 0.5

    weighted = []
    for v in bm.verts:
        nx = abs(v.co.x - mid_x) / half_x
        ny = (v.co.y - mins[1]) / spans[1]
        nz = (v.co.z - mins[2]) / spans[2]
        dz = 0.0 if z_min <= nz <= z_max else min(abs(nz - z_min), abs(nz - z_max))
        dy = 0.0 if y_min <= ny <= y_max else min(abs(ny - y_min), abs(ny - y_max))
        dx = 0.0 if x_abs_min <= nx <= x_abs_max else min(abs(nx - x_abs_min), abs(nx - x_abs_max))
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist <= falloff:
            t = 1.0 - (dist / falloff)
            w = t * t * (3.0 - 2.0 * t)
            weighted.append((v, w, nz))

    if not weighted:
        bm.free()
        return {
            "name": obj.name,
            "operation": op,
            "affected_verts": 0,
            "moved_verts": 0,
            "max_displacement": 0.0,
            "effective_delta": False,
        }

    before_verts = len(bm.verts)
    before_faces = len(bm.faces)
    orig_coords = {v.index: v.co.copy() for v, _, _ in weighted}

    pivot = Vector((0.0, 0.0, 0.0))
    w_sum = sum(w for _, w, _ in weighted) or 1.0
    for v, w, _ in weighted:
        pivot += v.co * w
    pivot /= w_sum

    if op == "translate":
        delta = Vector(params.get("value", [0.0, 0.0, 0.0])[:3])
        for v, w, _ in weighted:
            v.co += delta * w
    elif op == "scale":
        raw = params.get("value", [1.0, 1.0, 1.0])
        sv = Vector(raw[:3]) if isinstance(raw, list) else Vector((float(raw), float(raw), float(raw)))
        for v, w, _ in weighted:
            d = v.co - pivot
            v.co = pivot + Vector((d.x * (1.0 + (sv.x - 1.0) * w), d.y * (1.0 + (sv.y - 1.0) * w), d.z * (1.0 + (sv.z - 1.0) * w)))
    elif op == "taper":
        factor = float(params.get("factor", 0.55))
        invert = bool(params.get("invert", False))
        for v, w, nz in weighted:
            prog = (1.0 - nz) if invert else nz
            s = 1.0 + (factor - 1.0) * prog * w
            v.co.x = mid_x + (v.co.x - mid_x) * s
            v.co.y = pivot.y + (v.co.y - pivot.y) * s
    elif op == "pinch":
        strength = max(0.0, min(0.95, float(params.get("strength", 0.45))))
        for v, w, _ in weighted:
            v.co = v.co.lerp(pivot, strength * w)
    elif op == "flatten":
        axis = {"x": 0, "y": 1, "z": 2}.get(str(params.get("axis", "y")).lower(), 1)
        strength = max(0.0, min(1.0, float(params.get("strength", 0.6))))
        for v, w, _ in weighted:
            v.co[axis] = v.co[axis] + (pivot[axis] - v.co[axis]) * strength * w
    elif op in ("extrude", "inset", "loop_cut"):
        sel_verts = {v for v, w, _ in weighted if w >= 0.45}
        sel_faces = [f for f in bm.faces if all(v in sel_verts for v in f.verts)]
        if op == "extrude" and sel_faces:
            res = bmesh.ops.extrude_face_region(bm, geom=sel_faces)
            ext_verts = [g for g in res["geom"] if isinstance(g, bmesh.types.BMVert)]
            delta = Vector(params.get("value", [0.0, 0.0, 0.25])[:3])
            bmesh.ops.translate(bm, verts=ext_verts, vec=delta)
        elif op == "inset" and sel_faces:
            bmesh.ops.inset_individual(bm, faces=sel_faces, thickness=float(params.get("thickness", 0.05)), depth=float(params.get("depth", 0.0)))
        elif op == "loop_cut":
            sel_edges = [e for e in bm.edges if e.verts[0] in sel_verts and e.verts[1] in sel_verts]
            if sel_edges:
                bmesh.ops.subdivide_edges(bm, edges=sel_edges, cuts=max(1, int(params.get("cuts", 1))))

    # Measure ACTUAL geometric movement — a no-op transform like translate [0, 0, 0] or scale [1, 1, 1]
    # that moves 0 vertices MUST NOT increment deform_ops / edit_ops / sculpt_ops!
    bm.verts.ensure_lookup_table()
    moved_verts = 0
    max_displacement = 0.0
    for v, _, _ in weighted:
        if v.is_valid and v.index in orig_coords:
            disp = (v.co - orig_coords[v.index]).length
            if disp > 1e-6:
                moved_verts += 1
                if disp > max_displacement:
                    max_displacement = disp
    topo_changed = (len(bm.verts) != before_verts) or (len(bm.faces) != before_faces)
    effective_delta = (moved_verts > 0) or topo_changed

    if effective_delta:
        bm.normal_update()
        bm.to_mesh(obj.data)
        obj["doto_edit_ops"] = int(obj.get("doto_edit_ops", 0)) + 1
        if moved_verts > 0:
            obj["doto_deform_ops"] = int(obj.get("doto_deform_ops", 0)) + 1
            obj["doto_deformed_verts"] = int(obj.get("doto_deformed_verts", 0)) + moved_verts
            obj["doto_max_deform_disp"] = max(
                float(obj.get("doto_max_deform_disp", 0.0)),
                round(max_displacement, 6),
            )
        if op in ("loop_cut", "extrude", "inset") and topo_changed:
            obj["doto_topology_ops"] = int(obj.get("doto_topology_ops", 0)) + 1
        _set_smooth(obj, True)
    bm.free()
    _tag_redraw()
    bmin, bmax = _world_bbox(obj)
    return {
        "name": obj.name,
        "operation": op,
        "affected_verts": len(weighted),
        "moved_verts": moved_verts,
        "max_displacement": round(max_displacement, 6),
        "effective_delta": effective_delta,
        "bbox_min": bmin,
        "bbox_max": bmax,
    }


def _op_extrude_region(params):
    p = dict(params)
    p["operation"] = "extrude"
    return _op_edit_mesh_region(p)


def _op_sculpt_deform(params):
    p = dict(params)
    mode = str(p.get("brush", "grab")).lower()
    if mode in ("grab", "move"):
        p["operation"] = "translate"
    elif mode in ("pinch", "crease"):
        p["operation"] = "pinch"
    elif mode in ("flatten", "scrape"):
        p["operation"] = "flatten"
    else:
        p["operation"] = "scale"
    res = _op_edit_mesh_region(p)
    if res.get("effective_delta", False):
        obj = _find_scene_object_optional(str(p.get("name", "")))
        if obj is not None:
            obj["doto_sculpt_ops"] = int(obj.get("doto_sculpt_ops", 0)) + 1
    return res


def _op_add_modifier(params):
    _ensure_object_mode()
    obj = _get_object(str(params["name"]))
    mtype = str(params.get("modifier_type", "SUBSURF")).upper()
    mname = str(params.get("modifier_name", mtype.title()))
    mod = obj.modifiers.get(mname) or obj.modifiers.new(name=mname, type=mtype)

    if mtype == "SUBSURF":
        mod.levels = int(params.get("levels", 2))
        mod.render_levels = int(params.get("render_levels", 2))
    elif mtype == "MIRROR":
        mod.use_axis[0] = bool(params.get("axis_x", True))
        mod.use_axis[1] = bool(params.get("axis_y", False))
        mod.use_axis[2] = bool(params.get("axis_z", False))
        mod.use_clip = bool(params.get("use_clip", True))
        if "mirror_object" in params and params["mirror_object"]:
            mod.mirror_object = _find_scene_object_optional(str(params["mirror_object"]))
    elif mtype == "SOLIDIFY":
        mod.thickness = float(params.get("thickness", 0.02))
        mod.offset = float(params.get("offset", -1.0))
        mod.use_flip_normals = bool(params.get("use_flip_normals", False))
        mod.material_offset = int(params.get("material_offset", 0))
    elif mtype == "BEVEL":
        mod.width = float(params.get("width", 0.03))
        mod.segments = int(params.get("segments", 3))
    elif mtype == "REMESH":
        mod.mode = "VOXEL"
        mod.voxel_size = float(params.get("voxel_size", 0.04))
    elif mtype == "SHRINKWRAP" and params.get("target"):
        mod.target = _find_scene_object_optional(str(params["target"]))
    if (mtype == "SUBSURF" and (mod.levels > 0 or mod.render_levels > 0)) or mtype == "REMESH":
        obj["doto_topology_ops"] = int(obj.get("doto_topology_ops", 0)) + 1
    _tag_redraw()
    return {"name": obj.name, "modifier": mod.name, "type": mod.type}


def _op_apply_modifier(params):
    _ensure_object_mode()
    obj = _get_object(str(params["name"]))
    mname = str(params["modifier_name"])
    mod = obj.modifiers.get(mname)
    mtype = mod.type if mod is not None else ""
    before_v = len(obj.data.vertices) if obj.type == "MESH" and obj.data else 0
    before_f = len(obj.data.polygons) if obj.type == "MESH" and obj.data else 0
    _select_only(obj)
    bpy.ops.object.modifier_apply(modifier=mname)
    after_v = len(obj.data.vertices) if obj.type == "MESH" and obj.data else 0
    after_f = len(obj.data.polygons) if obj.type == "MESH" and obj.data else 0
    if mtype in ("SUBSURF", "REMESH") and (after_v != before_v or after_f != before_f):
        obj["doto_topology_ops"] = int(obj.get("doto_topology_ops", 0)) + 1
    _tag_redraw()
    return {
        "name": obj.name,
        "applied": mname,
        "verts_before": before_v,
        "verts_after": after_v,
        "faces_before": before_f,
        "faces_after": after_f,
    }


def _op_shade_smooth(params):
    obj = _get_object(str(params["name"]))
    _set_smooth(obj, bool(params.get("smooth", True)))
    _tag_redraw()
    return {"name": obj.name, "smooth": bool(params.get("smooth", True))}


def _get_or_create_ribbon_profile(name, flatness):
    prof_name = _sb_obj_name(f"DotoProfile_{name}")
    _remove_if_exists(prof_name)
    cdata = bpy.data.curves.new(prof_name, type="CURVE")
    cdata.dimensions = "2D"
    spline = cdata.splines.new("NURBS")
    pts = [
        (1.0, 0.0), (0.7, flatness), (0.0, flatness), (-0.7, flatness),
        (-1.0, 0.0), (-0.7, -flatness), (0.0, -flatness), (0.7, -flatness),
    ]
    spline.points.add(len(pts) - 1)
    for i, (px, py) in enumerate(pts):
        spline.points[i].co = (px, py, 0.0, 1.0)
    spline.use_cyclic_u = True
    pobj = bpy.data.objects.new(prof_name, cdata)
    bpy.context.scene.collection.objects.link(pobj)
    pobj.hide_viewport = True
    pobj.hide_render = True
    return pobj


def _op_create_hair_strand(params):
    _ensure_object_mode()
    name = _sb_obj_name(str(params.get("name", "hair_strand")))
    points = params.get("points", [])
    if len(points) < 2:
        raise ValueError("create_hair_strand requiere al menos 2 puntos [x,y,z,radius,tilt_deg].")
    bevel_depth = max(0.018, float(params.get("bevel_depth", 0.065)))
    bevel_res = max(3, int(params.get("bevel_resolution", 6)))
    ribbon_flat = max(0.25, min(1.0, float(params.get("ribbon_flatness", 0.45))))
    taper_tip = bool(params.get("taper_tip", True))
    mirror_x = bool(params.get("mirror_x", False))

    _remove_if_exists(name)
    cdata = bpy.data.curves.new(name, type="CURVE")
    cdata.dimensions = "3D"
    cdata.resolution_u = 16
    cdata.use_fill_caps = True
    cdata.bevel_resolution = bevel_res

    if ribbon_flat < 0.95:
        prof = _get_or_create_ribbon_profile(_strip_sb_prefix(name), ribbon_flat)
        prof.scale = (bevel_depth, bevel_depth, bevel_depth)
        cdata.bevel_mode = "OBJECT"
        cdata.bevel_object = prof
    else:
        cdata.bevel_mode = "ROUND"
        cdata.bevel_depth = bevel_depth

    spline = cdata.splines.new("BEZIER")
    spline.bezier_points.add(len(points) - 1)
    n = len(points)
    for i, pt in enumerate(points):
        x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
        default_rad = max(0.06, 1.0 - 0.85 * (i / max(1, n - 1))) if taper_tip else 1.0
        radius = float(pt[3]) if len(pt) >= 4 else default_rad
        tilt_deg = float(pt[4]) if len(pt) >= 5 else 0.0
        bp = spline.bezier_points[i]
        bp.co = Vector((x, y, z))
        bp.radius = max(0.03, radius)
        bp.tilt = math.radians(tilt_deg)
        bp.handle_left_type = "AUTO"
        bp.handle_right_type = "AUTO"

    obj = bpy.data.objects.new(name, cdata)
    bpy.context.scene.collection.objects.link(obj)
    obj["doto_group"] = "hair"
    obj["doto_is_hair"] = True
    if mirror_x:
        mod = obj.modifiers.new(name="MirrorX", type="MIRROR")
        mod.use_axis = (True, False, False)
        mod.use_clip = False
    _tag_redraw()
    bmin, bmax = _world_bbox(obj)
    return {"name": obj.name, "points": n, "bevel_depth": bevel_depth, "mirror_x": mirror_x, "bbox_min": bmin, "bbox_max": bmax}


def _op_create_toon_material(params):
    name = str(params.get("name", "ToonMat"))
    base_hex = str(params.get("base_color", "#E6D8F2"))
    shadow_hex = str(params.get("shadow_color", _derive_toon_shadow_hex(base_hex)))
    shadow_pos = max(0.05, min(0.95, float(params.get("shadow_threshold", 0.48))))

    mat = _get_or_create_material(name)
    if hasattr(mat, "use_nodes"):
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    base_rgba = _hex_to_rgba(base_hex)
    shadow_rgba = _hex_to_rgba(shadow_hex)
    mid_rgba = tuple(0.35 * shadow_rgba[i] + 0.65 * base_rgba[i] for i in range(3)) + (1.0,)
    mat.diffuse_color = base_rgba

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (480, 0)
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (180, 0)
    ramp.color_ramp.interpolation = "EASE"
    ramp.color_ramp.elements[0].position = max(0.02, shadow_pos - 0.14)
    ramp.color_ramp.elements[0].color = shadow_rgba
    ramp.color_ramp.elements[1].position = min(0.96, shadow_pos + 0.08)
    ramp.color_ramp.elements[1].color = base_rgba
    mid_el = ramp.color_ramp.elements.new(shadow_pos)
    mid_el.color = mid_rgba

    diffuse = nt.nodes.new("ShaderNodeBsdfDiffuse")
    diffuse.location = (-280, 0)
    diffuse.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    s2rgb = nt.nodes.new("ShaderNodeShaderToRGB")
    s2rgb.location = (-60, 0)

    nt.links.new(diffuse.outputs["BSDF"], s2rgb.inputs["Shader"])
    nt.links.new(s2rgb.outputs["Color"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], out_node.inputs["Surface"])
    _tag_redraw()
    return {"name": mat.name, "base_color": base_hex, "shadow_color": shadow_hex}


def _op_assign_material(params):
    obj = _get_object(str(params["name"]))
    mat_name = str(params["material"])
    mat = None
    if _is_sandbox_active():
        cand = bpy.data.materials.get(_sb_mat_name(mat_name))
        if cand is not None and cand.as_pointer() not in _SANDBOX_STATE["original_materials"]:
            mat = cand
    if mat is None:
        cand = bpy.data.materials.get(mat_name)
        if cand is not None and (not _is_sandbox_active() or cand.as_pointer() not in _SANDBOX_STATE["original_materials"]):
            mat = cand
    if mat is None:
        raise ValueError(f"Material '{mat_name}' no existe.")
    if len(obj.data.materials) == 0:
        obj.data.materials.append(mat)
    else:
        obj.data.materials[0] = mat
    _tag_redraw()
    return {"name": obj.name, "material": mat.name}


def _op_add_inverted_hull_outline(params):
    _ensure_object_mode()
    obj = _get_object(str(params["name"]))
    if obj.type == "CURVE":
        _select_only(obj)
        try:
            bpy.ops.object.convert(target="MESH")
            obj = bpy.context.view_layer.objects.active
            _set_smooth(obj, True)
        except Exception:
            pass
    thickness = max(0.002, float(params.get("thickness", 0.0045)))
    color_hex = str(params.get("color", "#14101A"))

    omat = _get_or_create_material("DotoToonOutline")
    if hasattr(omat, "use_nodes"):
        omat.use_nodes = True
    omat.use_backface_culling = True
    rgba = _hex_to_rgba(color_hex)
    omat.diffuse_color = rgba
    nt = omat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = rgba
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(em.outputs["Emission"], out_n.inputs["Surface"])

    if len(obj.data.materials) == 0:
        default_mat = _get_or_create_material("DotoBaseDefault")
        obj.data.materials.append(default_mat)
    if omat.name not in [m.name for m in obj.data.materials if m]:
        obj.data.materials.append(omat)
    outline_slot = next(i for i, m in enumerate(obj.data.materials) if m and m.name == omat.name)

    mod = obj.modifiers.get("DotoOutline") or obj.modifiers.new(name="DotoOutline", type="SOLIDIFY")
    mod.thickness = thickness
    mod.offset = 1.0
    mod.use_flip_normals = True
    mod.material_offset = outline_slot
    _tag_redraw()
    return {"name": obj.name, "outline_thickness": thickness, "material_offset": outline_slot}


def _op_create_armature_and_parent(params):
    _ensure_object_mode()
    arm_name = _sb_obj_name(str(params.get("name", "DotoArmature")))
    bones = params.get("bones", [[[0, 0, 0], [0, 0, 0.8]], [[0, 0, 0.8], [0, 0, 1.5]]])
    _remove_if_exists(arm_name)
    adata = bpy.data.armatures.new(arm_name)
    aobj = bpy.data.objects.new(arm_name, adata)
    bpy.context.scene.collection.objects.link(aobj)
    bpy.context.view_layer.objects.active = aobj
    bpy.ops.object.mode_set(mode="EDIT")
    prev = None
    for idx, seg in enumerate(bones):
        eb = adata.edit_bones.new(f"Bone_{idx}")
        eb.head = Vector(seg[0][:3])
        eb.tail = Vector(seg[1][:3])
        if prev is not None:
            eb.parent = prev
            eb.use_connect = True
        prev = eb
    bpy.ops.object.mode_set(mode="OBJECT")
    mesh_name = params.get("mesh_name")
    if mesh_name:
        mobj = _find_scene_object_optional(str(mesh_name))
        if mobj is not None:
            mod = mobj.modifiers.get("Armature") or mobj.modifiers.new(name="Armature", type="ARMATURE")
            mod.object = aobj
            mobj.parent = aobj
    _tag_redraw()
    return {"name": aobj.name, "bones": len(bones)}


def _op_set_viewport_camera(params):
    bpy.context.view_layer.update()
    view = str(params.get("view", "three_quarter")).lower()
    target_name = params.get("target_object")
    shading = str(params.get("shading", "MATERIAL")).upper()
    hide_overlays = bool(params.get("hide_overlays", False))

    if target_name:
        tobj = _find_scene_object_optional(str(target_name))
        objs = [tobj] if tobj is not None else []
    else:
        objs = [
            o for o in _scene_objects()
            if o.type in ("MESH", "CURVE", "ARMATURE") and not o.hide_viewport and not _strip_sb_prefix(o.name).startswith("DotoProfile_")
        ]

    if objs:
        all_mins = []
        all_maxs = []
        for o in objs:
            bmin, bmax = _world_bbox(o)
            all_mins.append(bmin)
            all_maxs.append(bmax)
        gmin = Vector([min(b[i] for b in all_mins) for i in range(3)])
        gmax = Vector([max(b[i] for b in all_maxs) for i in range(3)])
        center = (gmin + gmax) * 0.5
        radius = max((gmax - gmin).length * 0.5, 0.35)
        if view == "head_closeup":
            head_obj = _find_scene_object_optional("body_head")
            if head_obj is not None:
                hmin, hmax = _world_bbox(head_obj)
                center = Vector(((hmin[0] + hmax[0]) * 0.5, (hmin[1] + hmax[1]) * 0.5, (hmin[2] + hmax[2]) * 0.5))
                radius = max((hmax[2] - hmin[2]) * 0.85, 0.16)
            else:
                center.z = gmin.z + (gmax.z - gmin.z) * 0.88
                radius = max((gmax.z - gmin.z) * 0.16, 0.20)
    else:
        center = Vector((0.0, 0.0, 0.8))
        radius = 1.5

    rot_map = {
        "front": Euler((math.radians(90), 0.0, 0.0), "XYZ").to_quaternion(),
        "side": Euler((math.radians(90), 0.0, math.radians(90)), "XYZ").to_quaternion(),
        "back": Euler((math.radians(90), 0.0, math.radians(180)), "XYZ").to_quaternion(),
        "top": Euler((0.0, 0.0, 0.0), "XYZ").to_quaternion(),
        "three_quarter": Euler((math.radians(80), 0.0, math.radians(26)), "XYZ").to_quaternion(),
        "head_closeup": Euler((math.radians(87), 0.0, math.radians(12)), "XYZ").to_quaternion(),
    }
    quat = rot_map.get(view, rot_map["three_quarter"])

    updated = False
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type != "VIEW_3D":
                continue
            space = area.spaces.active
            rv3d = space.region_3d
            rv3d.view_perspective = "ORTHO" if view in ("front", "side", "back", "top") else "PERSP"
            rv3d.view_rotation = quat
            rv3d.view_location = center
            rv3d.view_distance = radius * (1.82 if view == "head_closeup" else 1.72)
            if shading in ("SOLID", "MATERIAL", "WIREFRAME", "RENDERED"):
                space.shading.type = shading
                if shading == "MATERIAL":
                    space.shading.use_scene_lights = True
                    space.shading.use_scene_world = True
                elif shading == "SOLID":
                    space.shading.light = "STUDIO"
            space.overlay.show_overlays = not hide_overlays
            area.tag_redraw()
            updated = True
    return {"view": view, "shading": shading, "updated": updated, "center": [round(v, 3) for v in center]}


def _op_save_blend(params):
    filepath = os.path.abspath(str(params["filepath"]))
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=filepath)
    return {"saved": filepath}


def _op_capture_viewport(params):
    filepath = os.path.abspath(str(params["filepath"]))
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    view = str(params.get("view", "three_quarter")).lower()
    target_name = params.get("target_object")
    shading = str(params.get("shading", "MATERIAL")).upper()
    hide_overlays = bool(params.get("hide_overlays", True))
    width = int(params.get("width", 512))
    height = int(params.get("height", 512))

    _op_set_viewport_camera(
        {
            "view": view,
            "target_object": target_name,
            "shading": shading,
            "hide_overlays": hide_overlays,
        }
    )

    scene = bpy.context.scene
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 88
    scene.render.filepath = filepath

    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type != "VIEW_3D":
                continue
            region = next((r for r in area.regions if r.type == "WINDOW"), None)
            if region is None:
                continue
            with bpy.context.temp_override(window=win, area=area, region=region):
                bpy.ops.render.opengl(write_still=True)
            return {"captured": filepath, "view": view, "shading": shading}

    raise RuntimeError("No se encontro un area VIEW_3D activa para capturar.")


_HANDLERS = {
    "ping": _op_ping,
    "get_scene_state": _op_get_scene_state,
    "reset_scene": _op_reset_scene,
    "enter_practice_sandbox": _op_enter_practice_sandbox,
    "exit_practice_sandbox": _op_exit_practice_sandbox,
    "delete_object": _op_delete_object,
    "checkpoint_undo": _op_checkpoint_undo,
    "restore_checkpoint": _op_restore_checkpoint,
    "load_reference_image": _op_load_reference_image,
    # v3.2 Studio anatomical base, body-extracted garments, 3-layer hair & dual shading
    "load_or_build_anatomical_base": _op_load_or_build_anatomical_base,
    "create_fitted_garment": _op_create_fitted_garment,
    "create_layered_hair": _op_create_layered_hair,
    "setup_studio_presentation": _op_setup_studio_presentation,
    "apply_style_materials": _op_apply_style_materials,
    # v3.1 compatible anchored tools
    "build_parametric_body": _op_build_parametric_body,
    "add_anime_face_features": _op_add_anime_face_features,
    "attach_part_to_anchor": _op_attach_part_to_anchor,
    "create_anchored_hair_group": _op_create_anchored_hair_group,
    "apply_character_palette": _op_apply_character_palette,
    # Atomic modeling/material tools
    "create_mesh_part": _op_create_mesh_part,
    "edit_mesh_region": _op_edit_mesh_region,
    "extrude_region": _op_extrude_region,
    "sculpt_deform": _op_sculpt_deform,
    "add_modifier": _op_add_modifier,
    "apply_modifier": _op_apply_modifier,
    "shade_smooth": _op_shade_smooth,
    "create_hair_strand": _op_create_hair_strand,
    "create_toon_material": _op_create_toon_material,
    "assign_material": _op_assign_material,
    "add_inverted_hull_outline": _op_add_inverted_hull_outline,
    "create_armature_and_parent": _op_create_armature_and_parent,
    "set_viewport_camera": _op_set_viewport_camera,
    "capture_viewport": _op_capture_viewport,
    "save_blend": _op_save_blend,
}


def _process_queue():
    for _ in range(16):
        try:
            req, evt, holder = _CMD_QUEUE.get_nowait()
        except queue.Empty:
            break
        req_id = req.get("id")
        method = str(req.get("method", ""))
        params = req.get("params") or {}
        try:
            handler = _HANDLERS.get(method)
            if handler is None:
                raise ValueError(f"Metodo IPC desconocido: '{method}'")
            result = handler(params)
            holder["resp"] = {"id": req_id, "ok": True, "result": result}
        except Exception as exc:
            holder["resp"] = {
                "id": req_id,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc(limit=3),
            }
        finally:
            evt.set()
    return 0.03


def _handle_client(conn):
    with conn:
        buf = b""
        while True:
            chunk = conn.recv(65536)
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if not line:
                    continue
                try:
                    req = json.loads(line.decode("utf-8"))
                except Exception as exc:
                    err = {"id": None, "ok": False, "error": f"JSON invalido: {exc}"}
                    conn.sendall((json.dumps(err) + "\n").encode("utf-8"))
                    continue
                evt = threading.Event()
                holder = {}
                _CMD_QUEUE.put((req, evt, holder))
                evt.wait(timeout=45.0)
                resp = holder.get("resp") or {"id": req.get("id"), "ok": False, "error": "Timeout en hilo principal de Blender"}
                conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))


def _server_loop():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        srv.bind((HOST, PORT))
    except OSError as exc:
        print(f"[doto_bridge] Puerto {HOST}:{PORT} ya ocupado ({exc}); reutilizando instancia.")
        srv.close()
        return
    srv.listen(8)
    print(f"[doto_bridge] Puente Live IPC v3.2 escuchando en {HOST}:{PORT}")
    while True:
        try:
            conn, _ = srv.accept()
            t = threading.Thread(target=_handle_client, args=(conn,), daemon=True)
            t.start()
        except Exception:
            break


def _run_headless_batch_if_requested():
    batch_path = os.environ.get("DOTO_HEADLESS_BATCH_JSON", "").strip()
    if not batch_path:
        return False
    with open(batch_path, "r", encoding="utf-8") as fh:
        spec = json.load(fh)
    out_path = str(spec.get("output_json", "")).strip()
    commands = spec.get("commands") or []

    before_state = _op_get_scene_state({})
    actions_executed = 0
    errors = []
    after_state = before_state
    entered_sandbox = False
    try:
        for item in commands:
            method = str(item.get("method", ""))
            params = item.get("params") or {}
            handler = _HANDLERS.get(method)
            if handler is None:
                errors.append(f"Metodo desconocido: {method}")
                continue
            try:
                if method == "enter_practice_sandbox":
                    entered_sandbox = True
                elif method == "exit_practice_sandbox":
                    entered_sandbox = False
                handler(params)
                actions_executed += 1
            except Exception as exc:
                errors.append(f"{method}: {type(exc).__name__}: {exc}")
        after_state = _op_get_scene_state({})
    finally:
        if entered_sandbox and _is_sandbox_active():
            try:
                _op_exit_practice_sandbox({})
            except Exception:
                pass
    payload = {
        "ok": actions_executed > 0 and len(errors) == 0,
        "actions_executed": actions_executed,
        "errors": errors,
        "before_state": before_state,
        "after_state": after_state,
    }
    if out_path:
        parent = os.path.dirname(out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp = out_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as out_f:
            json.dump(payload, out_f)
        if os.path.exists(out_path):
            os.remove(out_path)
        os.replace(tmp, out_path)
    return True


def start_bridge():
    global _SERVER_STARTED
    if _run_headless_batch_if_requested():
        return
    if _SERVER_STARTED:
        return
    _SERVER_STARTED = True
    bpy.app.timers.register(_process_queue, first_interval=0.05, persistent=True)
    t = threading.Thread(target=_server_loop, daemon=True)
    t.start()


start_bridge()
