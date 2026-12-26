"""Comprueba el camino genérico y las protecciones de ropa en una escena descartable."""
import json
from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import doto_outfit_fit as ajuste
from doto_audit import _muestras_cuerpo, _prenda_cuerpo, _superficie


def exigir(condicion, motivo):
    if not condicion:
        raise AssertionError(motivo)


def alias(clave, esquema):
    if esquema == "mixamorig":
        return "mixamorig:" + (clave.replace("UpperArm", "Arm").replace("LowerLeg", "Leg")
                               .replace("UpperChest", "Spine2").replace("Chest", "Spine1"))
    if esquema == "L_R":
        return clave.replace("Left", "L_").replace("Right", "R_")
    return clave


def comprobar(modelo, ruta):
    if not bpy.app.background:
        raise RuntimeError("Ejecuta la prueba en modo --background")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=modelo, disable_bone_shape=True)
    cuerpo = list(bpy.context.scene.objects)
    rig, = [o for o in cuerpo if o.type == "ARMATURE"]
    piel = bpy.data.objects["Body"]
    nombres = {k: ajuste.hueso(rig, k) for k in ajuste._ALIAS}
    exigir(len(nombres) == 14 and all(nombres.values()), "Faltan referencias de reposo")
    for esquema in ("VRoid", "mixamorig", "LeftRight", "L_R"):
        if esquema != "VRoid":
            for clave, nombre in nombres.items():
                nuevo = alias(clave, esquema)
                rig.data.bones[nombre].name = nuevo
                nombres[clave] = nuevo
        bpy.context.view_layer.update()
        exigir(all(ajuste.hueso(rig, k) == v for k, v in nombres.items()), esquema)
        previos = set(bpy.context.scene.objects)
        bpy.ops.wm.obj_import(filepath=ruta, up_axis='Y')
        obj, = [o for o in bpy.context.scene.objects if o not in previos]
        original = [tuple(v.co) for v in obj.data.vertices]

        def colocar():
            return ajuste.ajustar_prenda("ropa_superior", [obj], ruta, cuerpo, False)

        for bloque in (obj, obj.data):
            bloque.animation_data_create()
            exigir(ajuste.protegida([obj]) and not colocar(), "Animación ignorada")
            bloque.animation_data_clear()
        mod = obj.modifiers.new("Rig propio", 'ARMATURE')
        mod.object = rig
        exigir(ajuste.protegida([obj]) and not colocar(), "Rig ignorado")
        obj.modifiers.remove(mod)
        exigir(original == [tuple(v.co) for v in obj.data.vertices], "Se alteró la prenda protegida")
        exigir(colocar(), "No se aplicó el ajuste genérico")
        grafo = bpy.context.evaluated_depsgraph_get()
        muestras = _muestras_cuerpo(_superficie(piel, grafo))
        clip = _prenda_cuerpo(muestras, _superficie(obj, grafo))
        exigir(clip == 0, f"Clipping en {esquema} de {clip} muestras")
        print("DOTO_ALIAS_JSON:" + json.dumps(dict(esquema=esquema, referencias=len(nombres),
              protecciones=3, ajustes_bvh=obj["doto_despejados"], clipping=clip)), flush=True)
        bpy.data.objects.remove(obj, do_unlink=True)


if __name__ == "__main__":
    comprobar(*sys.argv[sys.argv.index("--")+1:])
