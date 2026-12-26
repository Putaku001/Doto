"""Comprueba la escena guardada, además de la reimportación GLB de la prueba de movimiento."""
import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from doto_outfit_fit import hueso, protegida


def exigir(condicion, mensaje):
    if not condicion:
        raise AssertionError(mensaje)


def comprobar(ruta, estilo, tunica):
    bpy.ops.wm.open_mainfile(filepath=str(ruta / "personaje.blend"), use_scripts=False)
    pelo, = bpy.data.collections["Hairs"].all_objects
    exigir(pelo.name == "Doto_Hair_Base" and pelo.get("doto_procedural"), "Cabello inesperado")
    exigir(pelo.get("doto_estilo") == estilo, "La escena no corresponde al estilo pedido")
    materiales = pelo.data.materials
    activos = {materiales[f.material_index].name for f in pelo.data.polygons}
    tonos = {"Doto_Hair_" + s for s in ("Mat", "Luz", "Medio", "Raíz")}
    exigir(tonos <= activos and "Doto_Outline" in activos, "Faltan tonos o contorno")
    rig = pelo.find_armature()
    exigir(hueso(rig, "Head") == "J_Bip_C_Head" and protegida([pelo]), "Falta el rig VRoid")
    datos = {"estilo": estilo, "tonos": len(tonos), "contorno": True}
    if tunica:
        prenda, = [o for o in bpy.context.scene.objects if o.get("doto_slot") == "ropa_superior"]
        exigir(prenda.find_armature() == rig and prenda.vertex_groups, "La túnica no heredó el rig")
        esquinas = [prenda.matrix_world @ Vector(p) for p in prenda.bound_box]
        minimo = Vector(map(min, zip(*esquinas)))
        maximo = Vector(map(max, zip(*esquinas)))
        pelvis = rig.matrix_world @ rig.data.bones[hueso(rig, "Hips")].head_local
        cuello = rig.matrix_world @ rig.data.bones[hueso(rig, "Neck")].head_local
        exigir(abs(minimo.z - pelvis.z) < .06 and abs(maximo.z - cuello.z) < .06
               and abs((minimo.x + maximo.x) / 2 - pelvis.x) < .04, "Túnica fuera del torso")
        exigir(prenda.get("doto_despejados", 0) > 0, "No se ejerció la corrección BVH")
        datos.update(ajustes_bvh=prenda["doto_despejados"], talla_m=list(maximo-minimo),
                     grupos=len(prenda.vertex_groups), rig=rig.name)
    return datos


if __name__ == "__main__":
    directorio, variante, prenda = sys.argv[sys.argv.index("--") + 1:]
    carpeta = Path(directorio)
    datos = comprobar(carpeta, variante, prenda == "tunica")
    linea = json.dumps(datos, ensure_ascii=False, allow_nan=False)
    (carpeta / "estilo.json").write_text(linea + "\n", encoding="utf-8")
    print("DOTO_STYLE_JSON:" + linea, flush=True)
