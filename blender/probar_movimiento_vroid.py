"""Prueba independiente del GLB VRoid: solo para Blender en segundo plano."""
import argparse
import json
import math
from pathlib import Path
import sys
import traceback

import bpy
from mathutils import Quaternion, Vector

parser = argparse.ArgumentParser()
parser.add_argument('modelo', type=Path)
parser.add_argument('referencia', type=Path)
parser.add_argument('informe', type=Path)
parser.add_argument('--sin-ropa', action='store_true')
args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
errores = []
datos = {}
tol = 1e-5


def exigir(condicion, motivo):
    if not condicion:
        errores.append(motivo)


def importar(ruta):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if 'FINISHED' not in bpy.ops.import_scene.gltf(filepath=str(ruta), disable_bone_shape=True):
        raise RuntimeError('No se pudo importar ' + str(ruta))
    bpy.context.view_layer.update()
    objetos = list(bpy.context.scene.objects)
    rig, = [o for o in objetos if o.type == 'ARMATURE']
    mallas = {o.name: o for o in objetos if o.type == 'MESH'}
    return rig, mallas


def morfos(cara):
    claves = cara.data.shape_keys.key_blocks
    return {k.name for k in list(claves)[1:]}


def muestra(rig, objetos):
    bpy.context.view_layer.update()
    grafo = bpy.context.evaluated_depsgraph_get()
    esqueleto = rig.evaluated_get(grafo)
    ancla = esqueleto.matrix_world @ esqueleto.pose.bones['J_Bip_C_Head'].matrix
    puntos = {}
    for nombre, obj in objetos.items():
        malla = obj.evaluated_get(grafo)
        mundo = malla.matrix_world.copy()
        puntos[nombre] = [mundo @ v.co for v in malla.data.vertices]
    return ancla, puntos


def probar():
    original, originales = importar(args.referencia)
    huesos = set(original.data.bones.keys())
    formas = morfos(originales['Face'])
    rig, mallas = importar(args.modelo)
    datos['bones'] = len(rig.data.bones)
    datos['face_shapes'] = len(morfos(mallas['Face']))
    exigir(huesos == set(rig.data.bones.keys()) and len(huesos) == 59, 'Los 59 huesos deben coincidir con el VRM')
    exigir(formas == morfos(mallas['Face']) and len(formas) == 57, 'Las 57 claves de Face deben coincidir con el VRM')
    prendas = {n: o for n, o in mallas.items() if n not in ('Face', 'Body', 'Doto_Hair_Base')}
    if not args.sin_ropa:
        for nombres in [('chaleco', 'ropa_superior'), ('pantalon', 'ropa_inferior', 'cargo'), ('botas', 'calzado')]:
            exigir(any(n in prendas for n in nombres), 'Prenda ausente: ' + nombres[0])
    pelo = mallas.get('Doto_Hair_Base')
    if not pelo or not pelo.data.vertices:
        errores.append('Doto_Hair_Base ausente o sin vértices en el GLB')
        return
    caras = pelo.data.polygons
    ids = {i for i, m in enumerate(pelo.data.materials) if m and m.name.startswith('Doto_Outline')}
    contorno = sum(f.material_index in ids for f in caras)
    datos['outline_faces'] = contorno
    exigir(0 < contorno < len(caras), 'El material Doto_Outline debe tener caras y coexistir con el color base')
    exigir(pelo.find_armature() == rig, 'El pelo no usa el rig maestro')
    grupo = pelo.vertex_groups.get('J_Bip_C_Head')
    exigir(grupo is not None, 'Sin grupo de Head')
    if grupo:
        invalidos = sum(not any(g.group == grupo.index and abs(g.weight - 1) <= 1e-6 for g in v.groups)
                        for v in pelo.data.vertices)
        datos['hair_invalid_weights'] = invalidos
        exigir(invalidos == 0, 'Hay vértices de pelo sin peso 1 en Head')
    objetos = {**prendas, pelo.name: pelo}
    for nombre, obj in prendas.items():
        exigir(obj.find_armature() == rig and len(obj.data.vertices) > 0, 'Prenda sin geometría o rig: ' + nombre)
    cabeza = rig.pose.bones['J_Bip_C_Head']
    pose0, antes = muestra(rig, objetos)
    giro = Quaternion(Vector((0.28, 1, 0.17)).normalized(), math.radians(21))
    cabeza.rotation_mode = 'QUATERNION'
    cabeza.rotation_quaternion = cabeza.rotation_quaternion @ giro
    pose1, despues = muestra(rig, objetos)
    rigid = pose1 @ pose0.inverted()
    datos['angle_deg'] = 21
    datos['garments_moved'] = {}
    for n, puntos in antes.items():
        final = despues[n]
        exigir(len(puntos) == len(final), 'Topología alterada en pose: ' + n)
        movidos = sum((a - b).length > tol for a, b in zip(puntos, final))
        if n == pelo.name:
            desvios = [((rigid @ a) - b).length for a, b in zip(puntos, final)]
            datos['hair_vertices'] = len(puntos)
            datos['hair_moved'] = movidos
            datos['hair_max_error_m'] = max(desvios)
            datos['hair_rigid'] = sum(e <= tol for e in desvios)
            exigir(movidos > 0 and datos['hair_rigid'] == len(puntos), 'No todo el cabello acompaña a Head rígidamente')
        else:
            datos['garments_moved'][n] = movidos
            exigir(movidos == 0, 'Head arrastra la prenda ' + n)


try:
    probar()
except Exception as exc:
    traceback.print_exc()
    errores.append(type(exc).__name__ + ': ' + str(exc))
informe = {'ok': not errores, 'errors': errores, 'stats': datos}
linea = json.dumps(informe, ensure_ascii=True, allow_nan=False)
args.informe.write_text(linea + '\n', encoding='utf-8')
print('DOTO_MOTION_JSON:' + linea, flush=True)
if errores:
    raise RuntimeError('Falló la prueba de movimiento del VRoid')
