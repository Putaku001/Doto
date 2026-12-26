"""Regresiones en Blender sobre el VRoid equipado o el cuerpo base con peinado."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from doto_audit import MAX_GARMENT_BODY_CLIP, MAX_HAIR_FACE_CLIP, _detectar_prendas, run_audit

if not bpy.app.background:
    raise RuntimeError("La prueba vuelve a abrir archivos. Usa --background.")
parser = argparse.ArgumentParser()
parser.add_argument("directorio", type=Path)
parser.add_argument("--sin-ropa", action="store_true", help="Exige el cuerpo sin prendas adicionales")
args = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
directorio = args.directorio.resolve()
glb = directorio / 'personaje.glb'


def abrir():
    bpy.ops.wm.open_mainfile(filepath=str(directorio / 'personaje.blend'), use_scripts=False)
    if args.sin_ropa and _detectar_prendas():
        raise AssertionError("La escena contiene prendas pese a --sin-ropa")
    return bpy.data.objects['Doto_Hair_Base'], None if args.sin_ropa else bpy.data.objects['chaleco']


def auditar(ropa):
    prendas = [] if ropa is None else [ropa.name, 'ropa_inferior', 'botas']
    return run_audit(glb=glb, prendas=prendas)


def rechazar(caso, cambio, metrica=None, limite=0):
    pelo, ropa = abrir()
    cambio(pelo, ropa)
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        try:
            auditar(ropa)
        except SystemExit as exc:
            if exc.code != 1:
                raise
        else:
            raise AssertionError("Se aceptó " + caso)
    linea, = [s for s in log.getvalue().splitlines() if s.startswith('DOTO_AUDIT_JSON:')]
    informe = json.loads(linea.split(':', 1)[1])
    if informe["ok"] or not informe["errors"] or informe["stats"]["post_export"]:
        raise AssertionError("Informe incoherente para " + caso)
    if metrica and (informe["stats"].get(metrica, 0) <= limite
                    or not any(metrica in error for error in informe["errors"])):
        raise AssertionError(f"Rechazo ajeno a {metrica}: {informe}")
    print("Rechazo confirmado", caso, informe["errors"])


def invadir_rostro(pelo, ropa):
    frente = Vector(pelo.get("doto_frente", (0, -1, 0))).normalized()
    pelo.matrix_world = Matrix.Translation(-.035 * frente) @ pelo.matrix_world


def encoger_prenda(pelo, ropa):
    centro = sum((ropa.matrix_world @ Vector(p) for p in ropa.bound_box), Vector()) / 8
    ropa.matrix_world = (Matrix.Translation(centro) @ Matrix.Diagonal((.75, .75, 1, 1))
                         @ Matrix.Translation(-centro) @ ropa.matrix_world)


rechazar("Hairs vacía", lambda pelo, ropa: bpy.data.collections['Hairs'].objects.unlink(pelo))
rechazar("malla vacía", lambda pelo, ropa: pelo.data.clear_geometry())
rechazar("cabello sin rig", lambda pelo, ropa: pelo.modifiers.clear())
rechazar("cabello sin grupos", lambda pelo, ropa: pelo.vertex_groups.clear())
rechazar("peso parcial", lambda pelo, ropa:
         pelo.vertex_groups['J_Bip_C_Head'].add([0], .5, 'REPLACE'))
if not args.sin_ropa:
    rechazar("prenda sin rig", lambda pelo, ropa: ropa.modifiers.clear())
    rechazar("prenda sin grupos", lambda pelo, ropa: ropa.vertex_groups.clear())
# La escena contiene una pieza válida cuyo nombre no figura en el GLB original.
rechazar("cabello ausente al reimportar", lambda pelo, ropa: setattr(pelo, "name", "Doto_Hair_Base.123"))
if not args.sin_ropa:
    rechazar("prenda ausente al reimportar", lambda pelo, ropa: setattr(ropa, "name", "chaleco_nuevo"))
rechazar("cabello dentro de Face", invadir_rostro, "hair_face_clipping", MAX_HAIR_FACE_CLIP)
if not args.sin_ropa:
    rechazar("Body atraviesa el chaleco", encoger_prenda, "garment_body_clipping", MAX_GARMENT_BODY_CLIP)
_, chaleco = abrir()
informe = auditar(chaleco)
if not informe['stats']['post_export']:
    raise AssertionError("Falta la auditoría de reimportación del GLB")
