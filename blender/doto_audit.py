"""Audita las superficies evaluadas, su rig y el GLB reimportado en Blender."""

import json
from pathlib import Path

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree


# Distancias en metros. Se toleran contactos superficiales y pequeñas islas
# de muestras en las costuras. El presupuesto GLB incluye los contornos.
TOLERANCIA = 0.004
MAX_HAIR_FACE_CLIP = 25
MAX_GARMENT_BODY_CLIP = 40
MAX_EXPORTED_HAIR_VERTS = 15_000


def _detectar_prendas():
    etiquetas = ("ropa_", "calzado", "chaleco", "cargo", "pantalon", "botas", "camisa",
                 "vestido", "falda", "cloth", "outfit", "shirt", "pants", "boots", "jacket")
    prendas = ("ropa_superior", "ropa_inferior", "calzado")
    return {o.name for o in bpy.context.scene.objects
            if o.type == "MESH" and (o.get("doto_slot") in prendas
                                    or any(t in o.name.lower() for t in etiquetas))}


def _superficie(obj, grafo):
    """Vértices en el mundo y triángulos sin la segunda piel de tinta."""
    evaluado = obj.evaluated_get(grafo)
    malla = evaluado.data
    tinta = {i for i, m in enumerate(malla.materials)
             if m and m.name.split(".")[0] == "Doto_Outline"}
    puntos = [evaluado.matrix_world @ v.co for v in malla.vertices]
    caras = [tuple(t.vertices) for t in malla.loop_triangles if t.material_index not in tinta]
    if not caras:
        raise ValueError(f"Sin superficie evaluable en {obj.name}.")
    return puntos, caras


def _caja(puntos, caras):
    usados = {i for cara in caras for i in cara}
    ejes = list(zip(*(puntos[i] for i in usados)))
    return Vector(map(min, ejes)), Vector(map(max, ejes))


def _pelo_cara(cabello, cara, frente, integrada):
    """Proyecta desde delante para ver el rostro exterior, incluidos ojos y nariz."""
    puntos, caras = cara
    bajo, alto = _caja(puntos, caras)
    if integrada:
        # Una malla de cuerpo entero también puede incluir la cabeza.
        suelo = alto.z - (alto.z - bajo.z) * .16
        caras = [t for t in caras if all(puntos[i].z >= suelo for i in t)]
        if not caras:
            raise ValueError("No hay superficie de cabeza evaluable en el cuerpo.")
        bajo, alto = _caja(puntos, caras)
    arbol = BVHTree.FromPolygons(puntos, caras, all_triangles=True)
    centro = (bajo + alto) * .5
    lateral = Vector((-frente.y, frente.x, 0))
    semiancho = sum(abs(c * l) for c, l in zip(alto - bajo, lateral)) * .4
    alcance = (alto - bajo).length
    vertices, triangulos = cabello
    total = 0
    for i in {i for t in triangulos for i in t}:
        v = vertices[i]
        # La mitad posterior incluye el casquete interior. Los extremos
        # laterales de Face suelen ser las orejas, no el rostro.
        if not bajo.z <= v.z <= alto.z or (v - centro).dot(frente) < 0:
            continue
        if abs((v - centro).dot(lateral)) > semiancho:
            continue
        q, normal, _, _ = arbol.ray_cast(v + frente * alcance, -frente, alcance)
        if q is not None and (q - v).dot(normal) > TOLERANCIA:
            total += 1
    return total


def _muestras_cuerpo(cuerpo):
    puntos, caras = cuerpo
    # Normales geométricas de la piel, independientes de las de sombreado.
    normales = {}
    for a, b, c in caras:
        normal = (puntos[b] - puntos[a]).cross(puntos[c] - puntos[a])
        for i in (a, b, c):
            normales.setdefault(i, Vector())
            normales[i] += normal
    return [(puntos[i], n.normalized()) for i, n in normales.items() if n.length_squared]


def _aberturas(rig, estatura):
    """Zonas articulares donde termina una prenda. Solo se omiten cerca del borde."""
    for hueso in rig.pose.bones:
        alias = hueso.name.split(":")[-1].casefold().replace("_", "")
        for terminacion, radio in (("neck", .045), ("hand", .03), ("foot", .025)):
            if alias.endswith(terminacion):
                yield terminacion, rig.matrix_world @ hueso.head, radio * estatura


def _prenda_cuerpo(muestras, prenda, aberturas=()):
    puntos, caras = prenda
    bajo, alto = _caja(puntos, caras)
    arbol = BVHTree.FromPolygons(puntos, caras, all_triangles=True)
    # Las aberturas horizontales (dobladillo, cuello, tobillos) y los
    # extremos de las mangas no deben cerrar artificialmente el volumen.
    tamano = alto - bajo
    borde = min(.012, tamano.z * .08)
    eje = 0 if tamano.x > tamano.y else 1
    margen = .04 * tamano[eje] if tamano[eje] > 2 * tamano.z else 0
    extremos = []
    for nombre, centro, radio in aberturas:
        if nombre == "hand":
            distancia = min(abs(centro[eje] - x[eje]) for x in (bajo, alto))
        elif nombre == "neck":
            distancia = abs(centro.z - alto.z)
        else:
            distancia = min(abs(centro.z - x.z) for x in (bajo, alto))
        if distancia < radio:
            extremos.append((centro, radio))
    total = 0
    for v, n in muestras:
        if not bajo.z + borde < v.z < alto.z - borde:
            continue
        if not bajo[eje] + margen <= v[eje] <= alto[eje] - margen:
            continue
        if any((v - c).length < radio for c, radio in extremos):
            continue
        # Un rayo entrante debe encontrar tela cercana, no la pared
        # opuesta. Descarta impactos tangenciales y pliegues cubiertos por
        # otra capa exterior. El valor absoluto admite paneles de dos caras.
        q, normal, _, distancia = arbol.ray_cast(v, -n, .06)
        if q is None:
            continue
        acuerdo = abs(n.dot(normal))
        if acuerdo <= .5 or distancia * acuerdo <= TOLERANCIA:
            continue
        if arbol.ray_cast(v, n, .08)[0] is None:
            total += 1
    return total


def _medir_clipping(rig, pelo, prendas, stats, errores):
    grafo = bpy.context.evaluated_depsgraph_get()
    objetos = bpy.context.scene.objects
    excluir = pelo | prendas
    candidatos = [o for o in objetos if o.type == "MESH" and o.name not in excluir
                  and o.find_armature() == rig]
    nombres = {o.name.split(".")[0].lower(): o for o in candidatos}
    cara = nombres.get("face") or nombres.get("cara")
    cuerpo = nombres.get("body") or nombres.get("cuerpo") or nombres.get("cuerpo_base")
    if not cuerpo:
        cuerpo = max((o for o in candidatos if o != cara),
                     key=lambda o: o.dimensions.z, default=None)
    if prendas and not cuerpo:
        raise ValueError("Falta la malla corporal para comprobar la ropa.")
    piel = _superficie(cuerpo, grafo) if cuerpo else None
    rostro = _superficie(cara, grafo) if cara else piel
    generados = set()
    for nombre in sorted(pelo):
        obj = objetos[nombre]
        if obj.get("doto_procedural") or nombre.split(".")[0] == "Doto_Hair_Base":
            if not rostro:
                raise ValueError("Falta una región facial para comprobar el peinado.")
            generados.add(nombre)
            frente = Vector(obj.get("doto_frente", (0, -1, 0))).normalized()
            stats["hair_face_clipping"] += _pelo_cara(
                _superficie(obj, grafo), rostro, frente, cara is None)
    if prendas:
        muestras = _muestras_cuerpo(piel)
        bajo, alto = _caja(*piel)
        aberturas = list(_aberturas(rig.evaluated_get(grafo), alto.z - bajo.z))
        for nombre in sorted(prendas):
            stats["garment_body_clipping"] += _prenda_cuerpo(
                muestras, _superficie(objetos[nombre], grafo), aberturas)
    for campo, limite in (("hair_face_clipping", MAX_HAIR_FACE_CLIP),
                          ("garment_body_clipping", MAX_GARMENT_BODY_CLIP)):
        if stats[campo] > limite:
            errores.append(f"{campo}: {stats[campo]} penetraciones, máximo {limite}.")
    return generados


def _esqueleto(rig=None, huesos=None):
    candidatos = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    if rig is not None:
        candidatos = [o for o in candidatos if o == rig]
    if huesos is not None:
        candidatos = [o for o in candidatos if set(o.data.bones.keys()) == huesos]
    if len(candidatos) != 1:
        raise ValueError("No se identificó un único esqueleto con los huesos esperados.")
    return candidatos[0]


def _cabeza(rig):
    nombres = {b.name.split(":")[-1].lower(): b.name for b in rig.data.bones}
    for alias in ("j_bip_c_head", "head", "cabeza", "def-head"):
        if alias in nombres:
            return nombres[alias]
    raise ValueError("No se encontró el hueso de cabeza en el esqueleto.")


def _verificar_malla(obj, rig, cabeza):
    if not obj.data.vertices or not obj.data.polygons:
        return "malla sin vértices o sin caras"
    if not any(m.type == "ARMATURE" and m.object == rig and m.use_vertex_groups
               and m.show_render and m.show_viewport for m in obj.modifiers):
        return "falta un modificador Armature activo que apunte al esqueleto"
    grupos = {g.index: g.name for g in obj.vertex_groups
              if g.name in rig.data.bones and rig.data.bones[g.name].use_deform}
    if not grupos:
        return "sin grupos de vértices vinculados a huesos deformantes"
    for v in obj.data.vertices:
        pesos = [(grupos[g.group], g.weight) for g in v.groups if g.group in grupos and g.weight]
        if cabeza:
            if pesos != [(cabeza, 1.0)]:
                return f"el vértice {v.index} requiere peso exclusivo 1.0 en {cabeza}"
        elif not any(peso > 0 for _, peso in pesos):
            return f"vértice {v.index} sin peso en el esqueleto"
    return None


def _inspeccionar(rig, cabeza, pelo, prendas, errores, triangulos, etapa):
    cantidad = 0
    for nombre in sorted(pelo | prendas):
        obj = bpy.context.scene.objects.get(nombre)
        if obj is None or obj.type != "MESH":
            problema = "no existe como malla en la escena"
        else:
            if nombre in pelo:
                cantidad += len(obj.data.vertices)
            # Un VRM externo puede llevar mechones con cadenas de huesos.
            generado = nombre in pelo and nombre.split(".")[0] == "Doto_Hair_Base"
            problema = _verificar_malla(obj, rig, cabeza if generado else None)
            # glTF triangula las caras y puede dividir vértices en las costuras.
            caras = len(obj.data.loop_triangles)
            esperadas = triangulos.setdefault(nombre, caras)
            if not problema and caras != esperadas:
                problema = f"se esperaban {esperadas} triángulos y se encontraron {caras}"
        if problema:
            errores.append(f"{etapa} · {nombre} · {problema}.")
    return cantidad


def _auditar(glb, prendas, cabeza, rig, stats, errores):
    coleccion = bpy.data.collections.get("Hairs")
    pelo = {o.name for o in coleccion.all_objects if o.type == "MESH"} if coleccion else set()
    if not pelo:
        raise ValueError("La colección Hairs no existe, está vacía o no contiene mallas.")
    prendas = _detectar_prendas() | set(prendas or ())
    if prendas & pelo:
        raise ValueError("Una prenda está registrada como cabello en Hairs.")
    stats.update(hair_objects=len(pelo), garments=len(prendas),
                 hair_vertices=sum(len(bpy.data.objects[n].data.vertices) for n in pelo))
    rig = _esqueleto(rig)
    huesos = set(rig.data.bones.keys())
    cabeza = cabeza or _cabeza(rig)
    if cabeza not in huesos:
        raise ValueError(f"No existe el hueso de cabeza {cabeza}.")
    stats.update(bones=len(huesos), head_bone=cabeza)
    triangulos = {}
    stats["hair_vertices"] = _inspeccionar(
        rig, cabeza, pelo, prendas, errores, triangulos, "Escena")
    if errores:
        return
    stats["hair_triangles"] = sum(triangulos[n] for n in pelo)
    generados = _medir_clipping(rig, pelo, prendas, stats, errores)
    if errores or glb is None:
        return

    # Las colecciones de Blender no viajan en glTF. Se identifican las mallas
    # por los nombres capturados ANTES de vaciar la escena de trabajo.
    if not bpy.app.background:
        raise RuntimeError("La reimportación requiere Blender en modo --background.")
    ruta = Path(glb).resolve(strict=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if "FINISHED" not in bpy.ops.import_scene.gltf(filepath=str(ruta), disable_bone_shape=True):
        raise ValueError("No se pudo reimportar el GLB.")
    rig_glb = _esqueleto(huesos=huesos)
    cantidad = _inspeccionar(rig_glb, cabeza, pelo, prendas, errores, triangulos, "GLB")
    stats["exported_hair_vertices"] = cantidad
    if not errores and generados:
        vertices = sum(len(bpy.context.scene.objects[n].data.vertices) for n in generados)
        if vertices > MAX_EXPORTED_HAIR_VERTS:
            errores.append(f"El cabello procedural exporta {vertices} vértices, "
                           f"máximo {MAX_EXPORTED_HAIR_VERTS}.")
    if not errores:
        stats.update(exported_garments=len(prendas), post_export=True)


def run_audit(glb=None, prendas=None, cabeza=None, rig=None, salida=None, preliminar=False):
    """Solo la auditoría final anuncia éxito. Con glb se reemplaza la escena headless."""
    stats = {"hair_objects": 0, "hair_vertices": 0, "garments": 0, "post_export": False,
             "hair_face_clipping": 0, "garment_body_clipping": 0, "hair_triangles": 0}
    errores = []
    try:
        _auditar(glb, prendas, cabeza, rig, stats, errores)
    except Exception as exc:
        errores.append(f"{type(exc).__name__}: {exc}")
    informe = {"ok": not errores, "errors": errores, "stats": stats}
    if preliminar and not errores:
        return informe
    if salida is not None:
        try:
            Path(salida).write_text(json.dumps(informe) + "\n", encoding="utf-8")
        except OSError as exc:
            errores.append(f"No se pudo guardar la auditoría: {exc}")
            informe["ok"] = False
    print("DOTO_AUDIT_JSON:" + json.dumps(informe), flush=True)
    if errores:
        raise SystemExit(1)
    return informe


if __name__ == "__main__":
    run_audit()
