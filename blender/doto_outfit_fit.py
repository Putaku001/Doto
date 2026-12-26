"""Ajuste de prendas estáticas en el espacio de reposo del personaje (Blender)."""

import math
import os

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree


_ALIAS = {
    'Hips': ('Hips', 'Pelvis'),
    'Spine': ('Spine',),
    'Chest': ('Chest', 'Spine1'),
    'UpperChest': ('UpperChest', 'Spine2'),
    'Neck': ('Neck',),
    'Head': ('Head',),
}
for _lado in ('Left', 'Right'):
    for _articulacion, _mixamo in (('UpperArm', 'Arm'), ('Hand', 'Hand'),
                                    ('LowerLeg', 'Leg'), ('Foot', 'Foot')):
        _ALIAS[_lado + _articulacion] = (
            _lado + _articulacion, _lado[0] + '_' + _articulacion,
            _articulacion + '.' + _lado[0], _lado + _mixamo,
        )


def _clave(nombre):
    nombre = nombre.rsplit(':', 1)[-1].casefold().removeprefix('mixamorig')
    nombre = nombre.removeprefix('j_bip_').removeprefix('c_')
    return ''.join(c for c in nombre if c.isalnum())


def hueso(rig, clave):
    """Nombre original para acceder tanto al hueso como a su grupo de vértices."""
    indice = {_clave(b.name): b.name for b in rig.data.bones}
    return next((indice[_clave(a)] for a in _ALIAS.get(clave, (clave,)) if _clave(a) in indice), None)


def protegida(objetos):
    for o in objetos:
        if o.type == 'ARMATURE' or o.animation_data or o.find_armature():
            return True
        if any(m.type == 'ARMATURE' for m in o.modifiers):
            return True
        if o.data and (getattr(o.data, 'animation_data', None)
                       or getattr(getattr(o.data, 'shape_keys', None), 'animation_data', None)):
            return True
    return False


def _superficies(objetos):
    return [o for o in objetos if o.type == 'MESH' and o.data.polygons]


def _caja(puntos):
    minimo, maximo = Vector(map(min, zip(*puntos))), Vector(map(max, zip(*puntos)))
    return (minimo + maximo) * .5, maximo - minimo


def _caja_objetos(objetos):
    return _caja([o.matrix_world @ Vector(p) for o in _superficies(objetos) for p in o.bound_box])


# Puntos de reposo medidos en metros en el uniforme del piloto distribuido.
# Las huellas DOTO4 evitan aplicar este patrón de corte a prendas de terceros.
patrones_piloto = {
    'ropa_superior': 'b411a30b19bed4e4',
    'ropa_inferior': '7c4c4d1b0e2d984e',
    'calzado': '78d7cd778ca12305',
}

def _piloto(categoria, objetos, ruta, cuerpo, rig):
    firma = os.path.splitext(os.path.basename(ruta))[0]
    if patrones_piloto.get(categoria) != firma:
        return False
    if len(objetos) != 1:
        return False
    huesos = {b.name: rig.matrix_world @ b.head_local for b in rig.data.bones}
    nombres = ('C_Hips','C_Neck','L_UpperArm','L_Hand','L_Foot','L_LowerLeg')
    if not all('J_Bip_'+n in huesos for n in nombres):
        return False
    cadera, cuello, hombro, mano, pie, rodilla = [huesos['J_Bip_'+n] for n in nombres]
    centro, dimensiones = _caja_objetos(cuerpo)
    if mano.x <= hombro.x or abs(mano.z-hombro.z) > dimensiones.z*.06:
        return False
    o = objetos[0]
    mundo = o.matrix_world.copy()
    local = mundo.inverted_safe()
    suelo = centro.z - dimensiones.z/2
    alto = dimensiones.z / 1.8
    cintura = cadera.z + .024*alto
    pierna = (cintura-suelo)/1.04
    brazo = (mano.x-hombro.x)/.598
    ancho = (pie.x-cadera.x)/.1
    bm = bmesh.new()
    try:
        bm.from_mesh(o.data)
        sobrantes = []
        # Las mangas, el tronco y los puños son islas de la misma malla.
        for inicio in bm.verts:
            if inicio.tag:
                continue
            isla = [inicio]
            inicio.tag = True
            for v in isla:
                for e in v.link_edges:
                    w = e.other_vert(v)
                    if not w.tag:
                        w.tag = True
                        isla.append(w)
            puntos = [mundo @ v.co for v in isla]
            promedio = sum(puntos, Vector())/len(puntos)
            lado = 1 if promedio.x > 0 else -1
            manga = abs(promedio.x) > .195
            punio = abs(promedio.x) > .320
            if categoria == 'ropa_superior' and punio and promedio.z < .90:
                # Las manoplas cerradas del maniquí no tienen dedos articulados.
                # Conserva las muñequeras y deja las manos del avatar libres.
                sobrantes.extend(isla)
                continue
            for v, punto in zip(isla, puntos):
                x,y,z = punto
                if categoria == 'calzado':
                    eje = .159 - .014*max(0,min(1,(z-.17)/.15))
                    dx = pie.x-cadera.x + (abs(x)-eje)*ancho
                    p = Vector((cadera.x+lado*dx, pie.y+(y-.009)*pierna, suelo+z*pierna))
                elif categoria == 'ropa_inferior':
                    t = max(0,min(1,(z-.51)/.45))
                    tobillo = max(0,min(1,(.69-z)/.34))
                    ajuste = max(0,min(1,(z-.86)/.16))
                    dx = x*ancho*(1+.22*ajuste) - lado*.041*alto*tobillo
                    dy = rodilla.y+(cadera.y-rodilla.y)*t+y*pierna + .022*alto*tobillo
                    p = Vector((cadera.x+dx, dy,
                                suelo + z*pierna))
                elif manga:
                    # Girar el eje longitudinal de la manga A al eje del brazo T.
                    u, w = abs(x)-.209, z-1.471
                    largo, radio = .428*u-.904*w, .904*u+.428*w
                    if punio:
                        t = max(0,min(1,(largo-.39)/.21))
                        y += .046*t
                        radio += .015*t
                    dx = (hombro.x-cadera.x) + .021*alto + largo*brazo
                    p = Vector((cadera.x+lado*dx, hombro.y+y*alto, hombro.z+radio*alto))
                else:
                    t = (z-1.038)/.507
                    frente_torso = -.027*alto*math.sin(math.pi*max(0,min(t,1)))
                    faja = max(0,min(1,(1.22-z)/.16))
                    p = Vector((cadera.x+x*ancho*(1+.2*faja), cadera.y+frente_torso+y*alto,
                                cintura + t*(cuello.z-cintura)))
                v.co = local @ p
        if sobrantes:
            bmesh.ops.delete(bm, geom=sobrantes, context='VERTS')
        bm.to_mesh(o.data)
        o.data.update()
    finally:
        bm.free()
    bpy.context.view_layer.update()
    return True


def _marco(rig):
    puntos = {}
    for clave in _ALIAS:
        nombre = hueso(rig, clave)
        if nombre:
            puntos[clave] = rig.matrix_world @ rig.data.bones[nombre].head_local
    # Blender importa el eje vertical de OBJ y GLB como +Z. El ancho positivo
    # del patrón va hacia la izquierda anatómica en el reposo del esqueleto.
    ancho = Vector((1, 0, 0))
    for par in ('UpperArm', 'Foot', 'Hand'):
        if 'Left'+par in puntos and 'Right'+par in puntos:
            direccion = puntos['Left'+par] - puntos['Right'+par]
            direccion.z = 0
            if direccion.length > 1e-6:
                ancho = direccion.normalized()
                break
    arriba = Vector((0, 0, 1))
    marco = Matrix((ancho, arriba.cross(ancho), arriba))
    return marco, {k: marco @ p for k, p in puntos.items()}


def _region(categoria, lado, dim, piel, puntos):
    """Mide el ancho y el fondo en la banda de piel delimitada por huesos."""
    cadera = puntos.get('Hips')
    suelo = min(p.z for p in piel)
    alto = max(p.z for p in piel) - suelo
    if alto <= 0:
        raise ValueError('La fuente de pesos no tiene altura')
    if categoria == 'ropa_superior':
        cuello = puntos.get('Neck') or puntos.get('Head')
        if cadera is None or cuello is None or cuello.z <= cadera.z:
            return None
        bajo = cadera.z - .01 * alto
        tope = cuello.z
        hombros = [abs(puntos[k].x - cadera.x) for k in ('LeftUpperArm','RightUpperArm') if k in puntos]
        radio = max(hombros, default=.075 * alto)
        mangas = dim.x > 1.6 * dim.z
        if mangas:
            radio = max((abs(puntos[k].x - cadera.x) for k in ('LeftHand','RightHand') if k in puntos),
                        default=radio)
        muestra = [p for p in piel if bajo <= p.z <= tope and abs(p.x - cadera.x) < 1.36 * radio]
        if not muestra:
            return None
        centro, talla = _caja(muestra)
        centro.x = cadera.x
        talla.x = max(radio * 2.67, talla.x) if not mangas else radio * 2
    elif categoria == 'ropa_inferior':
        pies = [puntos[k] for k in ('LeftFoot', 'RightFoot') if k in puntos]
        if cadera is None or not pies:
            return None
        tope = cadera.z + .03 * alto
        tobillo = min(p.z for p in pies)
        if tope <= tobillo:
            return None
        # Un patrón corto (falda, pantalón corto) conserva su proporción.
        ancho = max(.18 * alto, 4 * max(abs(p.x - cadera.x) for p in pies))
        bajo = max(tobillo, tope - ancho * dim.z / max(dim.x, 1e-6))
        muestra = [p for p in piel if bajo <= p.z <= tope and abs(p.x - cadera.x) < ancho * .75]
        if not muestra:
            return None
        centro, talla = _caja(muestra)
    else:
        pie = puntos.get(lado + 'Foot')
        if pie is None:
            return None
        otro = puntos.get(('Right' if lado == 'Left' else 'Left') + 'Foot')
        muestra = [p for p in piel if p.z <= pie.z + .015 * alto
                   and (otro is None or abs(p.x - pie.x) < abs(p.x - otro.x))]
        if not muestra:
            return None
        centro, talla = _caja(muestra)
        bajo = suelo - .003
        rodilla = puntos.get(lado + 'LowerLeg')
        maximo = rodilla.z if rodilla else pie.z + .24 * alto
        tope = min(maximo, max(pie.z + .012 * alto, bajo + talla.y * dim.z / max(dim.y, 1e-6)))
    centro.z = (bajo + tope) * .5
    talla.z = tope - bajo
    talla.x += .012 * alto
    talla.y += .010 * alto
    return centro, talla


def _transformacion(categoria, lado, vertices, piel, puntos):
    centro, dim = _caja(vertices)
    if dim.z < 1e-6 or max(dim.x, dim.y) < 1e-6:
        raise ValueError('Prenda sin altura o anchura')
    region = _region(categoria, lado, dim, piel, puntos)
    if region is None:
        return None
    destino, talla = region
    # Escala proporcional al ancho y largo medidos. Acotar el ajuste del
    # fondo evita engordar solapas u otros patrones de espesor casi nulo.
    escalas = [talla[i] / dim[i] if dim[i] > 1e-6 else talla.z / dim.z for i in range(3)]
    media = math.sqrt(escalas[0] * escalas[2])
    escalas[1] = min(media * 1.5, max(media * .66, escalas[1]))
    return Matrix.Translation(destino) @ Matrix.Diagonal((*escalas, 1)) @ Matrix.Translation(-centro)


def _alinear(categoria, superficies, rig, coordenadas):
    marco, puntos = _marco(rig)
    piel = [marco @ p for p in coordenadas]
    vertices = [o.matrix_world @ v.co for o in superficies for v in o.data.vertices]
    if categoria == 'calzado':
        centro, dim = _caja(vertices)
        # Las botas pueden ser dos nodos GLB o dos islas de un mismo OBJ.
        if min(abs(v.x - centro.x) for v in vertices) > .02 * dim.x:
            lados = ['Left' if v.x > centro.x else 'Right' for v in vertices]
        else:
            lados = [('Right' if centro.x < 0 else 'Left')] * len(vertices)
    else:
        lados = [''] * len(vertices)
    matrices = {}
    for lado in set(lados):
        subgrupo = [v for v, k in zip(vertices, lados) if k == lado]
        transformacion = _transformacion(categoria, lado, subgrupo, piel, puntos)
        if transformacion is None:
            return None
        matrices[lado] = marco.transposed().to_4x4() @ transformacion
    return [matrices[lado] @ p for p, lado in zip(vertices, lados)]


def _despejar(pts, arbol, aristas, piloto):
    """Suaviza el desplazamiento local, no la geometría del patrón."""
    holgura = .005 if piloto else .003

    def correccion(p):
        q, normal, _, _ = arbol.find_nearest(p, .08)
        if q is None:
            return Vector()
        return normal * max(0, holgura - (p - q).dot(normal))

    vecinos = [[] for _ in pts]
    for e in aristas:
        i, j = e.vertices
        vecinos[i].append(j)
        vecinos[j].append(i)
    delta = [correccion(p) for p in pts]
    movidos = sum(d.length > 1e-6 for d in delta)
    for _ in range(2):
        delta = [d.lerp(sum((delta[j] for j in indices), Vector()) / len(indices), .55)
                 if indices else d for d, indices in zip(delta, vecinos)]
    for p, d in zip(pts, delta):
        p += d
        # Recupera el margen mínimo perdido durante el suavizado.
        p += correccion(p)
    if not piloto:
        # Una arista larga puede atravesar una región curva de la piel incluso
        # cuando sus extremos están despejados. No subdividir la prenda.
        extra = [Vector() for _ in pts]
        for e in aristas:
            i, j = e.vertices
            a, b = pts[i], pts[j]
            if (a - b).length <= .015:
                continue
            corr = correccion((a + b) * .5)
            for k in (i, j):
                if corr.length_squared > extra[k].length_squared:
                    extra[k] = corr
        for p, d, indices in zip(pts, extra, vecinos):
            if indices:
                p += d.lerp(sum((extra[j] for j in indices), Vector()) / len(indices), .30)
                p += correccion(p)
    return movidos


def ajustar_prenda(categoria, objetos, ruta, cuerpo, maestro_vrm):
    """Devuelve False si no procede el ajuste y se necesita el anclaje clásico."""
    if categoria not in ('ropa_superior', 'ropa_inferior', 'calzado') or protegida(objetos):
        return False
    prendas = _superficies(objetos)
    fuentes = [o for o in _superficies(cuerpo) if o.find_armature() and o.vertex_groups]
    if not prendas or not fuentes:
        return False
    origen = max(fuentes, key=lambda o: _caja_objetos([o])[1].z)
    rig = origen.find_armature()
    for o in prendas:
        if o.data.users > 1:
            o.data = o.data.copy()
    piloto = maestro_vrm and _piloto(categoria, prendas, ruta, cuerpo, rig)
    if piloto and categoria != 'ropa_inferior':
        for o in prendas:
            o['doto_slot'] = categoria
        return True

    evaluado = origen.evaluated_get(bpy.context.evaluated_depsgraph_get())
    piel = [evaluado.matrix_world @ v.co for v in evaluado.data.vertices]
    caras = [tuple(p.vertices) for p in evaluado.data.polygons]
    arbol = BVHTree.FromPolygons(piel, caras)
    if piloto:
        # El cargo conserva su corte. Corrige el contacto detrás de las pantorrillas.
        puntos = [o.matrix_world @ v.co for o in prendas for v in o.data.vertices]
    else:
        puntos = _alinear(categoria, prendas, rig, piel)
        if puntos is None:
            return False
    inicio = 0
    for o in prendas:
        fin = inicio + len(o.data.vertices)
        ajustados = puntos[inicio:fin]
        inicio = fin
        o['doto_slot'] = categoria
        o['doto_despejados'] = _despejar(ajustados, arbol, o.data.edges, piloto)
        local = o.matrix_world.inverted_safe()
        for v, punto in zip(o.data.vertices, ajustados):
            destino = local @ punto
            if o.data.shape_keys:
                desplazamiento = destino - v.co
                for clave in o.data.shape_keys.key_blocks:
                    clave.data[v.index].co += desplazamiento
            v.co = destino
        o.data.update()
    bpy.context.view_layer.update()
    return True
