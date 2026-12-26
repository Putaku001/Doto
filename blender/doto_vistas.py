"""Vistas de inspección del peinado con la cámara y las luces de Doto."""

from pathlib import Path

import bpy
from mathutils import Vector


def _puntos_cabeza(escena, cabello):
    """Usa la pose evaluada, incluido el contorno de los mechones."""
    grafo = bpy.context.evaluated_depsgraph_get()
    for obj in escena.objects:
        if obj.type != 'MESH' or obj.hide_render:
            continue
        nombre = obj.name.partition('.')[0].lower()
        completo = obj == cabello or nombre in ('face', 'head', 'cara', 'cabeza')
        if not completo and nombre not in ('body', 'cuerpo'):
            continue
        malla = obj.evaluated_get(grafo)
        mundo = malla.matrix_world
        grupos = {g.index for g in malla.vertex_groups
                  if g.name.lower().split(':')[-1] in ('head', 'j_bip_c_head', 'cabeza', 'def-head')}
        for v in malla.data.vertices:
            if completo or any(g.group in grupos and g.weight > .5 for g in v.groups):
                yield mundo @ v.co


def _encuadrar(camara, puntos, direccion):
    # Los límites en el plano de la cámara incluyen las puntas reales en cada giro.
    rotacion = (-direccion).to_track_quat('-Z', 'Y')
    inversa = rotacion.inverted()
    ejes = list(zip(*(inversa @ p for p in puntos)))
    minimo = Vector(tuple(map(min, ejes)))
    maximo = Vector(tuple(map(max, ejes)))
    escala = 1.26 * max(maximo.x - minimo.x, maximo.y - minimo.y)
    centro = (maximo + minimo) * .5
    centro.y -= .035 * escala  # Deja algo más de espacio por debajo del mentón.
    centro.z += camara.data.clip_end * .5
    matriz = rotacion.to_matrix().to_4x4()
    matriz.translation = rotacion @ centro
    camara.matrix_world = matriz
    camara.data.ortho_scale = escala


def renderizar_vistas(escena, salida, cabello, frente):
    """Reutiliza el estudio ortográfico de preview.png para cuatro PNG de 512 px."""
    camara = escena.camera
    if not camara or camara.data.type != 'ORTHO':
        raise ValueError('Las vistas de cabello requieren la cámara ortográfica del estudio')
    puntos = list(_puntos_cabeza(escena, cabello))
    if not puntos:
        raise ValueError('No hay geometría de cabeza para encuadrar')
    arriba = Vector((0, 0, 1))
    frente = Vector((frente.x, frente.y, 0)).normalized()
    izquierda = arriba.cross(frente)
    vistas = (
        ('frente', frente),
        ('espalda', -frente),
        # Azimut lateral. Elevar ligeramente la cámara evita la superposición
        # de los dedos y el mentón en la pose T de VRoid.
        ('perfil_izquierdo', (izquierda + arriba * .16).normalized()),
        ('superior_34', (frente + izquierda * .78 + arriba * .88).normalized()),
    )
    render = escena.render
    matriz, escala = camara.matrix_world.copy(), camara.data.ortho_scale
    ruta, persistencia = render.filepath, render.use_persistent_data
    ciclos = escena.cycles if render.engine == 'CYCLES' else None
    if ciclos:
        muestras, filtro = ciclos.samples, ciclos.use_denoising
    try:
        if ciclos:
            ciclos.samples = 40
            ciclos.use_denoising = True
            render.use_persistent_data = True
        for nombre, direccion in vistas:
            _encuadrar(camara, puntos, direccion)
            render.filepath = str(Path(salida) / (nombre + '.png'))
            if 'FINISHED' not in bpy.ops.render.render(scene=escena.name, write_still=True):
                raise RuntimeError('No se pudo renderizar la vista ' + nombre)
    finally:
        camara.matrix_world, camara.data.ortho_scale = matriz, escala
        render.filepath, render.use_persistent_data = ruta, persistencia
        if ciclos:
            ciclos.samples = muestras
            ciclos.use_denoising = filtro
