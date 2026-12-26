"""Cabello Bézier para Blender. Coordenadas de reposo, +Z arriba, -Y frente."""
import math

import bpy
from mathutils import Matrix, Vector


def get_head_anchor(cuerpo=None):
    """Mide la coronilla en reposo: el extremo de Head suele quedar bajo los ojos."""
    objetos = list(cuerpo if cuerpo is not None else bpy.context.scene.objects)
    mallas = {o.name.split('.')[0].lower(): o for o in objetos if o.type == 'MESH'}
    cara = mallas.get("face") or mallas.get("cara")
    torso = mallas.get("body") or mallas.get("cuerpo") or mallas.get("cuerpo_base")
    rig = next((o.find_armature() for o in (cara, torso) if o and o.find_armature()), None)
    rig = rig or next((o for o in objetos if o.type == 'ARMATURE'), None)
    huesos = {b.name.split(':')[-1].lower(): b for b in rig.data.bones} if rig else {}
    hueso = next((huesos[n] for n in ('j_bip_c_head', 'head', 'cabeza', 'def-head')
                  if n in huesos), None)
    centro = None
    if hueso:
        centro = rig.matrix_world @ ((hueso.head_local + hueso.tail_local) * .5)
        largo = (rig.matrix_world.to_3x3() @ (hueso.tail_local - hueso.head_local)).length
        radio = max(largo * .75, .001)
    if cara or torso:
        caja = [(cara or torso).matrix_world @ Vector(p) for p in (cara or torso).bound_box]
        bajo, alto = Vector(map(min, zip(*caja))), Vector(map(max, zip(*caja)))
        techo = alto.z
        if cara and torso:
            coronilla = max((torso.matrix_world @ Vector(p)).z for p in torso.bound_box)
            if alto.z < coronilla < alto.z + (alto.z-bajo.z)*.2:
                techo = coronilla
        radio = (techo - bajo.z) * (.435 if cara else .066)
        if centro is None:
            centro = (bajo + alto) * .5
        centro.z = techo - radio
    if centro is None or radio <= 0:
        raise ValueError("No se encontró Head ni una caja válida de Face o Body")
    return centro, radio, rig, hueso.name if hueso else None


def get_or_create_collection():
    coleccion = bpy.data.collections.get("Hairs") or bpy.data.collections.new("Hairs")
    raiz = bpy.context.scene.collection
    if coleccion not in raiz.children_recursive:
        raiz.children.link(coleccion)
    return coleccion


def create_bevel_profile():
    # Eje corto en X, ancho en Y. El lomo curvo y el reverso bajo dan un rombo suave.
    curva = bpy.data.curves.new("Doto_Hair_Profile", 'CURVE')
    curva.dimensions = '2D'
    seccion = curva.splines.new('POLY')
    perfil = [(0,-1), (.205,-.66), (.295,0), (.205,.66), (0,1), (-.204,0)]
    seccion.points.add(len(perfil)-1)
    for p, (x,y) in zip(seccion.points, perfil):
        p.co = (x,y,0,1)
    seccion.use_cyclic_u = True
    obj = bpy.data.objects.new(curva.name, curva)
    bpy.context.scene.collection.objects.link(obj)
    obj.hide_render = True
    return obj


def _mechon(perfil, col, puntos, radios, normal, color, horizontal=False):
    # Z_UP en un sistema local: la sección ancha sigue la tangente al cráneo,
    # incluso en los tramos que descienden en vertical hasta los hombros.
    # Las mechas horizontales del recogido usan +Z mundial como eje de anchura.
    vertical = Vector((-normal.y,normal.x,0)) if horizontal else Vector((0,0,1))
    base = Matrix((normal, vertical, normal.cross(vertical))).transposed()
    curva = bpy.data.curves.new("Mechón", 'CURVE')
    curva.dimensions = '3D'
    curva.resolution_u = 4
    curva.twist_mode = 'Z_UP'
    curva.bevel_mode = 'OBJECT'
    curva.bevel_object = perfil
    curva.use_fill_caps = True
    curva.materials.append(color)
    spline = curva.splines.new('BEZIER')
    spline.radius_interpolation = 'CARDINAL'
    spline.bezier_points.add(len(puntos)-1)
    for bp, punto, ancho in zip(spline.bezier_points, puntos, radios, strict=True):
        bp.co = base.transposed() @ Vector(punto)
        bp.radius = ancho
        bp.handle_left_type = bp.handle_right_type = 'AUTO'
    obj = bpy.data.objects.new("Mechón", curva)
    col.objects.link(obj)
    obj.matrix_world = base.to_4x4()
    return obj


def _casquete(col, tonos, largo, fleco, estilo):
    """Polo único y anillos concéntricos, sin costura en la coronilla."""
    puntos, caras = [(0,0,1.113)], []
    n, anillos, ecuador = 44, 14, 11
    recogido = estilo == 'coletas'
    recoger = {'bob':.23, 'corto':.33, 'coletas':.37}.get(estilo, .075)
    for j in range(1, anillos + 1):
        for i in range(n):
            a = math.tau*i/n
            x,y = math.sin(a),math.cos(a)
            lado = min(1,max(0,(y+.55)*3.7))
            # Los primeros anillos son independientes del largo y del flequillo.
            u = min(1,j/ecuador)
            v = max(0,(j-ecuador)/(anillos-ecuador))
            borde = max(.24, min(.84, 1.46-fleco))
            t = math.pi*.5*u - math.asin(borde/1.113)*(1-lado)*u**3
            nuca = max(0,y)
            caida = max(.48, largo-1.57-.53*(1-nuca)+.082*math.cos(13*a))
            if recogido:
                caida = .46+.44*nuca
            elif estilo == 'corto':
                caida = max(caida, .49+.34*nuca)
            r = math.sin(t)*(1-recoger*lado*v*v)
            puntos.append((x*1.015*r, y*1.133*r+.14*v*v*lado,
                           1.113*math.cos(t)-v*(caida*lado+.065*(1-lado))))
            k, l = 1+(j-1)*n+i, 1+(j-1)*n+(i+1)%n
            caras.append((0,l,k) if j==1 else (k-n,l-n,l,k))
    datos = bpy.data.meshes.new("Raíces")
    datos.from_pydata(puntos, [], caras)
    datos.materials.append(tonos[0])
    datos.materials.append(tonos[3])
    for cara in datos.polygons:
        if not recogido and cara.index >= (ecuador+2)*n:
            cara.material_index = 1
    obj = bpy.data.objects.new("Raíces", datos)
    obj['doto_casquete_vertices'] = len(puntos)
    col.objects.link(obj)
    return obj


def _material(nombre, color, factor):
    m = bpy.data.materials.get(nombre) or bpy.data.materials.new(nombre)
    m.diffuse_color = tuple(min(1, c*factor) for c in color[:3]) + (1,)
    if not m.node_tree:
        m.use_nodes = True
    shader = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    shader.inputs["Base Color"].default_value = m.diffuse_color
    shader.inputs["Roughness"].default_value = .59
    shader.inputs["Specular IOR Level"].default_value = .13
    return m


def _posterior(agregar, estilo, espalda):
    # Unidades de radio. Las raíces nacen bajo la cúpula a lo largo de una raya
    # desplazada. Ninguna punta ni remolino sobresale del polo de la superficie.
    bob, corto = estilo == 'bob', estilo == 'corto'
    cantidad = 7 if corto else 8
    for i in range(-cantidad, cantidad+1):
        lateral = abs(i)/cantidad
        a = math.radians(104*i/cantidad)
        x, y = math.sin(a), math.cos(a)
        onda = math.sin(i*2.4)
        raiz = (-.054+.07*x, .017+.096*y+.01*onda, 1.111-.012*y)
        hombro = (.56*x-.028, .65*y, .974+.013*onda)
        if corto:
            # Mechas superpuestas. Las más altas abren sus puntas hacia fuera.
            punta = min(-.34, 1.09-espalda) - .73 + .54*lateral**2 + .097*onda
            yield agregar(a, [raiz, hombro, (.995*x,1.13*y,.48),
                (1.06*x+.03*y,1.225*y,.068),
                (1.025*x+.084*y,1.125*y+.082, .53*punta),
                ((.85+.08*onda)*x+.125*y,.87*y+.155,punta)],
                [.026,.146,.19,.208,.167,.005], [0,2,0,1][i%4])
            if i%2:
                yield agregar(a, [(.25*x,.28*y,1.023),(.75*x,.847*y,.879),
                    (1.07*x,1.222*y,.458),(1.115*x-.052*y,1.281*y,.09),
                    (1.167*x-.197*y,1.282*y+.181,-.36+.11*onda)],
                    [.024,.118,.194,.172,.004], 1 if i in (-5,3) else 0)
        elif bob:
            punta = min(-.25, .86-espalda) - .255*lateral + .052*onda
            yield agregar(a, [raiz,hombro,(1.005*x,1.142*y,.485),
                (1.118*x,1.257*y,.025),(1.158*x+.04*y,1.303*y,.53*punta),
                (1.094*x+.053*y,1.214*y+.03,.85*punta),
                (.879*x+.083*y,.918*y+.104,punta)],
                [.021,.158,.19,.208,.207,.156,.005], [0,1,0,2,0][i%5])
        else:
            punta = min(-.15,1.16-espalda*(1-.16*lateral**2)-.135*onda)
            giro = .075*math.cos(a*2)
            yield agregar(a, [raiz,hombro,(.987*x,1.124*y,.47),
                (1.069*x+giro*y,1.24*y-giro*x,.117),
                (1.115*x+.085*y,1.32*y+.085*lateral,.54*punta),
                (1.15*x+.06*y,1.38*y+.16*lateral,punta+min(.36,-punta*.24)),
                (1.047*x-.057*y+.056*y*onda,1.295*y+.28*lateral,punta)],
                [.023,.146,.183,.196,.199,.116,.002], [0,1,0,2,0][i%5])


def _banda(col, tono, lado):
    """Anillo oscuro y redondeado que reúne la raíz de la coleta."""
    puntos, caras = [], []
    n = 10
    for i in range(n):
        a = math.tau*i/n
        for j in range(4):
            b = math.tau*j/4
            r = .159+.049*math.cos(b)
            puntos.append((lado*1.058+.071*math.sin(b), .506+r*math.cos(a), .456+r*math.sin(a)))
            k, l = 4*i, 4*((i+1)%n)
            sig = (j+1)%4
            caras.append((k+j,l+j,l+sig,k+sig))
    datos = bpy.data.meshes.new("Banda")
    datos.from_pydata(puntos, [], caras)
    datos.materials.append(tono)
    banda = bpy.data.objects.new("Banda", datos)
    col.objects.link(banda)
    banda.select_set(True)


def _coletas(agregar, espalda):
    for s in (-1,1):
        # El pelo de la nuca sigue la curvatura de la cabeza hasta recogerse
        # en un punto detrás de la oreja. Los extremos quedan bajo el nudo.
        for i in range(5):
            z = -.563+.311*i

            def recogido(a, alto, ancho):
                profundidad = max(0,-alto)/(.46+.44*math.cos(a))
                polo = max(0,alto)/1.113
                r = math.sqrt(1-polo*polo) - .37*profundidad**2 + ancho
                return (s*math.sin(a)*1.015*r, math.cos(a)*1.133*r+.14*profundidad**2, alto)

            yield agregar(s*1.223, [
                recogido(.008,z,-.013), recogido(.243,z*.94+.044,.012),
                recogido(.692,z*.61+.171,.014), recogido(.982,z*.242+.317,.009),
                (1.021*s,.48,.44)], [.079,.187,.161,.107,.03], [0,1,0,2][i%4], horizontal=True)

        # Las raíces sobre la sien conectan con el casquete por delante.
        yield agregar(s*1.409, [
            (.08*s,.024,1.089),(.599*s,-.11,.975),(.882*s,-.097,.668),
            (1.012*s,.188,.458),(1.017*s,.47,.415)],
            [.026,.135,.167,.105,.043], 1)
        # Seis mechones alrededor de cada eje de caída, con puntas escalonadas.
        for j in range(6):
            a = math.tau*j/6
            x,y = math.sin(a),math.cos(a)
            final = min(-.42,1.125-espalda)+.17*math.cos(3*a)+.123*x
            yield agregar(s*a, [
                (.944*s,.467,.391), (1.078*s,.509+.078*y,.462+.081*x),
                ((1.335+.144*x)*s,.588+.147*y,.471+.168*x),
                ((1.49+.182*x)*s,.704+.199*y,.092+.173*x),
                ((1.583+.208*x)*s,.989+.214*y,.414*final),
                ((1.417+.186*x)*s,1.204+.183*y,.803*final),
                ((1.642+.204*x+.12*y)*s,1.016+.244*y,final)],
                [.069,.136,.177,.181,.179,.126,.004], [0,1,0,2,0,1][j])


def _sienes(agregar, estilo, espalda):
    for s in (-1,1):
        for j in (0,1):
            final = min(-.21,1.16-min(espalda,3.45)*(.91-.14*j) + s*.055)
            if estilo == 'bob':
                final -= .565
            if estilo == 'corto':
                final -= .37-.112*j
            if estilo == 'coletas':
                final = max(final, -1.61+.31*j)
            ancho = .942 if estilo == 'corto' else 1.087 if estilo == 'bob' else 1
            yield agregar(s*math.radians(114+j*12), [
                (.065*s,-.066-.054*j,1.113),
                (.545*s-.008,-.366-.084*j,.965),
                ((.979-.105*j)*s,-.411-.221*j,.519),
                ((1.039-.112*j)*s,-.418-.247*j,.058),
                ((1.062-.113*j)*s*ancho,-.367-.256*j,final*.65),
                ((.872-.102*j)*s,-.655-.154*j,final)],
                [.02,.169,.196,.164,.122,.003], j)


def _flequillo(agregar, estilo, flequillo):
    # La altura y la anchura varían por mechón para evitar una línea recta
    # sobre las cejas. La curvatura sigue la frente hasta las puntas.
    for i,(x,desvio,punta) in enumerate([
            (-.85,-.12,-.35),(-.68,-.19,-.135),(-.46,-.18,.045),(-.27,-.04,.105),
            (.04,.112,-.099),(.245,.25,.037),(.436,.27,.102),(.61,.235,.025),
            (.75,.16,-.15),(.86,.06,-.36)]):
        if estilo == 'bob':
            desvio *= .45
            punta = punta*.53-.097
        elif estilo == 'corto':
            desvio = .136+.081*math.sin(2.3*i)
            punta += .122*math.cos(4.1*i)-.079
        elif estilo == 'coletas':
            desvio *= 1.11
            punta -= .074
        z = 1.125-flequillo+punta
        corto = max(0,z+.05)
        capa = .047 if i%2 == 0 else -.023
        def frontal(k, curva, altura, saliente):
            u = x*k-desvio*curva
            y = -math.sqrt(max(.005,1-(u/1.012)**2))*(saliente+capa)
            if estilo == 'coletas' and abs(x) > .8:
                # La punta lateral baja hasta el pómulo. Darle holgura sin
                # separar la raíz del flequillo cuando el pelo está recogido.
                y -= .06 * max(0, 1 - 2.5*curva)
            if altura > .4:
                y *= math.sqrt(max(.15,1-((altura-.4)/.86)**2))
            return (u,y,altura)
        yield agregar(math.pi-x, [
            (-.056+.078*x,-.045-.061*abs(x),1.111),
            frontal(.49,.53,.985+.09*corto,.919), frontal(.84,.84,.655+.42*corto,1.055),
            frontal(.95,.64,.40+z*.24+.48*corto,1.12),
            frontal(1.,.23,.18+z*.75,1.105),
            frontal(1.,0,z,1.059)],
            [.023,.158,.206,.187,.085,.002], [0,1,0,2][i%4])


def _mechas(perfil, col, tonos, espalda, flequillo, estilo):
    def agregar(angulo, puntos, anchos, tono=0, horizontal=False):
        d = Vector((math.sin(angulo), math.cos(angulo), 0))
        return _mechon(perfil, col, puntos, anchos, d, tonos[tono], horizontal)

    if estilo == 'coletas':
        yield from _coletas(agregar, espalda)
    else:
        yield from _posterior(agregar, estilo, espalda)
    yield from _sienes(agregar, estilo, espalda)
    yield from _flequillo(agregar, estilo, flequillo)


def generate_base_hair(color=(.08,.045,.24,1), length_back=.32, length_bangs=.13,
                       cuerpo=None, frente=Vector((0,-1,0)), estilo='largo'):
    centro, radio, rig, cabeza = get_head_anchor(cuerpo)
    col = get_or_create_collection()
    if not (.12 <= length_back <= 1.0 and .04 <= length_bangs <= .25):
        raise ValueError("Largos de cabello fuera de rango")
    if estilo not in ('largo','bob','corto','coletas'):
        raise ValueError("Estilo de cabello desconocido")
    # Regenerar únicamente geometría propia. Nunca borrar las piezas del usuario.
    for o in list(col.objects):
        if o.get("doto_procedural"):
            bpy.data.objects.remove(o, do_unlink=True)
    tonos = [_material("Doto_Hair_" + n, color, f)
             for n,f in [('Mat',1), ('Luz',1.28), ('Medio',.78), ('Raíz',.49)]]
    perfil = create_bevel_profile()
    try:
        mechas = list(_mechas(perfil, col, tonos, length_back/radio, length_bangs/radio, estilo))
        bpy.ops.object.select_all(action='DESELECT')
        for o in mechas:
            o.select_set(True)
        bpy.context.view_layer.objects.active = mechas[0]
        if 'FINISHED' not in bpy.ops.object.convert(target='MESH'):
            raise RuntimeError("No se pudieron convertir las curvas a malla")
    finally:
        datos = perfil.data
        bpy.data.objects.remove(perfil, do_unlink=True)
        bpy.data.curves.remove(datos)
    if estilo == "coletas":
        for lado in (-1,1):
            _banda(col, tonos[3], lado)
    obj = _casquete(col, tonos, length_back/radio, length_bangs/radio, estilo)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    if 'FINISHED' not in bpy.ops.object.join():
        raise RuntimeError("No se pudieron unir los mechones")
    obj.name = obj.data.name = 'Doto_Hair_Base'
    obj['doto_procedural'] = True
    obj['doto_frente'] = tuple(frente)
    obj['doto_estilo'] = estilo
    giro = math.atan2(frente.x, -frente.y)
    obj.data.transform(Matrix.Translation(centro) @ Matrix.Rotation(giro, 4, 'Z')
                       @ Matrix.Scale(radio, 4))
    obj.data.polygons.foreach_set('use_smooth', bytearray([1])*len(obj.data.polygons))
    obj.data.update()
    tinta = bpy.data.materials.get('Doto_Outline')
    if tinta and tinta.name not in obj.data.materials:
        obj.data.materials.append(tinta)
    if rig and cabeza:
        grupo = obj.vertex_groups.new(name=cabeza)
        grupo.add(range(len(obj.data.vertices)), 1., 'REPLACE')
        obj.parent = rig
        obj.matrix_parent_inverse = rig.matrix_world.inverted()
        mod = obj.modifiers.new(name='Armature', type='ARMATURE')
        mod.object = rig
    bpy.context.view_layer.update()
    return obj


def preparar_cabello(cuerpo, piezas, frente, parametros):
    """Conserva peinados del autor y las piezas explícitas en el modo automático."""
    _, _, rig, cabeza = get_head_anchor(cuerpo)
    existentes = [o for categoria, objetos in piezas if categoria == 'cabello'
                  for o in objetos if o.type == 'MESH']
    for obj in cuerpo:
        if obj.type != 'MESH':
            continue
        if (obj.name.lower().startswith(('hair', 'cabello', 'doto_hair_'))
                or (obj.parent and obj.parent.name == 'Hairs')):
            existentes.append(obj)
    if existentes:
        if not parametros['automatico']:
            raise ValueError("El cuerpo ya lleva cabello. No se puede duplicar el peinado.")
        col = get_or_create_collection()
        for obj in existentes:
            if obj.name not in col.objects:
                col.objects.link(obj)
        return existentes[0], rig, cabeza

    def lineal(c):
        v = c / 255
        return v/12.92 if v <= .04045 else ((v+.055)/1.055)**2.4

    p = parametros['peinado']
    color = tuple(lineal(c) for c in p['color'])
    cabello = generate_base_hair(color, p['largo_trasero'], p['largo_flequillo'],
                                 cuerpo, frente, p.get('estilo', 'largo'))
    # VRoid deja un nodo vacío en los avatares exportados sin peinado.
    for o in list(cuerpo):
        if o.name == "Hairs" and o.type == 'EMPTY' and not o.children and not o.animation_data:
            cuerpo.remove(o)
            bpy.data.objects.remove(o, do_unlink=True)
    return cabello, rig, cabeza


if __name__ == "__main__":
    generate_base_hair()
