use crate::malla::{Anatomia, Malla};
use crate::memoria::Contenido;
use crate::personaje::{Acabado, CategoriaPieza, Peinado};
use std::ffi::OsStr;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{self, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use std::{env, fs, thread};

#[derive(Debug)]
pub struct Resultado {
    pub modelo: PathBuf,
    pub preview: PathBuf,
    pub anatomia: Anatomia,
}

#[derive(Debug)]
pub struct ResultadoEnsamblaje {
    pub modelo: PathBuf,
    pub glb: PathBuf,
    pub preview: PathBuf,
    pub anatomia: Anatomia,
    pub ids: Vec<u32>,
}

pub const VISTAS: [&str; 4] = [
    "frente.png",
    "espalda.png",
    "perfil_izquierdo.png",
    "superior_34.png",
];

impl ResultadoEnsamblaje {
    pub fn auditoria(&self) -> Option<PathBuf> {
        let ruta = self.glb.with_file_name("auditoria.json");
        ruta.is_file().then_some(ruta)
    }

    /// PNG de inspección disponibles junto al GLB, en el orden de VISTAS.
    pub fn vistas(&self) -> Vec<PathBuf> {
        VISTAS
            .iter()
            .map(|nombre| self.glb.with_file_name(nombre))
            .filter(|ruta| ruta.is_file())
            .collect()
    }

    /// Escena de inspección que conserva las colecciones de Blender.
    pub fn escena(&self) -> Option<PathBuf> {
        let ruta = self.glb.with_file_name("personaje.blend");
        ruta.is_file().then_some(ruta)
    }

    pub(crate) fn archivos(self) -> Vec<PathBuf> {
        let auditoria = self.auditoria();
        let escena = self.escena();
        let vistas = self.vistas();
        let mut archivos = vec![self.glb, self.modelo, self.preview];
        archivos.extend(auditoria);
        archivos.extend(escena);
        archivos.extend(vistas);
        archivos
    }
}

const INICIO: &str = r#"import bpy, os, sys
from mathutils import Vector

_base, _salida, _ancho = sys.argv[-3:]
if _base.lower().endswith(".obj"):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.obj_import(filepath=_base, use_split_objects=False, up_axis='Y')

def _mallas():
    return [o for o in bpy.context.view_layer.objects
            if o.type == 'MESH' and o.data.vertices and not o.hide_render]

def _caja():
    grafo = bpy.context.evaluated_depsgraph_get()
    objetos = [o.evaluated_get(grafo) for o in _mallas()]
    puntos = [o.matrix_world @ Vector(p) for o in objetos if o.data.vertices for p in o.bound_box]
    if not puntos:
        raise ValueError("No queda geometría para renderizar")
    return [(min(eje), max(eje)) for eje in zip(*puntos)]

if not _mallas():
    raise ValueError("La base no contiene mallas con vértices")
if bpy.context.mode != 'OBJECT':
    bpy.ops.object.mode_set(mode='OBJECT')
_cuerpo = max(_mallas(), key=lambda o: len(o.data.vertices))
bpy.context.view_layer.objects.active = _cuerpo
_inicial = _caja()
_limite = 10 * max((b - a) / 2 for a, b in _inicial)
_dx, _dy, _dz = (b - a for a, b in _inicial)
_eje_ancho = _ancho if _ancho in ('x', 'y') else ('y' if _dy > _dx else 'x')

def _comprobar():
    for (a, b), (c, d) in zip(_inicial, _caja()):
        medio = (a + b) / 2
        if not max(abs(c - medio), abs(d - medio)) <= _limite:
            raise ValueError("La malla excede diez veces la extensión inicial")

def _ejecutar(nombre):
    # Un accesorio creado por el bloque anterior puede haber cambiado el objeto activo.
    bpy.context.view_layer.objects.active = _cuerpo
    ruta = os.path.join(os.path.dirname(__file__), nombre)
    with open(ruta, encoding="utf-8-sig") as f:
        bloque = compile(f.read(), ruta, "exec")
    entorno = dict(__name__="__main__", __file__=ruta, bpy=bpy, _eje_ancho=_eje_ancho)
    exec(bloque, entorno)
    _comprobar()

def _perfil(objetivo):
    # El objetivo contiene ocho anchos divididos por la altura de referencia.
    obj = _cuerpo
    m = obj.matrix_world.copy()
    inv = m.inverted()
    eje = 0 if _eje_ancho == 'x' else 1
    puntos = [m @ v.co for v in obj.data.vertices]
    suelo = min(p.z for p in puntos)
    alto = max(p.z for p in puntos) - suelo
    centro = (min(p[eje] for p in puntos) + max(p[eje] for p in puntos)) / 2
    izq, der = [float("inf")] * 8, [float("-inf")] * 8
    for p in puntos:
        i = min(7, int(8 * (p.z - suelo) / alto))
        izq[i], der[i] = min(izq[i], p[eje]), max(der[i], p[eje])
    escalas = []
    for a, b, destino in zip(izq, der, objetivo):
        factor = destino * alto / (b - a) if b > a and destino > 0 else 1.0
        escalas.append(max(0.5, min(1.75, factor)))
    for v, p in zip(obj.data.vertices, puntos):
        t = max(0.0, min(7.0, 8 * (p.z - suelo) / alto - 0.5))
        i = int(t)
        factor = escalas[i] + (escalas[min(i+1, 7)] - escalas[i]) * (t - i)
        p[eje] = centro + (p[eje] - centro) * factor
        v.co = inv @ p
    obj.data.update()
    _comprobar()
"#;

const ESTUDIO: &str = r#"
def _estudio(escena, ruta, centro, frente, escala, distancia, pixeles, color='SINGLE', iluminacion=None):
    datos = bpy.data.cameras.new("Doto")
    datos.type = 'ORTHO'
    datos.ortho_scale = escala
    datos.clip_start, datos.clip_end = distancia * .001, distancia * 2
    cam = bpy.data.objects.new("Doto", datos)
    escena.collection.objects.link(cam)
    cam.location = centro + frente * distancia
    cam.rotation_euler = (-frente).to_track_quat('-Z', 'Y').to_euler()
    escena.camera = cam

    r = escena.render
    r.engine = 'BLENDER_WORKBENCH'
    r.resolution_x = r.resolution_y = pixeles
    r.resolution_percentage = 100
    r.image_settings.file_format = 'PNG'
    r.image_settings.color_mode = 'RGB'
    r.filepath = ruta
    escena.world = bpy.data.worlds.new("Fondo")
    escena.world.color = (.009, .015, .026) if color == 'OBJECT' else (.022, .035, .055)
    s = escena.display.shading
    s.background_type = 'WORLD'
    s.light, s.studio_light = 'STUDIO', 'studio.sl'
    s.color_type = color
    s.single_color = (.44, .59, .74)
    s.show_cavity, s.cavity_type = True, 'BOTH'
    s.show_object_outline = False
    if iluminacion and hasattr(escena, 'cycles'):
        iluminacion(escena)
    if 'FINISHED' not in bpy.ops.render.render(scene=escena.name, write_still=True):
        raise RuntimeError("No se pudo renderizar la vista previa")
"#;

const PREVIEW: &str = r#"
def renderizar_preview(ruta, eje_ancho):
    escena = bpy.data.scenes.new("Doto Preview")
    deps = bpy.context.evaluated_depsgraph_get()
    puntos = []
    for obj in bpy.context.view_layer.objects:
        if obj.type != 'MESH' or obj.hide_render:
            continue
        m = obj.evaluated_get(deps)
        if not m.data.vertices:
            continue
        copia = bpy.data.objects.new("Malla", bpy.data.meshes.new_from_object(m))
        escena.collection.objects.link(copia)
        copia.data.transform(m.matrix_world)
        puntos.extend(m.matrix_world @ Vector(p) for p in m.bound_box)
    if not puntos:
        raise ValueError("No hay mallas para la vista previa")

    minimo = Vector(map(min, zip(*puntos)))
    maximo = Vector(map(max, zip(*puntos)))
    d = maximo - minimo
    ancho = d.x if eje_ancho == 'x' else d.y
    if max(ancho, d.z) <= 0:
        raise ValueError("La malla no ocupa área en esta vista")
    frente = Vector((0, -1, 0) if eje_ancho == 'x' else (1, 0, 0))
    _estudio(escena, ruta, (minimo + maximo) / 2, frente, max(ancho, d.z)*1.12, 2*max(d), 512)

renderizar_preview(os.path.join(_salida, "preview.png"), _eje_ancho)
"#;

// Una unidad de escena corresponde a un píxel. Solo se transforman los objetos,
// sin duplicar mallas ni recorrer sus vértices en Python.
const CUADRICULA: &str = r#"
import bpy, sys, math
from mathutils import Vector, Matrix

salida, *rutas = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
escena = bpy.context.scene
escena.view_settings.view_transform = 'Standard'
escena.display.render_aa = '8'
panel = bpy.data.meshes.new("Fondo")
panel.from_pydata([(-127,0,-127), (127,0,-127), (127,0,127), (-127,0,127)], [], [(0,1,2,3)])
panel.update()

for i in range(16):
    x, z = 256 * (i % 4) - 384, 384 - 256 * (i // 4)
    fondo = bpy.data.objects.new("Fondo", panel)
    escena.collection.objects.link(fondo)
    fondo.location = (x, 150, z)
    if i >= len(rutas):
        fondo.color = (.019, .032, .052, 1)
        continue
    fondo.color = (.036, .056, .086, 1)
    ruta = rutas[i]
    anteriores = set(escena.objects)
    bpy.ops.wm.obj_import(filepath=ruta, use_split_objects=False, up_axis='Y')
    partes = [o for o in escena.objects if o not in anteriores and o.type == 'MESH' and o.data.polygons]
    if not partes:
        raise ValueError(f"Modelo {i+1} sin caras visibles: {ruta}")
    puntos = [o.matrix_world @ Vector(p) for o in partes for p in o.bound_box]
    minimo = Vector(map(min, zip(*puntos)))
    maximo = Vector(map(max, zip(*puntos)))
    d = maximo - minimo
    if not all(math.isfinite(t) for t in d) or d.z <= 0 or max(d.x, d.y) <= 0:
        raise ValueError(f"Dimensiones inválidas en el modelo {i+1}")
    # Girar -90 grados sitúa el frente +X en dirección a la cámara (-Y).
    giro = Matrix.Rotation(-math.pi/2 if d.y > d.x else 0, 4, 'Z')
    escala = min(180 / max(d.x, d.y), 224 / d.z)
    matriz = (Matrix.Translation((x, 0, z)) @ Matrix.Scale(escala, 4)
              @ giro @ Matrix.Translation(-(minimo + maximo) / 2))
    for obj in partes:
        obj.matrix_world = matriz @ obj.matrix_world
        obj.color = (.46, .61, .79, 1)

    texto = bpy.data.curves.new("Número", 'FONT')
    texto.body, texto.size, texto.offset = str(i+1), 21, .25
    etiqueta = bpy.data.objects.new("Número", texto)
    escena.collection.objects.link(etiqueta)
    etiqueta.location = (x-116, -150, z+101)
    etiqueta.rotation_euler.x = math.pi/2
    etiqueta.color = (1.35, 1.7, 2.25, 1)

_estudio(escena, salida, Vector((0,0,0)), Vector((0,-1,0)), 1024, 1024, 1024, 'OBJECT')
"#;

// Las proporciones de anclaje solo se usan para piezas fuera de posición o
// escala. Las que vienen ajustadas al maestro conservan sus matrices originales.
const ENSAMBLAJE: &str = r#"
import bpy, json, math, os, struct, sys
from mathutils import Vector, Matrix
from mathutils.kdtree import KDTree

salida, opciones, *pares = sys.argv[sys.argv.index("--") + 1:]
acabado = set(opciones.split(',')) if opciones != '-' else set()
bpy.ops.wm.read_factory_settings(use_empty=True)
escena = bpy.context.scene
maestro_vrm = False
sin_contorno = set()
formas_originales = {}
pieles_vrm = {}
categorias_ropa = {'ropa_superior', 'ropa_inferior', 'calzado'}
prendas_protegidas = set()
# Color sRGB, altura del centro, tamaño máximo y desplazamiento frontal relativos.
ficha = {
    'cuerpo_base':    ('ffbb88', .50, 1.00, 0),
    'ojos':           ('143743', .935, .066, .036),
    'cabello':        ('682f27', .960, .123, -.015),
    'ropa_superior':  ('1688a2', .725, .290, 0),
    'ropa_inferior':  ('23334a', .315, .545, 0),
    'calzado':        ('8c4227', .044, .245, .015),
    'accesorio':      ('f55632', .810, .165, .028),
    'esqueleto':      ('efdcb9', .500, 1.00, 0),
    'anatomia_extra': ('da826f', .530, .225, 0),
}

def verificar_glb(ruta):
    with open(ruta, 'rb') as f:
        marca, version, total, n, tipo = struct.unpack('<4sIII4s', f.read(20))
        if (marca, version, total, tipo) != (b'glTF', 2, os.fstat(f.fileno()).st_size, b'JSON') or n > total - 20:
            raise ValueError('Cabecera GLB inválida')
        documento = json.loads(f.read(n))
        pila = [documento]
    while pila:
        dato = pila.pop()
        if isinstance(dato, list):
            pila.extend(dato)
        elif isinstance(dato, dict):
            for clave, valor in dato.items():
                if clave.lower() == 'uri' and not (isinstance(valor, str) and valor.startswith('data:')):
                    raise ValueError('El GLB debe tener todos sus recursos integrados')
                if isinstance(valor, (dict, list)):
                    pila.append(valor)
    return documento

def material(categoria):
    def lineal(c):
        v = c / 255
        return v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4
    color = [lineal(c) for c in bytes.fromhex(ficha[categoria][0])] + [1]
    m = bpy.data.materials.new('Doto_' + categoria)
    m.diffuse_color = color
    m.roughness = .26 if categoria == 'ojos' else .62
    if not m.node_tree:
        m.use_nodes = True
    bsdf = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    bsdf.inputs['Base Color'].default_value = color
    bsdf.inputs['Roughness'].default_value = m.roughness
    return m

def importar(categoria, ruta):
    global maestro_vrm
    anteriores = set(escena.objects)
    glb = ruta.lower().endswith(('.glb', '.vrm'))
    es_vrm = False
    if glb:
        doc = verificar_glb(ruta)
        es_vrm = 'VRMC_vrm' in doc.get('extensions', {}) or 'VRM' in doc.get('extensions', {})
        if es_vrm:
            # Blender representa tanto MASK como OPAQUE mediante DITHERED.
            # La piel corporal de VRoid también se declara MASK.
            recortes = {m.get('name') for m in doc.get('materials', [])
                        if m.get('alphaMode') == 'BLEND' or
                        (m.get('alphaMode') == 'MASK' and '_body_' not in m.get('name', '').lower())}
        if categoria == 'cuerpo_base':
            maestro_vrm = es_vrm
        extra = {'disable_bone_shape': True} if acabado or es_vrm else {}
        estado = bpy.ops.import_scene.gltf(filepath=ruta, **extra)
    else:
        estado = bpy.ops.wm.obj_import(filepath=ruta, up_axis='Y')
    if 'FINISHED' not in estado:
        raise ValueError('Error al importar ' + categoria)
    nuevos = [o for o in escena.objects if o not in anteriores]
    mallas = [o for o in nuevos if o.type == 'MESH' and o.data.polygons]
    if not mallas and not (categoria == 'esqueleto' and any(o.type == 'ARMATURE' for o in nuevos)):
        raise ValueError('Pieza sin superficie ni esqueleto válido: ' + categoria)
    if categoria in categorias_ropa and ajuste.protegida(nuevos):
        prendas_protegidas.update(o.name for o in mallas)
        sin_contorno.update(prendas_protegidas)
        bpy.context.view_layer.update()
        return nuevos
    base = material(categoria)
    for obj in mallas:
        if es_vrm:
            # La cara de VRoid comparte topología con ojos, cejas y pestañas.
            # La copia invertida taparía los huecos de sus texturas de recorte.
            claves = obj.data.shape_keys
            if claves:
                formas_originales[obj.name] = [k.name for k in list(claves.key_blocks)[1:]]
            rig = obj.find_armature()
            if rig and obj.vertex_groups:
                pieles_vrm[obj.name] = {g.name for g in obj.vertex_groups if g.name in rig.data.bones}
            nombres = [obj.name, obj.data.name]
            if (any(n.split('.')[0].lower() in ('face','eyes','eyelashes') for n in nombres)
                    or any(m and (m.name in recortes or m.surface_render_method == 'BLENDED'
                                  or '_eye' in m.name.lower())
                           for m in obj.data.materials)):
                sin_contorno.add(obj.name)
        if not glb:
            obj.name = categoria
            obj.data.polygons.foreach_set('use_smooth', bytearray([1]) * len(obj.data.polygons))
        if not obj.data.materials:
            obj.data.materials.append(base)
        for slot in obj.material_slots:
            if not slot.material:
                slot.material = base
            # Mantén los materiales PBR del GLB y muestra su tono en Workbench.
            m = slot.material
            if glb and m.node_tree:
                for n in m.node_tree.nodes:
                    if n.type == 'BSDF_PRINCIPLED':
                        m.diffuse_color = n.inputs['Base Color'].default_value
                        break
    bpy.context.view_layer.update()
    return nuevos

def caja(objetos):
    puntos = [o.matrix_world @ Vector(p) for o in objetos if o.type == 'MESH'
              and o.data.polygons for p in o.bound_box]
    if not puntos:
        puntos = [o.matrix_world @ p for o in objetos if o.type == 'ARMATURE'
                  for b in o.data.bones for p in (b.head_local, b.tail_local)]
    if not puntos or not all(math.isfinite(v) for p in puntos for v in p):
        raise ValueError('Pieza vacía o no finita')
    a, b = Vector(map(min, zip(*puntos))), Vector(map(max, zip(*puntos)))
    if max(b - a) <= 0:
        raise ValueError('Pieza de tamaño nulo')
    return (a + b) / 2, b - a

def campo_deformacion():
    ruta = os.path.join(os.path.dirname(__file__), 'reposo.bin')
    if not os.path.isfile(ruta):
        return None
    with open(ruta, 'rb') as f:
        datos = f.read()
    arbol = KDTree(len(datos) // 24)
    for i, (x, y, z) in enumerate(struct.iter_unpack('<3f12x', datos)):
        arbol.insert((x, -z, y), i)
    arbol.balance()
    return arbol, datos

def seguir_cuerpo(objetos):
    # Las piezas animadas conservan su espacio de reposo y sus propios pesos.
    if campo is None or any(o.type == 'ARMATURE' or o.animation_data for o in objetos):
        return
    arbol, datos = campo
    for o in objetos:
        if o.type != 'MESH' or o.data.shape_keys or o.find_armature():
            continue
        if o.data.users > 1:
            o.data = o.data.copy()
        mundo = o.matrix_world
        inversa = mundo.inverted_safe().to_3x3()
        for v in o.data.vertices:
            movimiento = Vector((0, 0, 0))
            total = 0.0
            for _, i, distancia in arbol.find_n(mundo @ v.co, 4):
                dx, dy, dz = struct.unpack_from('<3f', datos, 24*i + 12)
                peso = 1 / max(distancia**2, 1e-12)
                movimiento += peso * Vector((dx, -dz, dy))
                total += peso
            v.co += inversa @ (movimiento / total)
        o.data.update()
    bpy.context.view_layer.update()

def anclar(categoria, objetos):
    c, dim = caja(objetos)
    _, altura, tamano, profundidad = ficha[categoria]
    h = dimensiones.z
    proporcion = max(dim) / (tamano * h)
    nivel = (c.z - centro.z) / h + .5
    tolerancia = .5 if categoria in ('accesorio', 'anatomia_extra') else .15
    alineada = (abs(nivel - altura) <= tolerancia and
                (c - centro).xy.length < max(dimensiones.x, dimensiones.y) * .65 and
                nivel - dim.z/(2*h) >= -.04)
    if alineada and .25 <= proporcion <= 2.5:
        seguir_cuerpo(objetos)
        return
    escala = 1 if .80 <= proporcion <= 1.2 else 1 / proporcion
    destino = centro + frente * (profundidad * h)
    destino.z += (altura - .5) * h
    if categoria == 'calzado':
        destino.z = centro.z - (h - dim.z * escala)/2
    local_y = dim.y > dim.x if categoria in ('ojos','ropa_superior','ropa_inferior','esqueleto') else False
    giro = Matrix.Rotation((int(ancho_y) - int(local_y)) * math.pi/2, 4, 'Z')
    ajuste = (Matrix.Translation(destino) @ giro @ Matrix.Scale(escala, 4)
              @ Matrix.Translation(-c))
    # Un nodo padre mantiene intactas las jerarquías, los huesos y la animación.
    ancla = bpy.data.objects.new('Ancla_' + categoria, None)
    escena.collection.objects.link(ancla)
    for o in objetos:
        if not o.parent:
            o.parent = ancla
    ancla.matrix_world = ajuste
    bpy.context.view_layer.update()

def superficies(objetos):
    return [o for o in objetos if o.type == 'MESH' and o.data.polygons]

def independiente(o):
    if o.data.users > 1:
        o.data = o.data.copy()

def aplicar(o, mod):
    # Los modificadores geométricos se hornean antes de la deformación animada.
    o.modifiers.move(o.modifiers.find(mod.name), 0)
    with bpy.context.temp_override(object=o, active_object=o, selected_objects=[o],
                                   selected_editable_objects=[o]):
        if 'FINISHED' not in bpy.ops.object.modifier_apply(modifier=mod.name):
            raise RuntimeError('No se pudo aplicar el acabado en ' + o.name)

def rig_de(o):
    rig = o.find_armature()
    padre = o.parent
    while not rig and padre:
        if padre.type == 'ARMATURE':
            rig = padre
        padre = padre.parent
    return rig

def transferir_pesos():
    fuentes = [o for o in superficies(cuerpo) if o.vertex_groups and rig_de(o)]
    if not fuentes:
        return
    origen = max(fuentes, key=lambda o: caja([o])[1].z)
    rig = rig_de(origen)
    for categoria, objetos in piezas:
        if categoria == 'esqueleto' or any(o.type == 'ARMATURE' or o.animation_data for o in objetos):
            continue
        for o in superficies(objetos):
            if (o.name in prendas_protegidas or rig_de(o) or o.data.animation_data
                    or (o.data.shape_keys and o.data.shape_keys.animation_data)):
                continue
            independiente(o)
            for g in origen.vertex_groups:
                if o.vertex_groups.get(g.name) is None:
                    o.vertex_groups.new(name=g.name)
            mod = o.modifiers.new('Pesos del cuerpo', 'DATA_TRANSFER')
            mod.object = origen
            mod.use_object_transform = True
            mod.use_vert_data = True
            mod.data_types_verts = {'VGROUP_WEIGHTS'}
            mod.layers_vgroup_select_src = 'ALL'
            mod.layers_vgroup_select_dst = 'NAME'
            mod.vert_mapping = 'POLYINTERP_NEAREST'
            aplicar(o, mod)
            if categoria == 'ropa_superior':
                # Cerca del mentón la superficie más próxima puede ser la cabeza.
                # El cuello de la chaqueta debe moverse con el pecho.
                cabeza = o.vertex_groups.get(ajuste.hueso(rig, 'Head') or '')
                pecho = next((g for clave in ('UpperChest', 'Chest', 'Spine')
                              if (g := o.vertex_groups.get(ajuste.hueso(rig, clave) or ''))), None)
                if cabeza and pecho:
                    for v in o.data.vertices:
                        peso = next((g.weight for g in v.groups if g.group == cabeza.index), 0)
                        if peso > 0:
                            pecho.add([v.index], peso, 'ADD')
                            cabeza.remove([v.index])
            # glTF necesita que la pieza esté en la jerarquía del esqueleto.
            mundo = o.matrix_world.copy()
            o.parent = rig
            o.matrix_parent_inverse = rig.matrix_world.inverted_safe()
            o.matrix_world = mundo
            arm = o.modifiers.new('Esqueleto del cuerpo', 'ARMATURE')
            arm.object = rig
            arm.use_vertex_groups = True
            vinculadas.append(o)
    bpy.context.view_layer.update()

def normales_cabeza():
    h = dimensiones.z
    suelo = centro.z - h/2
    posicion = centro.copy()
    posicion.z = suelo + .912*h
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=.078*h,
                                         location=posicion, enter_editmode=False)
    esfera = bpy.context.object
    datos = esfera.data
    datos.polygons.foreach_set('use_smooth', bytearray([1]) * len(datos.polygons))
    datos.update()
    bpy.context.view_layer.update()
    try:
        for o in superficies(cuerpo):
            independiente(o)
            grupos = {g.name.lower().split(':')[-1]:g for g in o.vertex_groups}
            mascara = next((grupos[n] for n in ('j_bip_c_head','head','cabeza','face','rostro','def-head')
                            if n in grupos), None)
            temporal = mascara is None
            if temporal:
                mundo = o.matrix_world
                indices = [v.index for v in o.data.vertices if (mundo @ v.co).z > suelo + .85*h]
                if not indices:
                    continue
                mascara = o.vertex_groups.new(name='Doto_CaraTemporal')
                mascara.add(indices, 1.0, 'REPLACE')
            mod = o.modifiers.new('Normales de cabeza', 'DATA_TRANSFER')
            mod.object = esfera
            mod.use_object_transform = True
            nombre_mascara = mascara.name
            mod.vertex_group = nombre_mascara
            mod.use_loop_data = True
            mod.data_types_loops = {'CUSTOM_NORMAL'}
            mod.loop_mapping = 'NEAREST_POLYNOR'
            aplicar(o, mod)
            if temporal:
                # Aplicar un modificador puede reemplazar los grupos del objeto.
                o.vertex_groups.remove(o.vertex_groups[nombre_mascara])
            if not o.data.has_custom_normals:
                raise RuntimeError('Blender no creó las normales de cabeza')
    finally:
        bpy.data.objects.remove(esfera, do_unlink=True)
        bpy.data.meshes.remove(datos)

def material_contorno():
    m = bpy.data.materials.new('Doto_Outline')
    m.use_backface_culling = True
    if not m.node_tree:
        m.use_nodes = True
    m.diffuse_color = (.012, .007, .023, 1)
    bsdf = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    bsdf.inputs['Base Color'].default_value = m.diffuse_color
    bsdf.inputs['Roughness'].default_value = 1
    bsdf.inputs['Specular IOR Level'].default_value = 0
    return m

def capa(o, grosor, indice):
    mod = o.modifiers.new('Silueta invertida', 'SOLIDIFY')
    mod.thickness = grosor
    mod.offset = 1.0
    mod.use_flip_normals = True
    mod.use_rim = False
    mod.material_offset = indice
    aplicar(o, mod)

def contorno(o, tinta):
    independiente(o)
    o.data.materials.append(tinta)
    indice = len(o.data.materials) - 1
    # Compensa la escala del nodo que ancla la pieza a la escena.
    escala = max(abs(o.matrix_world.to_scale()[i]) for i in range(3))
    factor = .00058 if o.get('doto_procedural') else .0022
    grosor = factor * dimensiones.z / max(escala, 1e-8)
    if o.data.shape_keys:
        # Blender no aplica un modificador de topología con claves de forma.
        # Separa la cáscara, copia los pesos y prolonga cada desplazamiento facial.
        capa_animada(o, grosor, indice)
    else:
        capa(o, grosor, indice)

def capa_animada(o, grosor, indice):
    import bmesh
    casco = o.copy()
    casco.data = o.data.copy()
    escena.collection.objects.link(casco)
    casco.shape_key_clear()
    casco.modifiers.clear()
    capa(casco, grosor, indice)
    bm = bmesh.new()
    try:
        # Conservar los identificadores internos de las claves y su animación.
        bm.from_mesh(o.data)
        bmesh.ops.delete(bm, geom=list(bm.verts), context='VERTS')
        bm.from_mesh(casco.data)
        n = len(o.data.vertices)
        if len(bm.verts) != 2*n:
            raise RuntimeError('Contorno de morph incompatible en ' + o.name)
        bm.verts.ensure_lookup_table()
        for clave in o.data.shape_keys.key_blocks:
            destino = bm.verts.layers.shape[clave.name]
            for i, v in enumerate(clave.data):
                destino_exterior = bm.verts[i+n]
                bm.verts[i][destino] = v.co
                destino_exterior[destino] = v.co + (destino_exterior.co - bm.verts[i].co)
        bm.to_mesh(o.data)
        o.data.update()
    finally:
        bm.free()
        copia = casco.data
        bpy.data.objects.remove(casco, do_unlink=True)
        bpy.data.meshes.remove(copia)

def tinta_para_preview(m):
    # Cycles no aplica el descarte de caras del rasterizador. Solo en el render
    # de revisión se hacen transparentes los dorsos y los rayos secundarios.
    nodos, enlaces = m.node_tree.nodes, m.node_tree.links
    salida = next(n for n in nodos if n.type == 'OUTPUT_MATERIAL')
    geometria = nodos.new('ShaderNodeNewGeometry')
    rayos = nodos.new('ShaderNodeLightPath')
    visible = nodos.new('ShaderNodeMath')
    visible.operation = 'SUBTRACT'
    visible.use_clamp = True
    enlaces.new(rayos.outputs['Is Camera Ray'], visible.inputs[0])
    enlaces.new(geometria.outputs['Backfacing'], visible.inputs[1])
    tinta = nodos.new('ShaderNodeEmission')
    tinta.inputs[0].default_value = m.diffuse_color
    transparente = nodos.new('ShaderNodeBsdfTransparent')
    mezcla = nodos.new('ShaderNodeMixShader')
    enlaces.new(visible.outputs[0], mezcla.inputs[0])
    enlaces.new(transparente.outputs[0], mezcla.inputs[1])
    enlaces.new(tinta.outputs[0], mezcla.inputs[2])
    enlaces.new(mezcla.outputs[0], salida.inputs[0])


cuerpo = importar('cuerpo_base', pares[0])
directorio = os.path.dirname(__file__)
sys.path.insert(0, directorio)
if categorias_ropa.intersection(pares[1::2]):
    import doto_outfit_fit as ajuste
config = os.path.join(directorio, 'peinado.json')
auditar = os.path.isfile(config)
if maestro_vrm and not auditar:
    raise RuntimeError('Falta la configuración de auditoría para el VRM')
if auditar:
    from doto_hair_gen import preparar_cabello
    from doto_audit import run_audit
    from doto_vistas import renderizar_vistas
    with open(config, encoding='utf-8') as f:
        parametros = json.load(f)
    acabado.add('pesos')
campo = campo_deformacion()
centro, dimensiones = caja(cuerpo)
if dimensiones.z <= 0 or max(dimensiones.x, dimensiones.y) <= 0:
    raise ValueError('El cuerpo maestro debe tener altura y ancho positivos')
ancho_y = dimensiones.y > dimensiones.x
frente = Vector((1,0,0) if ancho_y else (0,-1,0))
piezas, vinculadas = [], []
for categoria, ruta in zip(pares[1::2], pares[2::2]):
    objetos = importar(categoria, ruta)
    if categoria in categorias_ropa and ajuste.protegida(objetos):
        piezas.append((categoria, objetos))
        continue
    if categoria in categorias_ropa and ajuste.ajustar_prenda(categoria, objetos, ruta, cuerpo, maestro_vrm):
        acabado.add('pesos')
    else:
        anclar(categoria, objetos)
    piezas.append((categoria, objetos))

if auditar:
    prendas = [o.name for cat, objetos in piezas
               if cat in categorias_ropa for o in superficies(objetos)]
    pelo, rig_maestro, hueso_cabeza = preparar_cabello(cuerpo, piezas, frente, parametros)
if 'pesos' in acabado:
    transferir_pesos()
if 'normales' in acabado:
    normales_cabeza()
if 'outline' in acabado:
    tinta = material_contorno()
    for o in superficies(escena.objects):
        if o.name not in sin_contorno:
            contorno(o, tinta)
    bpy.context.view_layer.update()

def archivo(nombre):
    return os.path.join(salida, nombre)

def verificar_acabado(ruta):
    doc = verificar_glb(ruta)
    trazos = set()
    if 'outline' in acabado:
        trazos = {i for i, m in enumerate(doc.get('materials', []))
                  if m.get('name') == tinta.name and not m.get('doubleSided', False)}
        if not trazos and any(o.name not in sin_contorno for o in superficies(escena.objects)):
            raise ValueError('Falta el material de contorno con descarte de caras')
    pendientes = {o.name for o in vinculadas} | set(pieles_vrm)
    expresiones = set(formas_originales)
    for nodo in doc['nodes']:
        if 'mesh' not in nodo:
            continue
        nombre = nodo.get('name', '')
        superficies_glb = [p for p in doc['meshes'][nodo['mesh']]['primitives']
                           if p.get('mode', 4) == 4]
        if not superficies_glb:
            continue
        if nombre in formas_originales:
            esperadas = formas_originales[nombre]
            mesh = doc['meshes'][nodo['mesh']]
            if (mesh.get('extras', {}).get('targetNames', []) != esperadas
                    or any(len(p.get('targets', [])) != len(esperadas) for p in superficies_glb)):
                raise ValueError('No se conservaron las expresiones de ' + nombre)
            expresiones.discard(nombre)
        if trazos:
            capas = {p.get('material') in trazos for p in superficies_glb}
            if capas != ({False} if nombre in sin_contorno else {True, False}):
                raise ValueError('Contorno incompleto en ' + nombre)
        for p in superficies_glb:
            atributos = p['attributes']
            if 'NORMAL' not in atributos:
                raise ValueError('Faltan normales en ' + nombre)
            if nombre in pendientes and ('skin' not in nodo or
                    not {'JOINTS_0', 'WEIGHTS_0'} <= atributos.keys()):
                raise ValueError('No se exportaron los pesos de ' + nombre)
        if nombre in pieles_vrm:
            indices = doc['skins'][nodo['skin']]['joints']
            huesos = {doc['nodes'][i].get('name') for i in indices}
            if not pieles_vrm[nombre] <= huesos:
                raise ValueError('Faltan huesos del VRM en ' + nombre)
        pendientes.discard(nombre)
    if expresiones:
        raise ValueError('Faltan mallas con expresiones: ' + ', '.join(sorted(expresiones)))
    if pendientes:
        raise ValueError('Faltan piezas articuladas en el GLB: ' + ', '.join(sorted(pendientes)))

if auditar:
    run_audit(prendas=prendas, cabeza=hueso_cabeza, rig=rig_maestro, preliminar=True)

if 'FINISHED' not in bpy.ops.wm.obj_export(filepath=archivo('personaje.obj'), up_axis='Y',
        export_materials=False, check_existing=False):
    raise RuntimeError('Error al exportar OBJ')
opciones_glb = dict(export_normals=True, export_skins=True, export_apply=False,
                    export_all_influences=True, export_materials='EXPORT') if acabado else {}
if 'FINISHED' not in bpy.ops.export_scene.gltf(filepath=archivo('personaje.glb'),
        export_format='GLB', export_yup=True, export_cameras=False, export_lights=False,
        check_existing=False, **opciones_glb):
    raise RuntimeError('Error al exportar GLB')
if acabado:
    verificar_acabado(archivo('personaje.glb'))
if auditar:
    # glTF conserva mallas y skin, pero no las colecciones del editor.
    if 'FINISHED' not in bpy.ops.wm.save_as_mainfile(filepath=archivo('personaje.blend'),
            copy=True, compress=True, check_existing=False, relative_remap=False):
        raise RuntimeError('No se pudo guardar la escena de inspección')
if 'outline' in acabado:
    tinta_para_preview(tinta)

def iluminar(escena):
    # Iluminación en unidades de altura; se mantiene estable en cuerpos escalados.
    unidad = dimensiones.z / 1.8
    derecha = Vector((-frente.y, frente.x, 0))
    arriba = Vector((0, 0, 1))
    for o in escena.objects:
        if o.type == 'LIGHT':
            o.hide_render = True
    for (x, y, z), potencia, color in [
        ((-2, 3, 3.1), 360, (1, .82, .63)),
        ((2, 2, 1.1), 113, (.75, .91, 1)),
        ((2, -1.6, 2.1), 320, (1, .82, .69))
    ]:
        datos = bpy.data.lights.new("Estudio", 'AREA')
        datos.energy, datos.size, datos.color = potencia * unidad**2, 2.5 * unidad, color
        foco = bpy.data.objects.new("Estudio", datos)
        escena.collection.objects.link(foco)
        foco.location = centro + unidad * (x*derecha + y*frente + z*arriba)
        foco.rotation_euler = (centro + .3*unidad*arriba - foco.location).to_track_quat('-Z', 'Y').to_euler()
    mundo = escena.world
    if not mundo.node_tree:
        mundo.use_nodes = True
    fondo = next(n for n in mundo.node_tree.nodes if n.type == 'BACKGROUND')
    fondo.inputs['Color'].default_value = (.51, .63, .84, 1)
    fondo.inputs['Strength'].default_value = .62
    escena.view_settings.view_transform = 'AgX'
    escena.view_settings.look = 'AgX - Medium High Contrast'
    escena.render.engine = 'CYCLES'
    escena.cycles.samples = 96 if maestro_vrm else 8
    if 'outline' in acabado:
        escena.cycles.transparent_max_bounces = 32
    escena.cycles.use_denoising = True
    if maestro_vrm:
        # Los materiales unlit de VRoid ya contienen sus colores de pantalla.
        escena.view_settings.look = 'None'
        escena.view_settings.view_transform = 'Standard'
        escena.cycles.use_denoising = False
        escena.cycles.adaptive_threshold = .02
        escena.cycles.filter_width = 1.0
        fondo.inputs['Color'].default_value = (.38, .52, .68, 1)

centro_final, d = caja(escena.objects)
vista = (frente + Vector((0,.16,.105) if ancho_y else (.16,0,.105))).normalized()
if maestro_vrm:
    vista = (frente + Vector((.045,0,.03))).normalized()
escala = max(d.z, d.y if ancho_y else d.x) * 1.09
_estudio(escena, archivo('preview.png'), centro_final, vista, escala, 2*max(d), 512, 'MATERIAL', iluminar)
if auditar:
    renderizar_vistas(escena, salida, pelo, frente)
    # Reimportar borra la escena temporal. Debe ser el último paso de Blender.
    run_audit(glb=archivo('personaje.glb'), prendas=prendas, cabeza=hueso_cabeza,
              rig=rig_maestro, salida=archivo('auditoria.json'))
"#;

// Directorio único. Si Blender falla, se descartan también los resultados parciales.
struct Temporal(PathBuf);

impl Temporal {
    fn crear(padre: &Path) -> io::Result<Self> {
        let tiempo = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(io::Error::other)?;
        let ruta = padre.join(format!(
            "doto-{}-{}.tmp",
            tiempo.as_nanos(),
            std::process::id()
        ));
        fs::create_dir(&ruta)?;
        Ok(Self(ruta))
    }
}

impl Drop for Temporal {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(crate) fn en_temporal(probar: impl FnOnce(&Path) -> io::Result<()>) -> io::Result<()> {
    let carpeta = Temporal::crear(&env::temp_dir())?;
    probar(&carpeta.0)
}

fn lanzar(
    trabajo: &Path,
    blend: Option<&Path>,
    argumentos: impl IntoIterator<Item = impl AsRef<OsStr>>,
) -> io::Result<()> {
    let log = trabajo.join("blender.log");
    let archivo = fs::File::create(&log)?;
    let mut cmd = Command::new(env::var_os("DOTO_BLENDER").unwrap_or_else(|| "blender".into()));
    // Blender y sus complementos no necesitan credenciales de los proveedores.
    cmd.env_remove("GEMINI_API_KEY")
        .env_remove("OPENAI_API_KEY")
        .env_remove("DOTO_LOCAL_URL");
    cmd.args(["--background", "--factory-startup", "--disable-autoexec"]);
    if let Some(base) = blend {
        cmd.arg(base);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    let mut proceso = cmd
        .args(["--python-exit-code", "1", "--python"])
        .arg(trabajo.join("crear.py"))
        .arg("--")
        .args(argumentos)
        .stdin(Stdio::null())
        .stdout(archivo.try_clone()?)
        .stderr(archivo)
        .spawn()
        .map_err(|e| {
            if e.kind() == io::ErrorKind::NotFound {
                io::Error::new(
                    e.kind(),
                    "No se encontró Blender. Revisa PATH o DOTO_BLENDER",
                )
            } else {
                e
            }
        })?;
    let inicio = Instant::now();
    let estado = loop {
        if let Some(estado) = proceso.try_wait()? {
            break estado;
        }
        if inicio.elapsed() > Duration::from_secs(180) {
            let _ = proceso.kill();
            let _ = proceso.wait();
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "Blender superó los 180 segundos",
            ));
        }
        thread::sleep(Duration::from_millis(40));
    };
    if !estado.success() {
        let mut archivo = fs::File::open(log)?;
        archivo.seek(SeekFrom::Start(
            archivo.metadata()?.len().saturating_sub(4096),
        ))?;
        let mut datos = Vec::new();
        archivo.read_to_end(&mut datos)?;
        return Err(io::Error::other(format!(
            "Blender ({estado}):\n{}",
            String::from_utf8_lossy(&datos)
        )));
    }
    Ok(())
}

fn validar_obj(obj: &Path) -> io::Result<Anatomia> {
    if !obj.is_file() {
        return Err(io::Error::other("Blender no exportó el OBJ"));
    }
    let a = Malla::analizar_archivo(obj)?;
    if a.min.iter().chain(&a.max).any(|x| x.abs() > 1e6) {
        return Err(io::Error::other("Coordenada fuera de ±1 000 000"));
    }
    Ok(a)
}

fn validar_png(ruta: &Path, lado: u32) -> io::Result<()> {
    let mut f = fs::File::open(ruta)?;
    let mut inicio = [0; 24];
    f.read_exact(&mut inicio)?;
    let mut fin = [0; 12];
    f.seek(SeekFrom::End(-12))?;
    f.read_exact(&mut fin)?;
    if &inicio[..16] != b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"
        || inicio[16..20] != lado.to_be_bytes()
        || inicio[20..24] != lado.to_be_bytes()
        || &fin != b"\0\0\0\0IEND\xaeB\x60\x82"
    {
        return Err(io::Error::other(format!(
            "Se esperaba un PNG de {lado} × {lado} completo"
        )));
    }
    Ok(())
}

fn procesar(
    base: &Path,
    dir: &Path,
    bloques: &[&Contenido],
    preview: bool,
) -> io::Result<Anatomia> {
    let base = path::absolute(base)?;
    let formato = base.extension().unwrap_or_default().to_ascii_lowercase();
    if !base.is_file() || (formato != "obj" && formato != "blend") {
        return Err(io::Error::other(format!(
            "Base .obj o .blend inválida: {}",
            base.display()
        )));
    }
    let eje = if formato == "obj" {
        Some(Malla::analizar_archivo(&base)?.eje_ancho.blender())
    } else {
        None
    };
    let trabajo = dir.join("scripts");
    fs::create_dir(&trabajo)?;
    let mut archivo = fs::File::create(trabajo.join("crear.py"))?;
    writeln!(archivo, "{INICIO}")?;
    for (i, bloque) in bloques.iter().enumerate() {
        match bloque {
            Contenido::ScriptBpy(codigo) => {
                let nombre = format!("bloque_{i}.py");
                fs::write(trabajo.join(&nombre), codigo)?;
                writeln!(archivo, "_ejecutar('{nombre}')")?;
            }
            Contenido::PerfilAnatomico(a) => {
                let altura = a.max[1] - a.min[1];
                let proporciones = a.perfil.map(|x| x / altura);
                writeln!(archivo, "_perfil({proporciones:?})")?;
            }
            Contenido::DeltaMalla(_) => {
                return Err(io::Error::other(
                    "El delta de malla debe aplicarse en Rust antes de invocar Blender",
                ));
            }
            Contenido::Expresion(_) | Contenido::PiezaModular { .. } | Contenido::Receta { .. } => {
                return Err(io::Error::other(
                    "Las expresiones, piezas y recetas se usan con ensamblar",
                ));
            }
        }
    }
    writeln!(
        archivo,
        r#"bpy.ops.wm.obj_export(filepath=os.path.join(_salida, "modelo.obj"), up_axis='Y', export_materials=False, check_existing=False)"#
    )?;
    if preview {
        writeln!(archivo, "{ESTUDIO}{PREVIEW}")?;
    }
    drop(archivo);
    let blend = eje.is_none().then_some(base.as_path());
    let ancho = eje.map_or_else(|| "auto".into(), |e| e.to_string());
    lanzar(
        &trabajo,
        blend,
        [base.as_os_str(), dir.as_os_str(), OsStr::new(&ancho)],
    )?;
    let anatomia = validar_obj(&dir.join("modelo.obj"))?;
    if preview {
        validar_png(&dir.join("preview.png"), 512)?;
    }
    fs::remove_dir_all(trabajo)?;
    Ok(anatomia)
}

/// Prueba código de confianza sobre una copia en memoria, sin publicar archivos.
pub fn validar_script(base: impl AsRef<Path>, codigo_bpy: &str) -> io::Result<Anatomia> {
    if codigo_bpy.trim().is_empty() {
        return Err(io::Error::other("El script está vacío"));
    }
    let temporal = Temporal::crear(&env::temp_dir())?;
    let bloque = Contenido::ScriptBpy(codigo_bpy.to_owned());
    procesar(base.as_ref(), &temporal.0, &[&bloque], false)
}

/// Publica el directorio completo solo después de validar la malla y el PNG.
pub fn ejecutar(base: &Path, carpeta: &Path, bloques: &[&Contenido]) -> io::Result<Resultado> {
    if bloques.is_empty() {
        return Err(io::Error::other("No hay bloques para crear"));
    }
    publicar(base, carpeta, bloques)
}

/// La malla ya contiene los deltas. No necesita un procedimiento adicional.
pub(crate) fn ejecutar_sobre_malla(
    base: &Malla,
    carpeta: &Path,
    bloques: &[&Contenido],
) -> io::Result<Resultado> {
    let temporal = Temporal::crear(&env::temp_dir())?;
    let ruta = temporal.0.join("base.obj");
    base.escribir_obj(&ruta)?;
    publicar(&ruta, carpeta, bloques)
}

fn publicar(base: &Path, carpeta: &Path, bloques: &[&Contenido]) -> io::Result<Resultado> {
    let carpeta = path::absolute(carpeta)?;
    fs::create_dir_all(&carpeta)?;
    let temporal = Temporal::crear(&carpeta)?;
    let anatomia = procesar(base, &temporal.0, bloques, true)?;
    let destino = temporal.0.with_extension("");
    fs::rename(&temporal.0, &destino)?;
    Ok(Resultado {
        modelo: destino.join("modelo.obj"),
        preview: destino.join("preview.png"),
        anatomia,
    })
}

/// Una escena y un render de 1024 × 1024. Los números siguen el orden de entrada
/// por filas, de izquierda a derecha, y las celdas sobrantes quedan libres.
pub fn renderizar_cuadricula(modelos: &[PathBuf], salida_png: &Path) -> io::Result<()> {
    if !(1..=16).contains(&modelos.len()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Se necesitan entre 1 y 16 modelos OBJ",
        ));
    }
    let salida = path::absolute(salida_png)?;
    if !salida
        .extension()
        .unwrap_or_default()
        .eq_ignore_ascii_case("png")
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "La salida debe tener extensión .png",
        ));
    }
    let mut rutas = Vec::with_capacity(modelos.len());
    for modelo in modelos {
        if !modelo.is_file()
            || !modelo
                .extension()
                .unwrap_or_default()
                .eq_ignore_ascii_case("obj")
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Modelo OBJ inválido: {}", modelo.display()),
            ));
        }
        rutas.push(path::absolute(modelo)?);
    }
    let padre = salida
        .parent()
        .ok_or_else(|| io::Error::other("Ruta de salida inválida"))?;
    fs::create_dir_all(padre)?;
    let temporal = Temporal::crear(padre)?;
    let png = temporal.0.join("cuadricula.png");
    fs::write(
        temporal.0.join("crear.py"),
        format!("{ESTUDIO}{CUADRICULA}"),
    )?;
    lanzar(&temporal.0, None, std::iter::once(&png).chain(&rutas))?;
    validar_png(&png, 1024)?;
    fs::rename(png, salida)
}

// El importador OBJ nunca recibe mtllib, maplib ni otros recursos por referencia.
fn copiar_geometria(origen: &Path, destino: &Path) -> io::Result<()> {
    let mut entrada = BufReader::new(fs::File::open(origen)?);
    let mut salida = BufWriter::new(fs::File::create(destino)?);
    let mut linea = Vec::new();
    while entrada.read_until(b'\n', &mut linea)? != 0 {
        let datos = linea
            .strip_prefix(b"\xef\xbb\xbf")
            .unwrap_or(&linea)
            .trim_ascii_start();
        let clave = datos
            .split(u8::is_ascii_whitespace)
            .next()
            .unwrap_or_default();
        if matches!(clave, b"v" | b"vt" | b"vn" | b"f" | b"s" | b"o" | b"g")
            && !datos.trim_ascii_end().contains(&b'\r')
        {
            salida.write_all(datos)?;
        }
        linea.clear();
    }
    salida.flush()
}

fn validar_glb(ruta: &Path) -> io::Result<()> {
    let mut f = fs::File::open(ruta)?;
    let tamano = f.metadata()?.len();
    let mut cabecera = [0; 20];
    f.read_exact(&mut cabecera)?;
    let json = u64::from(u32::from_le_bytes(cabecera[12..16].try_into().unwrap()));
    if &cabecera[..8] != b"glTF\x02\0\0\0"
        || tamano != u64::from(u32::from_le_bytes(cabecera[8..12].try_into().unwrap()))
        || &cabecera[16..] != b"JSON"
        || json == 0
        || json % 4 != 0
        || 28 + json >= tamano
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Cabecera GLB 2.0 inválida",
        ));
    }
    f.seek(SeekFrom::Start(20 + json))?;
    let mut cabecera_bin = [0; 8];
    f.read_exact(&mut cabecera_bin)?;
    let bin = u64::from(u32::from_le_bytes(cabecera_bin[..4].try_into().unwrap()));
    if &cabecera_bin[4..] != b"BIN\0" || bin % 4 != 0 || 28 + json + bin != tamano {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Bloque binario GLB incompleto",
        ));
    }
    Ok(())
}

/// Ensambla el cuerpo y sus piezas en un único proceso. Un CuerpoBase explícito
/// sustituye a la geometría en memoria, por ejemplo para conservar el rig de un GLB.
/// Las rutas de las piezas deben proceder de la colección validada por Cerebro.
pub fn ensamblar_personaje(
    cuerpo_deformado: &Malla,
    piezas: &[(CategoriaPieza, PathBuf)],
    carpeta_salida: &Path,
) -> io::Result<ResultadoEnsamblaje> {
    ensamblar_ajustado(
        cuerpo_deformado,
        piezas,
        carpeta_salida,
        None,
        Acabado::default(),
        None,
    )
}

// Almacena posición de reposo y desplazamiento juntos para que la importación
// de OBJ en Blender no tenga que preservar la numeración de los vértices.
fn escribir_campo(mut salida: impl Write, reposo: &Malla, cuerpo: &Malla) -> io::Result<()> {
    if reposo.vertices.is_empty() || !reposo.misma_topologia(cuerpo) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "El campo requiere la misma topología",
        ));
    }
    for (&a, b) in reposo.vertices.iter().zip(&cuerpo.vertices) {
        let delta = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        for valor in a.into_iter().chain(delta) {
            if !valor.is_finite() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Desplazamiento no finito",
                ));
            }
            salida.write_all(&valor.to_le_bytes())?;
        }
    }
    salida.flush()
}

// El almacén DOTO4 conserva los VRM con extensión .glb. Solo leemos el JSON,
// nunca las texturas ni el resto del bloque binario para activar la auditoría.
fn es_vrm(ruta: &Path) -> io::Result<bool> {
    let mut f = fs::File::open(ruta)?;
    let mut h = [0; 20];
    f.read_exact(&mut h)?;
    let tam = u32::from_le_bytes(h[12..16].try_into().unwrap());
    if &h[..8] != b"glTF\x02\0\0\0"
        || &h[16..] != b"JSON"
        || 20 + u64::from(tam) > f.metadata()?.len()
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Cabecera de cuerpo GLB inválida",
        ));
    }
    let mut json = Vec::new();
    f.take(tam.into()).read_to_end(&mut json)?;
    let doc: serde_json::Value = serde_json::from_slice(&json)?;
    Ok(["VRMC_vrm", "VRM"]
        .iter()
        .any(|k| doc["extensions"].get(*k).is_some()))
}

fn validar_auditoria(json: &[u8], prendas: usize) -> io::Result<()> {
    let informe: serde_json::Value = serde_json::from_slice(json)?;
    let stats = &informe["stats"];
    let n = |clave: &str| stats[clave].as_u64().unwrap_or(0);
    if informe["ok"] != true
        || informe["errors"] != serde_json::json!([])
        || stats["post_export"] != true
        || n("hair_vertices") == 0
        || n("hair_objects") == 0
        || n("exported_hair_vertices") == 0
        || stats["hair_face_clipping"].as_u64().is_none_or(|n| n > 25)
        || stats["garment_body_clipping"]
            .as_u64()
            .is_none_or(|n| n > 40)
        || n("bones") == 0
        || stats["head_bone"].as_str().is_none_or(str::is_empty)
        || stats["garments"]
            .as_u64()
            .is_none_or(|n| n < prendas as u64)
        || stats["exported_garments"] != stats["garments"]
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Auditoría incompleta o rechazada. Revisa las métricas de geometría y rigging.",
        ));
    }
    Ok(())
}

// El sello se guarda únicamente en la salida aprobada. No contiene etiquetas,
// objetivos, rutas ni imágenes. Detecta cambios accidentales, no es una firma de seguridad.
fn huella_archivos(archivos: &[PathBuf]) -> io::Result<u64> {
    let mut h = crate::Huella::nueva();
    let mut bloque = [0; 32768];
    for ruta in archivos {
        if !fs::symlink_metadata(ruta)?.is_file() {
            return Err(io::Error::other("Archivo de revisión no regular"));
        }
        let nombre = ruta
            .file_name()
            .and_then(OsStr::to_str)
            .ok_or_else(|| io::Error::other("Nombre de artefacto inválido"))?;
        h.campo(nombre.as_bytes());
        let mut archivo = fs::File::open(ruta)?;
        h.bytes(&archivo.metadata()?.len().to_le_bytes());
        loop {
            let n = archivo.read(&mut bloque)?;
            if n == 0 {
                break;
            }
            h.bytes(&bloque[..n]);
        }
    }
    Ok(h.0)
}

pub(crate) fn sellar(archivos: &[PathBuf], clave: u64) -> io::Result<()> {
    let huella = huella_archivos(archivos)?;
    let ruta = archivos[0].with_file_name(format!("validacion-{clave:016x}.txt"));
    fs::File::create_new(ruta)?.write_all(format!("{huella:016x}").as_bytes())
}

pub(crate) fn revalidar_salida(salidas: &Path, clave: u64) -> io::Result<Option<Vec<PathBuf>>> {
    let dirs = match fs::read_dir(salidas) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        r => r?,
    };
    let sello = format!("validacion-{clave:016x}.txt");
    let mut candidatas = Vec::new();
    for dir in dirs {
        let dir = dir?;
        if dir.file_type()?.is_dir() && dir.path().join(&sello).is_file() {
            candidatas.push(dir.path());
        }
    }
    let Some(dir) = candidatas.into_iter().max() else {
        return Ok(None);
    };
    let modelo = dir.join("personaje.obj");
    let resultado = ResultadoEnsamblaje {
        anatomia: validar_obj(&modelo)?,
        modelo,
        glb: dir.join("personaje.glb"),
        preview: dir.join("preview.png"),
        ids: Vec::new(),
    };
    validar_glb(&resultado.glb)?;
    validar_png(&resultado.preview, 512)?;
    if let Some(ruta) = resultado.auditoria() {
        validar_auditoria(&fs::read(ruta)?, 0)?;
        for nombre in VISTAS {
            validar_png(&dir.join(nombre), 512)?;
        }
    }
    let archivos = resultado.archivos();
    let esperado = format!("{:016x}", huella_archivos(&archivos)?);
    if fs::read(dir.join(sello))? != esperado.as_bytes() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "La salida aprobada cambió",
        ));
    }
    Ok(Some(archivos))
}

/// Variante interna que también conoce el cuerpo anterior a la mezcla.
pub(crate) fn ensamblar_ajustado(
    cuerpo_deformado: &Malla,
    piezas: &[(CategoriaPieza, PathBuf)],
    carpeta_salida: &Path,
    reposo: Option<&Malla>,
    acabado: Acabado,
    peinado: Option<Peinado>,
) -> io::Result<ResultadoEnsamblaje> {
    let carpeta = path::absolute(carpeta_salida)?;
    fs::create_dir_all(&carpeta)?;
    let temporal = Temporal::crear(&carpeta)?;
    let dir = &temporal.0;
    let trabajo = dir.join("fuentes");
    fs::create_dir(&trabajo)?;
    let mut rutas = std::collections::BTreeMap::new();
    for (i, (categoria, ruta)) in piezas.iter().enumerate() {
        let formato = ruta.extension().unwrap_or_default().to_ascii_lowercase();
        if !ruta.is_file() || (formato != "obj" && formato != "glb" && formato != "vrm") {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Se esperaba una pieza OBJ, GLB o VRM: {}", ruta.display()),
            ));
        }
        let fuente = if formato == "obj" {
            let carpeta = trabajo.join(format!("pieza_{i}"));
            fs::create_dir(&carpeta)?;
            let nombre = ruta
                .file_stem()
                .and_then(OsStr::to_str)
                .filter(|s| s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit()))
                .unwrap_or("pieza");
            let copia = carpeta.join(format!("{nombre}.obj"));
            copiar_geometria(ruta, &copia)?;
            copia
        } else {
            path::absolute(ruta)?
        };
        if rutas.insert(*categoria, fuente).is_some() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Categoría repetida: {categoria}"),
            ));
        }
    }
    let auditar = peinado.is_some()
        || rutas
            .get(&CategoriaPieza::CuerpoBase)
            .filter(|r| {
                r.extension()
                    .is_some_and(|ext| !ext.eq_ignore_ascii_case("obj"))
            })
            .map(|r| es_vrm(r))
            .transpose()?
            .unwrap_or(false);
    let prendas = rutas
        .keys()
        .filter(|cat| {
            matches!(
                cat,
                CategoriaPieza::RopaSuperior
                    | CategoriaPieza::RopaInferior
                    | CategoriaPieza::Calzado
            )
        })
        .count();
    if prendas > 0 {
        fs::write(
            trabajo.join("doto_outfit_fit.py"),
            include_str!("../blender/doto_outfit_fit.py"),
        )?;
    }
    if auditar {
        if peinado.is_some() && rutas.contains_key(&CategoriaPieza::Cabello) {
            return Err(io::Error::other(
                "Elige peinado procedural o una pieza de cabello",
            ));
        }
        let opciones = peinado.unwrap_or_default();
        opciones.validar()?;
        let config = serde_json::json!({"automatico":peinado.is_none(), "peinado":opciones});
        fs::write(trabajo.join("peinado.json"), serde_json::to_vec(&config)?)?;
        for (nombre, modulo) in [
            (
                "doto_hair_gen.py",
                include_str!("../blender/doto_hair_gen.py"),
            ),
            ("doto_audit.py", include_str!("../blender/doto_audit.py")),
            ("doto_vistas.py", include_str!("../blender/doto_vistas.py")),
        ] {
            fs::write(trabajo.join(nombre), modulo)?;
        }
    }
    let cuerpo = if let Some(ruta) = rutas.remove(&CategoriaPieza::CuerpoBase) {
        ruta
    } else {
        let ruta = trabajo.join("cuerpo.obj");
        cuerpo_deformado.escribir_obj(&ruta)?;
        if let Some(original) = reposo.filter(|_| !rutas.is_empty()) {
            let archivo = fs::File::create(trabajo.join("reposo.bin"))?;
            escribir_campo(BufWriter::new(archivo), original, cuerpo_deformado)?;
        }
        ruta
    };
    let opciones = if acabado == Acabado::default() {
        "-".to_owned()
    } else {
        acabado.to_string()
    };
    let mut argumentos = vec![dir.clone(), opciones.into(), cuerpo];
    for (categoria, ruta) in rutas {
        argumentos.push(categoria.to_string().into());
        argumentos.push(ruta);
    }
    fs::write(trabajo.join("crear.py"), format!("{ESTUDIO}{ENSAMBLAJE}"))?;
    lanzar(&trabajo, None, argumentos)?;
    let anatomia = validar_obj(&dir.join("personaje.obj"))?;
    validar_glb(&dir.join("personaje.glb"))?;
    validar_png(&dir.join("preview.png"), 512)?;
    if auditar {
        validar_auditoria(&fs::read(dir.join("auditoria.json"))?, prendas)?;
        for nombre in VISTAS {
            validar_png(&dir.join(nombre), 512)?;
        }
        if dir.join("personaje.blend").metadata()?.len() == 0 {
            return Err(io::Error::other("Escena de inspección vacía"));
        }
    }
    fs::remove_dir_all(trabajo)?;
    let destino = dir.with_extension("");
    fs::rename(dir, &destino)?;
    Ok(ResultadoEnsamblaje {
        modelo: destino.join("personaje.obj"),
        glb: destino.join("personaje.glb"),
        preview: destino.join("preview.png"),
        anatomia,
        ids: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv_archivos_fija_nombre_longitud_y_contenido_en_little_endian() -> io::Result<()> {
        let base = Temporal::crear(&env::temp_dir())?;
        let archivo = base.0.join("a.txt");
        fs::write(&archivo, b"abc")?;
        let archivos = std::slice::from_ref(&archivo);
        assert_eq!(huella_archivos(&[])?, 0xcbf29ce484222325);
        assert_eq!(huella_archivos(archivos)?, 0x796e549660dccb82);
        fs::write(&archivo, b"abd")?;
        assert_ne!(huella_archivos(archivos)?, 0x796e549660dccb82);
        Ok(())
    }

    #[test]
    fn auditoria_requiere_medidas_enteras_de_clipping_en_rango() {
        let doc = serde_json::json!({"ok":true, "errors":[], "stats":{
            "hair_objects":1, "hair_vertices":90, "garments":1, "post_export":true,
            "bones":59, "head_bone":"Head", "exported_hair_vertices":110,
            "exported_garments":1, "hair_face_clipping":25, "garment_body_clipping":40
        }});
        let verificar = |v: &serde_json::Value| validar_auditoria(v.to_string().as_bytes(), 1);
        assert!(verificar(&doc).is_ok());
        for (campo, exceso) in [("hair_face_clipping", 26), ("garment_body_clipping", 41)] {
            let mut roto = doc.clone();
            roto["stats"].as_object_mut().unwrap().remove(campo);
            assert!(verificar(&roto).is_err());
            for valor in serde_json::json!([-1, 0.1, "0", true, null, exceso])
                .as_array()
                .unwrap()
            {
                roto["stats"][campo] = valor.clone();
                assert!(verificar(&roto).is_err(), "{campo} {valor}");
            }
        }
    }

    #[test]
    fn salida_sellada_revalida_sin_aceptar_cambios_en_la_imagen() -> io::Result<()> {
        let base = Temporal::crear(&env::temp_dir())?;
        let dir = base.0.join("lote");
        fs::create_dir(&dir)?;
        let archivos = ["personaje.glb", "personaje.obj", "preview.png"].map(|n| dir.join(n));
        fs::write(
            &archivos[0],
            b"glTF\x02\0\0\0\x24\0\0\0\x04\0\0\0JSON{}  \x04\0\0\0BIN\0abcd",
        )?;
        fs::write(&archivos[1], "v 0 0 0\nv 1 2 0")?;
        let mut png =
            *b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR\0\0\x02\0\0\0\x02\0bytes\0\0\0\0IEND\xaeB\x60\x82";
        fs::write(&archivos[2], png)?;
        assert!(revalidar_salida(&base.0, 8)?.is_none());
        sellar(&archivos, 8)?;
        assert_eq!(revalidar_salida(&base.0, 8)?.unwrap(), archivos);
        assert!(revalidar_salida(&base.0, 9)?.is_none());
        png[24] ^= 1;
        fs::write(&archivos[2], png)?;
        assert!(revalidar_salida(&base.0, 8).is_err());
        Ok(())
    }

    #[test]
    fn auditoria_exige_reimportacion_y_todas_las_prendas() {
        let valido = serde_json::json!({"ok":true, "errors":[], "stats":{
            "hair_objects":1, "hair_vertices":100, "garments":3, "post_export":true,
            "bones":59, "head_bone":"J_Bip_C_Head", "exported_hair_vertices":120,
            "exported_garments":3, "hair_face_clipping":0, "garment_body_clipping":0, "hair_triangles":130
        }});
        let verificar = |v: &serde_json::Value| validar_auditoria(v.to_string().as_bytes(), 3);
        assert!(verificar(&valido).is_ok());
        for campo in [
            "hair_vertices",
            "hair_objects",
            "garments",
            "exported_hair_vertices",
            "exported_garments",
            "head_bone",
            "bones",
            "post_export",
        ] {
            let mut roto = valido.clone();
            roto["stats"][campo] = 0.into();
            assert!(verificar(&roto).is_err(), "{campo}");
        }
        let mut roto = valido.clone();
        roto["ok"] = false.into();
        assert!(verificar(&roto).is_err());
        roto = valido;
        roto["errors"] = serde_json::json!(["sin pesos"]);
        assert!(verificar(&roto).is_err());
        assert!(validar_auditoria(b"{}", 0).is_err());
    }

    #[test]
    fn campo_conserva_reposo_y_delta_en_little_endian() -> io::Result<()> {
        let base = Malla::parsear(&b"v 1 2 3\nv 4 5 6\n"[..])?;
        let mut cuerpo = Malla::parsear(&b"v 2 4 1\nv 4 5 6\n"[..])?;
        let mut datos = Vec::new();
        escribir_campo(&mut datos, &base, &cuerpo)?;
        let valores: Vec<_> = datos
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(valores, [1., 2., 3., 1., 2., -2., 4., 5., 6., 0., 0., 0.]);
        cuerpo.vertices.pop();
        assert!(escribir_campo(Vec::new(), &base, &cuerpo).is_err());
        Ok(())
    }

    #[test]
    fn comprueba_tamano_y_bloques_del_glb() -> io::Result<()> {
        let dir = Temporal::crear(&env::temp_dir())?;
        let ruta = dir.0.join("personaje.glb");
        let datos = b"glTF\x02\0\0\0\x24\0\0\0\x04\0\0\0JSON{}  \x04\0\0\0BIN\0abcd";
        fs::write(&ruta, datos)?;
        validar_glb(&ruta)?;
        for indice in [0, 4, 8, 12, 16, 24, 28] {
            let mut alterado = *datos;
            alterado[indice] ^= 1;
            fs::write(&ruta, alterado)?;
            assert!(validar_glb(&ruta).is_err());
        }
        Ok(())
    }

    #[test]
    fn aisla_piezas_y_rechaza_duplicados_sin_blender() -> io::Result<()> {
        let dir = Temporal::crear(&env::temp_dir())?;
        let original = dir.0.join("Pieza OBJ.obj");
        let copia = dir.0.join("copia.obj");
        fs::write(
            &original,
            "\u{feff}v 0 0 0\n  mtllib ../externo.mtl\n usemtl rojo\nvn 0 1 0\n",
        )?;
        copiar_geometria(&original, &copia)?;
        assert_eq!(fs::read_to_string(&copia)?, "v 0 0 0\nvn 0 1 0\n");
        let piezas = [
            (CategoriaPieza::Ojos, original),
            (CategoriaPieza::Ojos, copia),
        ];
        let salidas = dir.0.join("salidas");
        let error = ensamblar_personaje(&Malla::default(), &piezas, &salidas).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert!(fs::read_dir(salidas)?.next().is_none());
        Ok(())
    }

    #[test]
    fn valida_exportacion_sin_blender() -> io::Result<()> {
        let dir = Temporal::crear(&env::temp_dir())?;
        let obj = dir.0.join("modelo.obj");
        assert!(validar_obj(&obj).is_err());
        for x in ["NaN", "inf", "-1000001"] {
            fs::write(&obj, format!("v 0 0 0\nv {x} 2 0"))?;
            assert!(validar_obj(&obj).is_err());
        }
        fs::write(&obj, "v 0 0 0\nv 1 2 0")?;
        assert_eq!(validar_obj(&obj)?.proporcion, 2.0);
        assert!(validar_png(&obj, 512).is_err());
        assert!(validar_script(&obj, "   ").is_err());
        Ok(())
    }

    #[test]
    fn ensamblaje_descubre_archivos_opcionales_junto_al_glb_en_orden() -> io::Result<()> {
        let dir = Temporal::crear(&env::temp_dir())?;
        let modelo = dir.0.join("modelo.obj");
        fs::write(&modelo, "v 0 0 0\nv 1 2 0")?;
        let salida = dir.0.join("con espacios");
        fs::create_dir(&salida)?;
        let resultado = ResultadoEnsamblaje {
            anatomia: validar_obj(&modelo)?,
            modelo,
            glb: salida.join("otro_nombre.glb"),
            preview: dir.0.join("preview.png"),
            ids: Vec::new(),
        };
        assert!(resultado.vistas().is_empty());
        assert!(resultado.escena().is_none());
        assert!(resultado.auditoria().is_none());

        let [frente, espalda, perfil, superior] = VISTAS.map(|nombre| salida.join(nombre));
        fs::write(&superior, [])?;
        fs::write(&frente, [])?;
        fs::create_dir(&perfil)?;
        assert_eq!(resultado.vistas(), [frente.clone(), superior.clone()]);

        fs::remove_dir(&perfil)?;
        fs::write(&perfil, [])?;
        fs::write(&espalda, [])?;
        fs::write(salida.join("personaje.blend"), [])?;
        fs::write(salida.join("auditoria.json"), [])?;
        assert_eq!(resultado.vistas(), [frente, espalda, perfil, superior]);
        assert_eq!(resultado.escena(), Some(salida.join("personaje.blend")));
        assert_eq!(resultado.auditoria(), Some(salida.join("auditoria.json")));
        Ok(())
    }

    #[test]
    fn rechaza_cuadricula_invalida_sin_invocar_blender() -> io::Result<()> {
        let dir = Temporal::crear(&env::temp_dir())?;
        let png = dir.0.join("cuadricula.png");
        fs::write(&png, "anterior")?;
        let obj = dir.0.join("modelo.obj");
        fs::write(&obj, "v 0 0 0")?;
        assert!(renderizar_cuadricula(&[], &png).is_err());
        assert!(renderizar_cuadricula(&vec![obj.clone(); 17], &png).is_err());
        assert!(renderizar_cuadricula(std::slice::from_ref(&obj), &obj).is_err());
        assert!(renderizar_cuadricula(std::slice::from_ref(&png), &png).is_err());
        assert_eq!(fs::read(&png)?, b"anterior");
        Ok(())
    }
}
