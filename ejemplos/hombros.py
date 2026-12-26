import bpy
from mathutils import Vector

# Ampliación transversal de hasta el 25 % cerca de los hombros.
obj = bpy.context.active_object
eje = {"x": 0, "y": 1}[_eje_ancho]
m = obj.matrix_world.copy()
inv = m.inverted()
caja = [m @ Vector(p) for p in obj.bound_box]
centro = (min(p[eje] for p in caja) + max(p[eje] for p in caja)) / 2
suelo = min(p.z for p in caja)
alto = max(p.z for p in caja) - suelo
for v in obj.data.vertices:
    p = m @ v.co
    t = abs((p.z - suelo) / alto - 0.81) / 0.11
    if t < 1.0:
        peso = (1 - t) ** 2 * (1 + 2 * t)
        p[eje] += (p[eje] - centro) * 0.25 * peso
        v.co = inv @ p
obj.data.update()
