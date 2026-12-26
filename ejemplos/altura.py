import bpy
from mathutils import Matrix

# En Blender la altura siempre es Z, independientemente de _eje_ancho.
obj = bpy.context.active_object
m = obj.matrix_world.copy()
suelo = min((m @ v.co).z for v in obj.data.vertices)
origen = Matrix.Translation((0, 0, suelo))
escala = Matrix.Diagonal((1.0, 1.0, 1.15, 1.0))
obj.data.transform(m.inverted() @ origen @ escala @ origen.inverted() @ m)
obj.data.update()
