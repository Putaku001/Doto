Doto v3.2 - Base Meshes Anatomicas Externas (Opcional)
======================================================

Puedes soltar en esta carpeta cualquier Base Mesh anatomica limpia CC0
(por ejemplo del "Blender Studio Human Base Meshes Bundle") en formato:
  - .blend
  - .glb / .gltf
  - .obj

Nombres recomendados para deteccion automatica por genero y estilo:
  - female_realistic.blend   (o .glb / .obj)
  - female_anime.blend       (o .glb / .obj)
  - male_realistic.blend     (o .glb / .obj)
  - male_anime.blend         (o .glb / .obj)

Que hace Doto automaticamente cuando encuentra una malla aqui:
  1. La importa en Blender 5.3 via bridge/doto_bridge.py.
  2. La normaliza sobre el suelo (Z = 0.0), centrada en X=0, Y=0, mirando hacia -Y.
  3. La escala a la altura oficial exacta del personaje investigado en Fase 0.
  4. Recalcula todos los anclajes anatomicos (anchors) y grupos de vertices
     (head, torso_upper, torso_lower, hips_pelvis, upper_arms, forearms, thighs, calves, feet).
  5. Aplica morphs proporcionales suaves y confecciona la ropa directamente sobre la malla.

Si esta carpeta esta vacia, Doto genera automaticamente su Base Mesh anatomica
organica procedural (Voxel Remesh suave + cabeza con nariz, labios, cuencas y globos oculares).
