"""LOGE: the organic geometry engine of the Lumexa backend.

  skeleton  editable source of truth (nodes + branches + radius functions), edit operations, chat-command parser
  fields    signed-distance primitives, soft-min blending, TPMS lattices
  engine    skeleton -> field -> marching cubes -> manifold solid, exact interfaces, local regeneration, verification
  frame     the skeleton as a 3-D beam structure: analysis and fully-stressed sizing (milliseconds, no meshing)
  growth    skeletons from engineering targets (space colonization, pipe model) and design morphing
  api       FastAPI endpoints (`install(app, ctx)`), wired in from main.py

Importing the package is cheap: the heavy geometry libraries (manifold3d, scikit-image, trimesh) are only
loaded by `loge.engine`, so `loge.skeleton`, `loge.frame` and `loge.growth` work without a CAD kernel.
"""
