"""Editable marker strokes erased only by measured board/eraser contact.

This is a surface-state model, not a fluid/chalk-particle simulation. The
diagnostic writes strokes procedurally; it does not simulate a pen or robot.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
GLYPHS = {'X': [[(0, 1), (1, 0)], [(0, 0), (1, 1)]], '-': [[(0, 0.5), (1, 0.5)]], 'I': [[(0, 1), (1, 1)], [(0.5, 1), (0.5, 0)], [(0, 0), (1, 0)]], 'C': [[(1, 1), (0, 1), (0, 0), (1, 0)]], 'L': [[(0, 1), (0, 0), (1, 0)]], 'B': [[(0, 0), (0, 1), (0.7, 1), (1, 0.85), (1, 0.65), (0.7, 0.5), (0, 0.5)], [(0.7, 0.5), (1, 0.35), (1, 0.15), (0.7, 0), (0, 0)]], 'e': [[(0, 0.35), (1, 0.35), (1, 0.55), (0.8, 0.7), (0.2, 0.7), (0, 0.55), (0, 0.15), (0.2, 0), (1, 0)]], 'n': [[(0, 0), (0, 0.7)], [(0, 0.5), (0.3, 0.7), (0.7, 0.7), (1, 0.5), (1, 0)]], 'c': [[(1, 0.7), (0.2, 0.7), (0, 0.5), (0, 0.2), (0.2, 0), (1, 0)]], 'h': [[(0, 0), (0, 1)], [(0, 0.5), (0.3, 0.7), (0.7, 0.7), (1, 0.5), (1, 0)]], '0': [[(0, 0), (0, 1), (1, 1), (1, 0), (0, 0)]], '3': [[(0, 1), (1, 1), (1, 0), (0, 0)], [(0, 0.5), (1, 0.5)]], '8': [[(0, 0), (0, 1), (1, 1), (1, 0), (0, 0)], [(0, 0.5), (1, 0.5)]]}

class InkSurface:

    def __init__(self, stage, path, center, size, top_z, text='X-ICLBench'):
        from pxr import Gf, UsdGeom, UsdShade
        from .build_assets import material
        (self.stage, self.path) = (stage, path)
        (self.center, self.size, self.top_z) = (np.array(center), np.array(size), top_z)
        self.stroke_width_m = 0.005
        self.mesh = UsdGeom.Mesh.Define(stage, path)
        self.mesh.CreateSubdivisionSchemeAttr('none')
        self.mesh.CreateDoubleSidedAttr(True)
        mat = material(stage, path + '_Material', [0.008] * 3)
        UsdShade.MaterialBindingAPI.Apply(self.mesh.GetPrim()).Bind(mat)
        self.write(text)

    def write(self, text):
        """Deposit visible marker segments on the writable area."""
        (width, height) = (0.032, 0.06)
        step = 0.047
        available = self.size[0] - 0.1
        scale = min(1.0, available / (step * (len(text) - 1) + width))
        width *= scale
        step *= scale
        self.text = text
        start = self.center + np.array([-step * (len(text) - 1) / 2 - width / 2, -height / 2])
        segments = []
        for (i, c) in enumerate(text):
            for stroke in GLYPHS[c]:
                pts = np.asarray(stroke) * [width, height] + start + [i * step, 0]
                for (a, b) in zip(pts[:-1], pts[1:]):
                    n = max(1, int(np.ceil(np.linalg.norm(b - a) / 0.002)))
                    for j in range(n):
                        segments.append([a + (b - a) * j / n, a + (b - a) * (j + 1) / n])
        self.segments = np.asarray(segments)
        self.active = np.ones(len(segments), dtype=bool)
        self.sync()

    def erase(self, eraser_xy, rotation_xy, half_extents, force_n, bottom_z, tilt_cosine=1.0):
        """Contact force is from PhysX's eraser-to-board contact filter."""
        if force_n <= 0.03 or abs(bottom_z - self.top_z) > 0.004 or tilt_cosine < 0.97:
            return 0
        local = (self.segments - np.asarray(eraser_xy)) @ np.asarray(rotation_xy)
        covered = np.all(np.abs(local) <= np.asarray(half_extents) - 0.002 - self.stroke_width_m / 2, axis=(1, 2))
        erased = int(np.sum(covered & self.active))
        if erased:
            self.active &= ~covered
            self.sync()
        return erased

    def sync(self):
        from pxr import UsdGeom
        points = []
        for (a, b) in self.segments[self.active]:
            d = b - a
            normal = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-09) * (self.stroke_width_m / 2)
            points.extend([[*p, self.top_z + 0.0005] for p in (a - normal, b - normal, b + normal, a + normal)])
        prim = self.stage.GetPrimAtPath(self.path)
        if not points:
            self.mesh.CreatePointsAttr().Set([])
            self.mesh.CreateFaceVertexCountsAttr().Set([])
            self.mesh.CreateFaceVertexIndicesAttr().Set([])
            self.mesh.CreateVisibilityAttr().Set('invisible')
            prim.SetActive(False)
            return
        if not prim.IsActive():
            prim.SetActive(True)
            self.mesh = UsdGeom.Mesh(prim)
        self.mesh.CreatePointsAttr().Set(points)
        self.mesh.CreateFaceVertexCountsAttr().Set([4] * (len(points) // 4))
        self.mesh.CreateFaceVertexIndicesAttr().Set(list(range(len(points))))
        self.mesh.CreateVisibilityAttr().Set('inherited')

    @property
    def remaining(self):
        return int(self.active.sum())
