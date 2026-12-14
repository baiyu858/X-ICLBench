"""Rasterized human mark polygons updated by measured cloth–table contact."""
import cv2
import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade


class MarkCoverage:
    cell = .0025

    def __init__(self, stage, polygons, table_z):
        self.table_z = table_z
        self.points, self.slices = self.rasterize(polygons)
        self.active = np.ones(len(self.points), dtype=bool)
        self.mesh = UsdGeom.Mesh.Define(stage, "/World/ICL024/DirtyMarks")
        self.mesh.CreateDoubleSidedAttr(True)
        self.mesh.CreateSubdivisionSchemeAttr("none")
        material = UsdShade.Material.Define(stage, "/World/ICL024/DirtMaterial")
        shader = UsdShade.Shader.Define(stage, "/World/ICL024/DirtMaterial/Preview")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.012, .014, .016))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.88)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(self.mesh.GetPrim()).Bind(material)
        self.sync()

    def rasterize(self, polygons):
        points, slices = [], []
        for polygon in polygons:
            vertices = np.asarray(polygon, dtype=float)
            low = np.floor(vertices.min(axis=0)/self.cell).astype(int)
            high = np.ceil(vertices.max(axis=0)/self.cell).astype(int)
            indices = np.round(vertices/self.cell-low).astype(np.int32)
            mask = np.zeros(tuple((high-low+1)[::-1]), dtype=np.uint8)
            cv2.fillPoly(mask, [indices], 1)
            inside = np.argwhere(mask)[:, ::-1]
            start = len(points)
            points.extend((inside+low)*self.cell)
            slices.append(slice(start, len(points)))
        return np.asarray(points), slices

    def sync(self):
        if not np.any(self.active):
            self.mesh.MakeInvisible()
            return
        half = self.cell*.5
        corners = np.array([[-half,-half], [half,-half], [half,half], [-half,half]])
        corners = (self.points[self.active, None, :] + corners).reshape(-1,2)
        self.mesh.CreatePointsAttr([Gf.Vec3f(x,y,self.table_z+.0003) for x,y in corners])
        self.mesh.CreateFaceVertexCountsAttr([4]*(len(corners)//4))
        self.mesh.CreateFaceVertexIndicesAttr(list(range(len(corners))))

    def update(self, position, rotation, half_size, force):
        if force < .06 or abs(position[2]-self.table_z) > .004 or rotation[2,2] < .97:
            return 0
        local = (self.points-position[:2]) @ rotation[:2,:2]
        hit = np.all(np.abs(local) <= half_size-.004, axis=1)
        erased = int(np.count_nonzero(hit & self.active))
        if erased:
            self.active &= ~hit
            self.sync()
        return erased

    def remaining(self):
        return [int(self.active[s].sum()) for s in self.slices]

    def remaining_centers(self):
        return [self.points[s][self.active[s]].mean(axis=0) for s in self.slices if self.active[s].any()]
