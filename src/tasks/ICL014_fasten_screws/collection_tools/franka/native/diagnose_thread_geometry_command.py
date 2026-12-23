"""Read-only mesh-handedness probe in the existing USD stage."""
rows=[]
root=stage.GetPrimAtPath(geometry['bolt0'].usd_prim_path)
for prim in Usd.PrimRange(root):
 if not prim.IsA(UsdGeom.Mesh):continue
 a=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),dtype=float);rad=np.linalg.norm(a[:,:2],axis=1);row={'path':str(prim.GetPath()),'vertices':len(a),'bounds':[a.min(0).tolist(),a.max(0).tolist()],'radius_quantiles':np.quantile(rad,[0,.1,.5,.9,1]).tolist()};rows.append(row)
 np.savez_compressed(RUNTIME/('thread_mesh_'+str(len(rows))+'.npz'),points=a)
(RUNTIME/'thread_meshes.json').write_text(json.dumps(rows,indent=2))
