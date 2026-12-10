#!/usr/bin/env python3
"""SI force equilibrium feasibility on geometrically accepted IK contacts only."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, LinearConstraint, Bounds, linprog

from output_paths import ROOT, RUN, CONTACT_SEED
SOURCE = RUN / "contact_ik"
OUT = RUN / "contact_force_qp"
OUT.mkdir(parents=True, exist_ok=False)
MU = .5
MASS = .05
GRAVITY = 9.81
COM = np.zeros(3)

def solve(path):
    data = json.loads(path.read_text())
    if not data["geometry_contact_pass_0p1mm"]:
        return {"experiment": data["experiment"], "status": "not_run_geometry_failed", "geometry_feasible": False}
    contacts = data["contacts"]
    n = len(contacts)
    points = np.asarray([c["object_point_world_m"] for c in contacts], float)
    normals = np.asarray([c["object_outward_normal_world"] for c in contacts], float)
    frames=[]
    for normal in normals:
        # Object mesh normals point outward; compressive hand-on-object forces
        # point into the object.
        nvec=-normal/np.linalg.norm(normal)
        seed=np.array([0.,0.,1.]) if abs(nvec[2])<.95 else np.array([0.,1.,0.])
        t=seed-np.dot(seed,nvec)*nvec; t/=np.linalg.norm(t)
        s=np.cross(nvec,t)
        frames.append(np.stack([nvec,t,s],axis=1))
    frames=np.asarray(frames)
    G=np.zeros((6,3*n))
    for i,(p,frame) in enumerate(zip(points,frames)):
        for k in range(3):
            force=frame[:,k]; G[:3,3*i+k]=force; G[3:,3*i+k]=np.cross(p-COM,force)
    target=np.r_[0.,0.,MASS*GRAVITY,0.,0.,0.]
    # Eight-facet conservative friction pyramid: +/- tangential components,
    # tightened by cos(pi/8) relative to the declared Coulomb coefficient.
    rows=[]
    for i in range(n):
        for a in (-1.,1.):
            for b in (-1.,1.):
                row=np.zeros(3*n); row[3*i:3*i+3]=[-MU*np.cos(np.pi/8),a,b]; rows.append(row)
        row=np.zeros(3*n); row[3*i]=-1.; rows.append(row)
    C=np.asarray(rows)
    # Minimize actual SI wrench residual, with a tiny force norm tie-breaker.
    scale=np.r_[np.ones(3),np.full(3,1/.055)]
    A=scale[:,None]*G; y=scale*target
    def fun(x):
        e=A@x-y
        return .5*e@e+5e-7*(x@x)
    def jac(x): return A.T@(A@x-y)+1e-6*x
    result=minimize(fun,np.tile([MASS*GRAVITY/n,0,0],n),jac=jac,method="SLSQP",
        constraints=[{"type":"ineq","fun":lambda x:-C@x,"jac":lambda x:-C}],
        bounds=Bounds(np.full(3*n,-np.inf),np.full(3*n,np.inf)),options={"maxiter":3000,"ftol":1e-14})
    f=result.x; residual=G@f-target; violation=max(0.,float((C@f).max()))
    feasibility=linprog(np.zeros(3*n),A_ub=C,b_ub=np.zeros(len(C)),A_eq=G,b_eq=target,
                        bounds=[(None,None)]*(3*n),method="highs")
    per=[f[3*i:3*i+3].tolist() for i in range(n)]
    result_data={"experiment":data["experiment"],"status":"solved","geometry_feasible":True,"contacts":n,"friction_mu":MU,
        "object_mass_kg":MASS,"gravity_m_s2":GRAVITY,"G_SI":G.tolist(),"target_wrench_SI":target.tolist(),
        "contact_frames_columns_normal_tangent1_tangent2":frames.tolist(),"contact_forces_local_N":per,
        "force_residual_N":float(np.linalg.norm(residual[:3])),"torque_residual_Nm":float(np.linalg.norm(residual[3:])),
        "force_residual_fraction_weight":float(np.linalg.norm(residual[:3])/(MASS*GRAVITY)),"friction_constraint_violation_N":violation,
        "objective":float(result.fun),"iterations":int(result.nit),"optimizer_success":bool(result.success),"message":str(result.message),
        "exact_equilibrium_linear_feasibility": {"success":bool(feasibility.success),"status":int(feasibility.status),"message":str(feasibility.message),
            "force_solution_local_N":feasibility.x.reshape(n,3).tolist() if feasibility.success else None,
            "note":"HiGHS linear feasibility under the same friction cone and unbounded contact pressure; status 2 is infeasibility for this fixed contact geometry/model."},
        "static_equilibrium_pass_existing_thresholds":bool(result.success and np.linalg.norm(residual[:3])<=.01 and np.linalg.norm(residual[3:])<=.0005 and violation<=1e-4),
        "limitation":"This is a contact-force equilibrium optimization, not a complete force-closure disturbance QP or a proof of actuator/contact tracking capability."}
    return result_data

rows=[]
for p in sorted(SOURCE.glob("*.json")):
    if p.name.endswith("_loss.json") or p.name=="feasibility_matrix.json": continue
    rows.append(solve(p))
(OUT/"results.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
print(json.dumps([{k:r.get(k) for k in ("experiment","status","contacts","force_residual_N","torque_residual_Nm","friction_constraint_violation_N","static_equilibrium_pass_existing_thresholds")} for r in rows],indent=2))
