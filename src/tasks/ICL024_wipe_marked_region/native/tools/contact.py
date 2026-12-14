"""Capture PhysX cloth contacts by rigid actor and the actual pad collider."""
import json

import numpy as np
from shared_runtime.native_x5 import numpy_value


def inactive_arm_contact(log_path, active_arm):
    prefix = f"/robot{1-active_arm}/"
    with log_path.open() as stream:
        return max((contact["force_n"] for row in map(json.loads,stream)
                    for contact in row["contacts"] if prefix in contact["other"]),default=0.)


class ClothContacts:
    def __init__(self, stage, body, table, arms, dt, out):
        from isaacsim.core.simulation_manager import SimulationManager
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools, PhysxSchema

        self.body = body
        self.table = table
        self.dt = dt
        self.step = 0
        self.to_path = PhysicsSchemaTools.intToSdfPath
        self.fingers = [arm.root_path+"/"+link for arm in arms for link in ("link7","link8")]
        self.pairs = {}
        self.log = (out/"cloth_contacts.jsonl").open("w")
        for target in [body,*self.fingers]:
            prim = stage.GetPrimAtPath(target)
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        self.subscription = get_physx_simulation_interface().subscribe_contact_report_events(self.collect)
        # Query the cloth as the only sensor. Each table or finger actor has its own filter.
        filters = [table,*self.fingers]
        self.view = SimulationManager.get_physics_sim_view().create_rigid_contact_view(
            [body], [filters], max_contact_data_count=4096)
        if self.view.sensor_count != 1 or self.view.filter_count != len(filters):
            raise RuntimeError("Unexpected cloth contact-view cardinality")

    def begin_step(self, step):
        self.pairs.clear()
        self.step = step

    def collect(self, headers, data):
        for header in headers:
            if not header.num_contact_data:
                continue
            actors = [str(self.to_path(path)) for path in (header.actor0,header.actor1)]
            if self.body not in actors:
                continue
            cloth = actors.index(self.body)
            other = actors[1-cloth]
            collider = str(self.to_path((header.collider0,header.collider1)[cloth]))
            first = header.contact_data_offset
            last = first+header.num_contact_data
            newtons = sum(float(np.linalg.norm(tuple(data[i].impulse)))
                          for i in range(first,last))/self.dt
            self.pairs[(other,collider)] = self.pairs.get((other,collider),0.)+newtons
        if self.pairs:
            self.log.write(json.dumps({"step":self.step,
                "contacts":[dict(other=a,cloth_collider=b,force_n=f)
                            for (a,b),f in self.pairs.items()]})+"\n")

    def finger_forces(self, arm):
        array = numpy_value(self.view.get_contact_force_matrix(self.dt)).reshape(5,3)
        forces = []
        for index in range(2*arm,2*arm+2):
            finger = self.fingers[index]
            reported = sum(f for (actor,_),f in self.pairs.items() if actor == finger)
            forces.append(max(reported,float(np.linalg.norm(array[index+1]))))
        return forces

    def table_force(self):
        reported = sum(f for (actor,collider),f in self.pairs.items()
                       if actor == self.table and collider.endswith("/Pad"))
        array = numpy_value(self.view.get_contact_force_matrix(self.dt)).reshape(5,3)
        return max(reported,float(np.linalg.norm(array[0])))

    def inactive_force(self, arm):
        prefix = f"/robot{1-arm}/"
        return max((force for (other,_),force in self.pairs.items() if prefix in other),default=0.)

    def close(self):
        self.subscription = None
        self.log.close()
