"""Record diagnostic PhysX contact pairs involving the laptop."""
import json


class ContactTrace:
    def __init__(self, episode):
        from omni.physx import get_physx_simulation_interface
        from laptop_expert import laptop_links

        self.episode = episode
        links = laptop_links(episode)
        self.paths = {str(link.GetPath()) for link in links}
        self.stream = (episode.args.output_dir / "contacts.jsonl").open("x")
        from isaacsim.core.simulation_manager import SimulationManager
        self.sensors = [str(link.GetPath()) for link in links]
        self.filters = [arm.root_path + "/" + name for arm in episode.arms for name in ("link7", "link8")]
        self.force_view = None
        try:
            view = SimulationManager.get_physics_sim_view().create_rigid_contact_view(
                self.sensors, [self.filters for _ in self.sensors], max_contact_data_count=8192
            )
            if view.sensor_count != len(self.sensors) or view.filter_count != len(self.filters):
                raise RuntimeError("Unexpected laptop contact sensor or filter count")
            self.force_view = view
        except (AttributeError, RuntimeError) as exc:
            episode.result["contact_force_error"] = str(exc)
        self.force_stream = (episode.args.output_dir / "finger_forces.jsonl").open("x")
        self.subscription = get_physx_simulation_interface().subscribe_contact_report_events(self.record)

    def record(self, headers, data):
        from pxr import PhysicsSchemaTools

        for header in headers:
            actors = [str(PhysicsSchemaTools.intToSdfPath(actor)) for actor in (header.actor0, header.actor1)]
            if self.paths.intersection(actors):
                self.stream.write(json.dumps({
                    "step": self.episode.step_count,
                    "actors": actors,
                    "event": int(header.type),
                    "points": int(header.num_contact_data),
                }) + "\n")

    def sample_forces(self):
        from shared_runtime.native_x5 import numpy_value

        if self.force_view is None or not any(arm.phase in ("pinch", "hinge") for arm in self.episode.arms):
            return
        forces = numpy_value(self.force_view.get_contact_force_matrix(self.episode.physics_dt))
        self.force_stream.write(json.dumps({
            "step": self.episode.step_count,
            "fingers": self.filters,
            "links": self.sensors,
            "forces_N": forces.tolist(),
        }) + "\n")

    def close(self):
        self.subscription = None
        self.stream.close()
        self.force_stream.close()
