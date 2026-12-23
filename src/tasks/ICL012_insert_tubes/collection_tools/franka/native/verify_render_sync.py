"""Enable and verify the X5 PhysX-to-USD articulation transform path."""
import json
import time
import carb

assert "env" in globals(), "Initialize the ICL012 scene in the resident first"
env.sim.sim.get_physics_context().set_physx_update_transformations_settings(update_to_usd=True)
env.sim.sim.forward()

render_transport = {
    "mode": "physx_usd",
    "configured_fabric": bool(cfg.sim.use_fabric),
    "fabric_enabled": bool(env.sim.sim.is_fabric_enabled()),
    "usd_pose_writes": carb.settings.get_settings().get("/physics/updateToUsd"),
    "render_mode": getattr(env.sim.sim.render_mode, "name", str(env.sim.sim.render_mode)),
    "time": time.time(),
}
assert not render_transport["configured_fabric"]
assert not render_transport["fabric_enabled"]
assert render_transport["usd_pose_writes"] is True, render_transport
assert render_transport["render_mode"] not in ("NO_GUI_OR_RENDERING", "NO_RENDERING")
(RUNTIME / "robot_render_transport.json").write_text(json.dumps(render_transport, indent=2) + "\n")
print("RENDER_SYNC_READY", render_transport, flush=True)
