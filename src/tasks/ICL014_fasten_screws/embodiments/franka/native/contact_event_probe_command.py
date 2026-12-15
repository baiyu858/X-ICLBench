assert not c.capture
from pxr import PhysicsSchemaTools
import omni.physx
contact_events=[]
def on_contacts(headers,data):
 for h in headers:
  row={'actor0':str(PhysicsSchemaTools.intToSdfPath(h.actor0)),'actor1':str(PhysicsSchemaTools.intToSdfPath(h.actor1)),'num':h.num_contact_data,'points':[]}
  for k in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
   d=data[k];row['points'].append({'position':list(d.position),'normal':list(d.normal),'impulse':list(d.impulse),'separation':float(d.separation)})
  contact_events.append(row)
subscription=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(on_contacts)
c.tick('report_contact_hold',3)
subscription=None
(RUNTIME/'contact_events.json').write_text(json.dumps(contact_events,indent=2))
