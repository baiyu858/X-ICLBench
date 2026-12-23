import json
rows={s:{'hand':c.hand(s)[0].tolist(),'rotation':c.hand(s)[1].tolist()} for s in c.robots}
rows['tubes']={label:c.state(label) for label in c.rigid};print('CONTACT_STATE',json.dumps(rows),flush=True)
(TASK/'reports/insertion_contact_state.json').write_text(json.dumps(rows,indent=2))
