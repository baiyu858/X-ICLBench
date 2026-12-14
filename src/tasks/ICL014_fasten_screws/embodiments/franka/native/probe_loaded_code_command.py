import inspect
report={'fk_type':str(type(c.fk)),'fk_source':c.fk.solve.__code__.co_filename,'fk_constants':str(c.fk.solve.__code__.co_consts),'disk_contact_source':(TASK/'code/contact_kinematics.py').read_text(),'control_source':c.tick.__code__.co_filename,'tick_constants':str(c.tick.__code__.co_consts),'current_metrics':[c.metric(i) for i in range(3)]}
(RUNTIME/'loaded_code_probe.json').write_text(json.dumps(report,indent=2));print('LOADED_CONSTANTS',report['fk_constants'],flush=True)
