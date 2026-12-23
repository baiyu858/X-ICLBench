assert not c.capture
stage.RemovePrim('/World/CameraStand')
stand_common=copy.deepcopy(common);stand_common['camera_stand']['usd']=str(TASK/'assets/shared/localized_hardware/camera_stand.usdc')
stand=ensure_level_head_camera_stand(stage,stand_common)
(RUNTIME/'stand_asset_resolution.json').write_text((TASK/'reports/stand_asset_localization.json').read_text())
exec(compile((TASK/'code/material_probe_command.py').read_text(),str(TASK/'code/material_probe_command.py'),'exec'),globals())
assert not any(x['value'].startswith(('http://','https://')) for x in mats)
print('LOCAL_STAND_INSTALLED',json.dumps(stand),flush=True)
