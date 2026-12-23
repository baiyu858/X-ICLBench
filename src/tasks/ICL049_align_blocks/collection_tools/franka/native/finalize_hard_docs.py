"""Write final documentation from the verified hard-delivery evidence."""
from pathlib import Path
import json,statistics,time,sys,re
T=Path(__file__).resolve().parents[1];sys.path.insert(0,str(T/'code'))
from run_franka import atomic

def main():
 a=json.loads((T/'reports/final_delivery_audit.json').read_text());assert a['passed'] and a['hard_count']==75
 timings={}
 for f in (T/'reports/episodes').glob('episode*/timing.json'):
  for k,v in json.loads(f.read_text()).items():
   if isinstance(v,(int,float)):timings.setdefault(k,[]).append(v)
 summary={k:{'count':len(v),'minimum_s':min(v),'median_s':statistics.median(v),'maximum_s':max(v),'total_s':sum(v)} for k,v in timings.items()}
 retries=json.loads((T/'runtime/retry_authorizations.json').read_text())
 overrides=json.loads((T/'runtime/control_overrides.json').read_text())
 native_init=[];crash_logs=[]
 for f in sorted((T/'logs').glob('resident*.log')):
  text=f.read_text(errors='replace')
  init={k:float(v) for k,v in re.findall(r'Time taken for (scene creation|simulation start) : ([0-9.]+) seconds',text)}
  if init:native_init.append({'log':str(f.relative_to(T)),**init})
  if 'Mutex.h' in text or 'ERROR_DEVICE_LOST' in text:
   crash_logs.append({'log':str(f.relative_to(T)),'tail':text[-5000:]})
 atomic(T/'reports/resident_initialization_and_crash_summary.json',{'native_scene_initialization':native_init,'scope':'Native scene/simulation startup only; excludes application launch and renderer warmup. Scene switch and physical collection remain combined in collection_s.','crash_logs':crash_logs})
 resources={}
 import os
 for key,p in [('system','/'),('data','/root/autodl-tmp'),('fs','/root/autodl-fs')]:
  s=os.statvfs(p);resources[key]={'free_bytes':s.f_bavail*s.f_frsize,'free_inodes':s.f_favail}
 atomic(T/'reports/final_performance_summary.json',{'timings':summary,'timing_note':'Per-episode timings cover available closed cycles. Recovery-started collections and interrupted cycles can have missing or near-zero collection time; use logs and recovery evidence for those cases.','retry_authorizations':retries,'control_overrides':overrides,'final_resources':resources,'time':time.time()})
 lo=a['minimum_duration_s'];hi=a['maximum_duration_s']
 (T/'README.md').write_text(f'''ICL049_align_blocks：Franka hard 正式交付

hard/episode000–074 共 75/75 条，全部完成独立验收、NAS 两次完整逐文件 SHA256 核验和本地完整媒体清理。源 X5 hard 与 Franka hard 保持同号对应。已有 clean 按用户指令保留，本轮未核查、修改或重采。

完整任务视频 {lo:.6f}–{hi:.6f} 秒，全部严格小于 24 秒；五路 H.264、640×480、30 FPS，与深度、关节、动作和相机位姿同步，物理 dt=0.004 秒。未变速、未改 FPS、未截断任务。动作含接近、夹指推木尺、木尺推三块、退出、双臂归位开爪及末尾稳定。

NAS：/nas/ouziyi/datasets/sim_franka/ICL049_align_blocks/hard
保留各源物体、位置姿态、桌面尺寸 [1.4,1.1,.05] 与中心 [0,-.05,.74]、桌纹、12 个干扰物和源灯光。Franka 双臂、五路相机、支架及数据 schema 按指定 ICL061 配置。少量推动夹指间距覆盖见最终复盘；没有改动物体源布局。

顶层 hard 专属交付文件：
- ICL049_hard_delivery_audit.json：75 条最终目录清单、大小、关键验收及来源哈希复核；每条此前已有两次完整远端 SHA256。
- ICL049_hard_source_output_mapping.json：源与交付编号映射。
- ICL049_hard_shared_assets.tar.gz：一次去重共享任务资产与已匹配的环境资产。
- ICL049_hard_reproduction.tar.gz：code/configs/inputs/franka/hard/source/x5/hard/reports/docs/README/plan。
- ICL049_hard_SHA256SUMS.json：索引和归档 SHA256；ICL049_hard_DELIVERY.json 为最终发布完成标记。

共 {a['files']} 个 episode 文件，{a['bytes']} 字节。每条产物先在 NAS 暂存、完整哈希、原子禁止覆盖发布，再完整重读哈希，才清理本地媒体。共享任务资产 721 个去重文件、637093234 字节，本次下载 0 字节；主物体和源匹配环境资产另计。复现仍依赖指定公共 Franka 硬件、Isaac 和共享运行时，归档不含整个软件安装。

本机入口：/root/autodl-fs/ljx-f/official/ICL049_align_blocks
实际工作区：/root/autodl-tmp/ljx-f/fs_mirror/official/ICL049_align_blocks
reports/delivered_index.json、reports/nas_uploads、reports/final_delivery_audit.json 为交付依据。失败仅保留诊断/配置/必要轨迹；用户验收样片保存在 reports/sample_review。docs/hard_delivery_retrospective.md 记录实测经验，reports/final_performance_summary.json 记录可用各阶段耗时和资源回读。
''')
 lines=[f'ICL049 hard 全量交付复盘\n\n75/75 条；完整时长 {lo:.6f}–{hi:.6f} 秒；五路同步 30 FPS。clean 保留未动。\n',
 '1. 接触处理必须在原生 SimulationContext 完成初始化后打开；检查手—木尺、木尺—三块实际 PhysX 接触，并拒绝手直接碰块。物体位姿/速度 setter 只用于录制前恢复源初态，正式动作不附着、不设置物体位姿。\n',
 '2. 源桌面/灯光优先于公共默认；活动材质依赖沿输出连接网络检查，USDZ 包成员通过 Ar/ZIP 核验外包及成员。公共支架作者旧 normal map 路径采用既有 fallback，单独记录于硬件回读，不误报 NAS 任务资产缺失。\n',
 '3. 路径端点允许最多 30 个真实采集帧收敛，仍以 0.012 rad 提前结束；不通过变速/改 FPS/删任务帧满足时长。仅移除每路唯一未配对 warmup 帧，保留全部任务帧。\n',
 '4. 深度以 Zstd level 9、100 行组无损重封装；逐批比较解码数据、schema 和 metadata，再独立存储验收。episode006 实测 94.24 MB→19.01 MB，约 10.1 秒。\n',
 '5. GPU pagefault 出现后保存诊断并退役坏上下文；只重建本任务实例。持久干扰物可见性池、每源独立材质网络、Hydra waitIdle 和同步渲染用于降低场景替换风险。空闲 app.update() 未完全消除 carb 线程锁断言；episode056 起改为每源固定独立桌纹路径，清理时不再改写 shader，之后同一实例完成056–074全部19条，期间包含NAS长等待，未再出现该断言。该结果支持修复有效，但未证明内部引擎根因。\n',
 '6. NAS 隧道中断保持已验收媒体原样，传输与物理失败分别处理；发布加入有界超时和新连接探测，恢复后同一内容续传，完整双 SHA 后才清理。不修改共享隧道，不动其他任务。\n',
 '7. 系统盘至少 4 GiB、数据盘严格大于 5 GiB、FS 至少 5000 空闲 inode 才启动下一条。仅清本任务已交付成功媒体、已诊断失败媒体及无活动引用的生成纹理缓存；保留公共/他人资产、活动文件和必要审计。\n',
 '\n推动控制覆盖（保持源布局）：\n']
 for name,v in overrides.items():lines.append(f"- {name}：推动时每指目标 {v['push_finger_position_m']:.3f} m；最终恢复公共开爪值。原因：{v['reason']}\n")
 lines.append('\n实际可用阶段耗时（秒；恢复/中断周期可能缺项，近零采集时间不代表真实动作耗时）：\n')
 for k,v in summary.items():lines.append(f"- {k}: n={v['count']}, median={v['median_s']:.2f}, min={v['minimum_s']:.2f}, max={v['maximum_s']:.2f}\n")
 lines.append('\n原生日志中的场景创建/仿真启动耗时及崩溃日志摘要保存在 reports/resident_initialization_and_crash_summary.json；该耗时不包含整个应用启动和渲染预热，场景切换与物理采集未单独计时，不能将其误称为完整初始化耗时。\n')
 (T/'docs/hard_delivery_retrospective.md').write_text(''.join(lines))
 print(json.dumps({'durations':[lo,hi],'timings':summary,'overrides':list(overrides)},indent=2))
if __name__=='__main__':main()
