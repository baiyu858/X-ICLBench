import sys, json, time, pathlib, hashlib, traceback, signal
sys.path.insert(0, '/root/autodl-tmp/ljx-f')
from nas_sim_readonly import ReadOnlySFTP
ROOT = pathlib.Path(__file__).resolve().parents[1]
def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2))
def main():
    signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(TimeoutError('NAS inspection deadline')))
    signal.alarm(1800)
    start = time.monotonic()
    report = {'started_unix': time.time(), 'inventories': {}, 'errors': []}
    with ReadOnlySFTP(root='/') as c:
        for kind, base in [('x5', '/nas/ouziyi/datasets/sim/ICL061_solve_equation'), ('existing_franka', '/nas/ouziyi/datasets/sim_franka/ICL061_solve_equation')]:
            report['inventories'][kind] = {}
            for split in ['clean', 'hard']:
                path = base + '/' + split
                try:
                    listing = c.list(path, 1500)
                    report['inventories'][kind][split] = listing
                    names = [e['name'] for e in listing['entries'] if e.get('directory')]
                    print(kind, split, len(names), names, flush=True)
                    save(ROOT/'reports/current_nas_inventory.json', report)
                    selected = names[:1]
                    for name in selected:
                        ep = path + '/' + name
                        content = c.list(ep, 500)
                        save(ROOT/'source'/kind/split/name/'directory_listing.json', content)
                        for e in content['entries']:
                            allowed = {'layout.json', 'layout_source.json', 'result.json', 'dataset_manifest.json', 'validation.json', 'storage_validation.json', 'modalities.json', 'franka_config_used.yml', 'native_config_used.yml', 'scene_config_used.yml', 'independent_validation.json', 'hard_scene.json'}
                            if e['name'] in allowed and e.get('size', 0) <= 1048576:
                                dest = ROOT/'source'/kind/split/name/e['name']
                                if dest.exists() and dest.stat().st_size == e['size']: continue
                                data = c.read_bytes(ep + '/' + e['name'], 1048576)
                                dest.write_bytes(data)
                        print('read', kind, split, name, flush=True)
                except Exception as e:
                    report['errors'].append({'path': path, 'error': repr(e)})
                    print('ERROR',path,repr(e),flush=True)
                save(ROOT/'reports/current_nas_inventory.json', report)
        for path in ['/nas/ouziyi/datasets/sim/ICL061_solve_equation', '/nas/ouziyi/datasets/sim_franka/ICL061_solve_equation', '/nas/ouziyi', '/data0', '/nas/ouziyi/RoboDojo']:
            try:
                d = c.list(path, 2000)
                save(ROOT/'reports'/('listing_'+path.strip('/').replace('/','_')+'.json'), d)
                print('lookup', path, [e['name'] for e in d['entries']], flush=True)
            except Exception as e:
                report['errors'].append({'path': path, 'error': repr(e)})
    report['elapsed_s'] = time.monotonic()-start
    save(ROOT/'reports/current_nas_inventory.json', report)
if __name__ == '__main__': main()
