"""Verify the archive and materialize a separate, path-relocated research run."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

repo = Path(__file__).resolve().parent
old = '/home/ivy/robotics'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(work):
    models = json.loads((repo / 'MODEL_MANIFEST.json').read_bytes())
    robot = models['formal_scene_include_0']['source']
    def relocate(text):
        return text.replace(robot, old+'/robot.xml').replace(old, work.as_posix())

    shutil.copytree(repo/'frozen', work)
    project = work/'experiments/c4_cross_wbc'
    manifest = project/'adapt_lower_replacement_v1/CANDIDATES.json'
    for f in work.rglob('*'):
        if f.suffix in ('.py', '.xml') or f.name.endswith('.metadata.json') or f == manifest:
            f.write_bytes(relocate(f.read_bytes().decode()).encode())
    data = json.loads(manifest.read_bytes())
    shared = data['shared_frozen']
    observer = shared['native_observer_model']
    adapter = Path(shared['adapter_source']['path'])
    adapter.write_bytes(adapter.read_bytes().replace(observer['sha256'].encode(), digest(observer['path']).encode()))
    for key, entry in {**shared, **data['candidates']['plus1500']['files']}.items():
        if key in ('adapter_source','native_observer_model','formal_scene','formal_scene_include_0',
                   'continuous_runner_reference','export_metadata'):
            entry['sha256'] = digest(entry['path'])
    manifest.write_bytes(json.dumps(data, indent=2).encode())
    identity = manifest.parent/'freeze/CANDIDATES.sha256'
    identity.parent.mkdir(exist_ok=True)
    identity.write_text(digest(manifest)+'  CANDIDATES.json\n')
    return project


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path, nargs='?')
    args = parser.parse_args()
    for line in (repo/'SHA256SUMS').read_text().splitlines():
        expected, name = line.split('  ', 1)
        if digest(repo/name) != expected:
            raise ValueError('Archive mismatch: '+name)
    print('Archive verified', flush=True)
    if not args.output:
        return
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    project = prepare(out/'work')
    dest = project/'results/fig3_finish_v1/nominal'
    cmd = [sys.executable, '-B', 'fig3_finish_v1/run_q2_simplified.py', '--candidate', 'plus1500',
           '--scope', 'full', '--seed', '7401', '--max-seconds', '240', '--push-limit-s', '30',
           '--long-rear-stop-coast-m', '0.21449863733997532', '--right-stop-coast-m', '0.2272624700607101',
           '--no-video', '--out', str(dest)]
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONUTF8='1')
    with (out/'stdout.log').open('wb') as log:
        subprocess.run(cmd, cwd=project, env=env, stdout=log, check=True)
    result = json.loads((dest/'CONTINUOUS_FIG3_RESULT.json').read_bytes())
    hashes = json.loads((repo/'evidence/reproduced_sha256.json').read_bytes())
    print(dest, result['status'], result['simulation_time_s'], result['final_box_pose_xy_yaw'])
    for name in ['trace_200hz.csv','contacts_200hz.jsonl','frames.npz']:
        print(name, 'byte match:', digest(dest/name) == hashes[name])
    if not (result['full_fig3_completed'] and result['original_path_quality_pass']):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
