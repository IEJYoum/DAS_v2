"""DAS HTML viewer for a finished tree run: one viewer per slide_scene, written to <run>/viewer.

Inputs all come from the run folder: das_triplet/ (calls, features, centroids), request.json
(image_root + marker_patterns of the source) and das_triplet/export.json (source mask per scene;
the triplet's cellid are that mask's IDs and DAPI_X/Y are on its grid). Images are the raw
per-marker TIFFs; the viewer engine (visualization/call_visu_html_7) does display scaling.

    python -m CLASSIFIER.tree.viewer RUN_DIR [--scene S ...] [--marker M ...] [--rewrite-triplet]
or the recipe action home.classifier_tree_viewer.
"""
import json
from pathlib import Path
import sys

DAS_ROOT = Path(__file__).resolve().parents[2]
for folder in (DAS_ROOT, DAS_ROOT / 'support', DAS_ROOT / 'analysis', DAS_ROOT / 'visualization'):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))


def resolve_run(run, output_root=None):
    """A tree run folder, or run:NAME = the newest finished tree run NAME_<timestamp> under output_root
    (finished = das_triplet/export.json written). Lets one recipe forward a tree, then build its viewers."""
    import re
    from support.path_compat import resolve_native_path
    if not str(run).startswith('run:'):
        return resolve_native_path(run, must_exist=True, kind='directory')
    name = str(run)[4:]
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name) or not output_root:
        raise ValueError('run:NAME needs a plain NAME and output_root')
    root = resolve_native_path(output_root, must_exist=True, kind='directory')
    done = sorted(f for f in root.glob(f'{name}_*')
                  if re.fullmatch(r'\d{8}_\d{6}_\d{6}(_\d+)?', f.name[len(name) + 1:])
                  and (f / 'das_triplet' / 'export.json').is_file())
    if not done:
        raise ValueError(f'No finished tree run named {name} under {root}')
    return done[-1]


def build(run_dir, scenes=None, markers=None, rewrite_triplet=False, print_fn=print, per_scene=True):
    from analysis.if_progress import load_triplet_csvs
    from support.image_sources import ChannelSource, channel_source_to_json, inspect_image_source
    from support.path_compat import resolve_native_path
    from visualization import call_visu_html_7 as cvh
    run_dir = resolve_native_path(run_dir, must_exist=True, kind='directory')
    request = json.loads((run_dir / 'request.json').read_text(encoding='utf-8'))
    lock = json.loads((run_dir / 'run_lock.json').read_text(encoding='utf-8'))
    triplet = run_dir / 'das_triplet'
    export = json.loads((triplet / 'export.json').read_text(encoding='utf-8')) if (triplet / 'export.json').is_file() else {}
    if rewrite_triplet or 'source_masks' not in export:
        if not rewrite_triplet:
            raise ValueError(f'{triplet} predates the viewer-ready format (no source_masks); rerun with rewrite_triplet')
        from CLASSIFIER.tree.forward import rewrite_triplet as rewrite
        rewrite(run_dir, print_fn)
        export = json.loads((triplet / 'export.json').read_text(encoding='utf-8'))
    stem = export['stem']
    files = [triplet / f'{stem}{suffix}' for suffix in ('_df.csv', '_obs.csv', '_dfxy.csv')]
    df, obs, dfxy = load_triplet_csvs(*files)
    if not cvh.validate_standard_triplet(df, obs, dfxy):
        raise ValueError('Triplet failed the viewer preflight (see messages above)')
    all_scenes = cvh._obs_slide_scene_values(obs)
    scenes = list(scenes or all_scenes)
    if len(set(scenes)) != len(scenes) or not set(scenes) <= set(all_scenes):
        raise ValueError(f'Scenes must be distinct values of obs.slide_scene: {all_scenes}')
    source = request['sources'][0]
    image_root = resolve_native_path(source['image_root'], must_exist=True, kind='directory')
    markers = list(markers or lock['graph']['markers_used'])
    unknown = sorted(set(markers) - set(source['marker_patterns']))
    if unknown:
        raise ValueError(f'Markers without a pattern in the run source: {unknown}')
    from CLASSIFIER.adapters import one_match
    manifest, asset_inputs = {}, []
    for scene in scenes:
        mask = resolve_native_path(export['source_masks'][scene], must_exist=True, kind='file')
        sources, grids = [], {inspect_image_source(str(mask)).shape_yx}
        # Same file resolution as tree staging: scene fields ({slide}, {roi}, ...), {nuclear_filename}
        # from the mask, and wildcards; exactly one file per marker.
        spec = next((s for s in source.get('scenes', []) if s['scene_id'] == scene), {'scene_id': scene})
        spec = {**spec, 'nuclear_filename': mask.name.removeprefix('label_')}
        for marker in markers:
            path = one_match(image_root, source['marker_patterns'][marker], spec)
            asset_inputs.append(str(path))
            info = inspect_image_source(str(path))
            if info.channel_count != 1 or len(info.shape_yx) != 2:
                raise ValueError(f'Expected a single-channel 2D image: {path}')
            grids.add(info.shape_yx)
            sources.append(channel_source_to_json(ChannelSource(path=str(path), marker=marker)))
        if len(grids) != 1:
            raise ValueError(f'{scene}: images and mask are on different grids {sorted(grids)}')
        manifest[scene] = {'slide_scene': scene, 'tiffs': [], 'channel_sources': sources,
                           'source_paths': [s['path'] for s in sources], 'segmentation_tif': str(mask)}
        print_fn(f'{scene}: {len(markers)} markers + mask on grid {grids.pop()}')
    cvh.validate_slide_scene_manifest(manifest)
    df, obs, dfxy = cvh.filter_tables_to_slide_scenes(df, obs, dfxy, scenes)
    out_root = run_dir / 'viewer'
    context = {'data_folder': str(triplet), 'build_folder': str(triplet), 'dataset_stem': stem,
               'viewer_root': str(out_root), 'figure_folder': '', 'segmentation_roots': [],
               '_viewer_asset_inputs': asset_inputs,
               'per_slide_scene_viewers': per_scene}
    mailbox = {'mailbox_dir': str(out_root / '_roi_mailbox'), 'patch_file_name': 'ifa_roi_patch.csv',
               'writer_url': 'http://127.0.0.1:38765/ifa_roi_patch'}
    print_fn(f"Building {'one viewer per scene' if per_scene else 'one viewer for all scenes'} "
             f'({len(scenes)} scenes) into {out_root}')
    result = cvh.build_viewer_run(df, obs, dfxy, manifest, context, roi_mailbox=mailbox,
                                  run_options={'per_slide_scene_viewers': per_scene})
    runs = result.get('runs', [result])
    failed = [r for r in runs if r.get('status') != 'ready']
    if failed:
        raise RuntimeError(f'Viewer build failed: {[r.get("errors") for r in failed]}')
    for run in runs:
        data = json.loads((Path(run['run_dir']) / 'viewer_data.json').read_text(encoding='utf-8'))
        for scene, report in data['feature_status']['subsets']['overlay_backend']['scenes'].items():
            if report.get('status') != 'ready' or report.get('matched_id_fraction', 0) < 0.99:
                raise RuntimeError(f'{scene}: mask/obs cell IDs matched {report.get("matched_id_fraction")}: {report}')
            print_fn(f'{scene}: mask ID match {report["matched_id_fraction"]:.1%} | {run["html_path"]}')
    summary = {'triplet': [str(f) for f in files], 'markers': markers, 'scenes': scenes,
               'viewers': [{'run_dir': r['run_dir'], 'html': r['html_path']} for r in runs]}
    name = 'viewers.json' if per_scene else 'viewers_all_scenes.json'
    (out_root / name).write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


def recipe_step(state, run=None, scenes=None, markers=None, rewrite_triplet=None, per_scene=None, output_root=None):
    """home.classifier_tree_viewer: per-scene DAS viewers for a finished tree run."""
    from support import io_adapter as io
    from support import recipe_v0 as recipe
    run = recipe.ask('run', run)
    output_root = recipe.ask('output_root', output_root) if output_root is not None else None
    scenes = recipe.ask('scenes', scenes) if scenes is not None else None
    markers = recipe.ask('markers', markers) if markers is not None else None
    rewrite_triplet = recipe.ask('rewrite_triplet', rewrite_triplet) if rewrite_triplet is not None else False
    per_scene = recipe.ask('per_scene', per_scene) if per_scene is not None else 'y'
    if recipe.collecting():
        return state
    flag = rewrite_triplet == 'y'
    summary = build(resolve_run(run, output_root), scenes or None, markers or None, flag, io.iprint,
                    per_scene=per_scene == 'y')
    owner = recipe.current_step()
    if owner is not None:
        owner.outputs.extend(v['html'] for v in summary['viewers'])
    return state


def cli():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run_dir')
    parser.add_argument('--scene', action='append', help='exact slide_scene; repeatable (default all)')
    parser.add_argument('--marker', action='append', help='marker to show; repeatable (default the run panel)')
    parser.add_argument('--rewrite-triplet', action='store_true', help='re-export das_triplet first (old runs)')
    parser.add_argument('--all-scenes', action='store_true', help='one viewer holding every scene (default: one per scene)')
    args = parser.parse_args()
    build(args.run_dir, args.scene, args.marker, args.rewrite_triplet, per_scene=not args.all_scenes)


if __name__ == '__main__':
    cli()
