"""Stage evaluation-only migration; preserve trained A and existing videos."""
import ast
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parents[1]


def replace_once(path, old, new):
    value = path.read_text()
    if value.count(old) != 1:
        raise ValueError(f'Unexpected migration source: {path.name}')
    path.write_text(value.replace(old, new))
    ast.parse(path.read_text(), filename=str(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', choices=['A','B'], required=True)
    parser.add_argument('--defer-checkpoint', action='store_true')
    args = parser.parse_args()
    old = json.loads((ROOT / f'submissions/latest_formal_{args.variant}.json').read_text())
    checkpoint = Path(old['run_dir']) / 'step0400.pt'
    if not checkpoint.is_file() and not args.defer_checkpoint:
        raise FileNotFoundError('Preserve the trained400 checkpoint before migrating')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    label = f'eval_{args.variant}_amp48_' + stamp
    source = ROOT / 'snapshots' / label
    shutil.copytree(old['source'], source)
    module = source / 'experiments/physical_content_r20i9'
    guard = source / 'experiments/physical_content_r20i7/runtime.py'
    replace_once(guard, "RESOURCE_POOL = 'blk-96g'", "RESOURCE_POOL = 'amp-48g evaluation only'")
    replace_once(guard, 'MINIMUM_GIB = 90', 'MINIMUM_GIB = 44')
    replace_once(guard, "allowed = ('RTXPRO6000BLACKWELL','RTX6000BLACKWELL')",
                 "allowed = ('RTXA6000','RTX6000ADA','L40S','RTX4090')")
    replace_once(guard, "Expected one RTX6000 Blackwell with at least",
                 "Expected one authorized48GiB evaluation GPU with at least")
    # Keep the trained architecture provenance in existing manifests. Runtime
    # relocation/offload is separately recorded, rather than altering identity.
    replace_once(module / 'evaluation_inputs.py',
        "plan['model']['source'] = str(Path(__file__).resolve().parent)",
        "plan['model']['source'] = " + repr(str(Path(old['source']) / 'experiments/physical_content_r20i9')))
    sampler = module / 'sampling.py'
    replace_once(sampler,
        "    positive = model.prepare_content(evidence,text,video_times=video_times,",
        "    foundation = getattr(getattr(model, 'extractor', None), 'foundation', None)\n"
        "    if foundation is not None and mode != 'off':\n"
        "        foundation.to(noise.device)\n"
        "    positive = model.prepare_content(evidence,text,video_times=video_times,")
    replace_once(sampler, '    result = noise.clone()',
        "    # Original frozen Qwen is used only to prepare the source, never\n"
        "    # during the denoising loop. Move those unchanged weights to CPU.\n"
        "    if foundation is not None:\n"
        "        foundation.to('cpu')\n"
        "        if noise.is_cuda:\n"
        "            torch.cuda.empty_cache()\n"
        "    result = noise.clone()")
    submission = ROOT / 'submissions' / label
    submission.mkdir()
    template = json.loads(Path(old['yaml']).read_text())
    suffix = 'law-on-off' if args.variant == 'A' else 'no-law'
    template['name'] = f'ETA_20261127T1000Z__R20IT9-{args.variant}-amp48-resume-40-60-16-{suffix}'
    template['resources']['resource_pool'] = 'amp-48g'
    template['resources']['slots_per_trial'] = 1
    template['entrypoint'] = ('bash ' + str(PROJECT / 'tools/runtime_python.sh') + ' ' +
        str(module / 'evaluate_run.py') + ' --checkpoint ' + str(checkpoint) +
        ' --output ' + str(Path(old['run_dir']) / 'evaluation'))
    template['checkpoint_storage']['storage_path'] = str((submission / 'determined').relative_to('/home/liuzhirui'))
    yaml = submission / 'job.yaml'
    yaml.write_text(json.dumps(template, ensure_ascii=False, indent=2) + '\n')
    yaml.chmod(0o600)
    empty = submission / 'empty_context'
    empty.mkdir()
    record = dict(variant=args.variant,status='staged', source=str(source), yaml=str(yaml), empty_context=str(empty),
        checkpoint=str(checkpoint), run_dir=old['run_dir'], master=old['master'],
        original_experiment=old['experiment_id'], resource_pool='amp-48g', slots=1,
        source_model_unchanged=True, learned_weights_unchanged=True,
        runtime_changes=['evaluation GPU policy', 'frozen Qwen CPU residency outside source preparation'],
        output_reuse=True, user_authorized=True, created_utc=datetime.now(timezone.utc).isoformat())
    (submission / 'submission.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    (ROOT / f'submissions/latest_{args.variant}_amp_evaluation.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({key: record[key] for key in ('source','yaml','checkpoint','resource_pool')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
