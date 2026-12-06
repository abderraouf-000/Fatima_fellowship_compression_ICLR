"""Plot only the complete, checksum-verified local Qwen results package.

No model loading, generated-program execution, installation or cloud calls.
Run after consolidate_results, never against pending or hypothetical results.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from replication.consolidate_results import (
    METHOD_LABELS, configuration_table, validate_complete_report,
)
from replication.protocol import COMMIT, DATASETS, METHODS, MODEL, MODEL_REVISION, SEEDS, inventory


PANELS = (
    ('humaneval', 'pass@1', 'HumanEval', 'pass@1', 164),
    ('mbpp', 'pass_at_1', 'MBPP', 'pass@1', 500),
    ('gsm8k', 'exact_match,strict-match', 'GSM8K', 'strict match', 1319),
    ('minerva_math500', 'math_verify,none', 'Math500', 'math_verify', 500),
    ('mathqa', 'acc,none', 'MathQA', 'accuracy', 2985),
)
COLORS = {'replaceablity_only_score': '#4C72B0', 'reap_score': '#C44E52', 'least_frequency': '#DD8452'}
CALIBRATION_TITLES = {'codealpaca': 'CodeAlpaca calibration', 'tulu_math': 'Tulu math calibration', 'mixture': 'Mixed calibration'}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_final(path):
    path = Path(path).resolve()
    if path.name != 'final_results.json':
        raise ValueError('Use the consolidated final_results.json, not a live or partial snapshot')
    raw = path.read_bytes()
    checksums = json.loads((path.parent / 'SHA256SUMS.json').read_text())
    expected = checksums.get('files', {}).get(path.name)
    if checksums.get('algorithm') != 'sha256' or expected != {'sha256': sha(raw), 'bytes': len(raw)}:
        raise ValueError('Final results checksum mismatch')
    final = json.loads(raw)
    scope = final.get('scope', {})
    required = {'model': MODEL, 'model_revision': MODEL_REVISION, 'scientific_source_commit': COMMIT,
                'pruning_ratio': 0.5, 'configurations': 18, 'evaluations': 90,
                'calibrations': list(DATASETS), 'seeds': list(SEEDS), 'methods': list(METHODS)}
    if final.get('status') != 'complete_verified' or any(scope.get(k) != v for k, v in required.items()):
        raise ValueError('Plotting requires the complete verified 90-evaluation study')
    validate_complete_report({'expected_evaluations': 90, 'graded': 90, 'results': final['results']}, inventory())
    if final.get('configuration_table_percent') != configuration_table(final['results']):
        raise ValueError('Final table and exact per-evaluation scores disagree')
    return final, sha(raw)


def render(final_path, output_dir=None):
    final_path = Path(final_path).resolve()
    final, input_sha256 = read_final(final_path)
    output_dir = Path(output_dir).resolve() if output_dir else final_path.parent / 'figures'
    if output_dir.exists():
        raise FileExistsError('Figure directory already exists; refusing overwrite: ' + str(output_dir))
    if not output_dir.is_relative_to(final_path.parent):
        raise ValueError('Keep figures in a fresh directory inside the final results package')

    # Matplotlib is an existing local dependency; never attempt installation.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    lookup = {(r['calibration'], r['seed'], r['method'], r['task']): r for r in final['results']}
    figure, axes = plt.subplots(5, 3, figsize=(13.8, 15.8), sharex=True, sharey=True)
    figure.patch.set_facecolor('white')
    figure.subplots_adjust(left=0.105, right=0.985, top=0.885, bottom=0.09, hspace=0.39, wspace=0.14)
    figure.suptitle('Qwen3-30B-A3B · 50% expert pruning', x=0.545, y=0.978, fontsize=20, fontweight='bold')
    figure.text(0.545, 0.950, 'Full evaluation splits · calibration seeds 1005 and 1006', ha='center', fontsize=12, color='#444444')
    handles = [Patch(facecolor=COLORS[method], label=METHOD_LABELS[method]) for method in METHODS]
    figure.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.545, 0.936), ncol=3,
                  frameon=False, fontsize=12, handlelength=1.6, columnspacing=2.8)

    for row_index, (task, metric, task_label, metric_label, count) in enumerate(PANELS):
        for column_index, calibration in enumerate(DATASETS):
            axis = axes[row_index, column_index]
            axis.set_facecolor('white')
            axis.set_ylim(0, 100)
            axis.set_yticks([0, 20, 40, 60, 80, 100])
            axis.grid(axis='y', color='#E6E6E6', linewidth=0.75, zorder=0)
            axis.set_axisbelow(True)
            for spine in ('top', 'right'):
                axis.spines[spine].set_visible(False)
            for spine in ('left', 'bottom'):
                axis.spines[spine].set_color('#777777')
                axis.spines[spine].set_linewidth(0.7)
            axis.tick_params(axis='both', labelsize=9, length=3, color='#777777')
            axis.tick_params(axis='x', labelbottom=True)
            axis.set_xticks([0, 1], [f'Seed {seed}' for seed in SEEDS])
            axis.set_xlim(-0.5, 1.5)
            if row_index == 0:
                axis.set_title(CALIBRATION_TITLES[calibration], fontsize=12.5, fontweight='bold', pad=14)
            if column_index == 0:
                axis.set_ylabel(f'{task_label} · {metric_label}\nScore (%) · n = {count:,}', fontsize=10, labelpad=10)
            for method_index, method in enumerate(METHODS):
                positions = [seed_index + (method_index - 1) * 0.235 for seed_index in range(2)]
                values = [100.0 * lookup[(calibration, seed, method, task)]['metrics'][metric] for seed in SEEDS]
                bars = axis.bar(positions, values, width=0.215, color=COLORS[method], linewidth=0,
                                label=METHOD_LABELS[method], zorder=3)
                for bar, value in zip(bars, values):
                    # Seed-level values are shown directly; no inferred error bars.
                    axis.text(bar.get_x() + bar.get_width() / 2, min(value + 1.4, 98.7),
                              f'{value:.1f}', ha='center', va='bottom', fontsize=8.2,
                              color='#333333', clip_on=False)

    figure.text(0.105, 0.052,
                'Main metrics: HumanEval/MBPP pass@1; GSM8K strict match; Math500 math_verify; MathQA accuracy.',
                ha='left', fontsize=10, color='#444444')
    figure.text(0.105, 0.034,
                'Each bar is one seed on the full split. Alternative official metrics and unrounded scores remain in results.csv and final_results.json.',
                ha='left', fontsize=9, color='#555555')
    figure.text(0.105, 0.017,
                'Mixed calibration: Alpaca 30% / GSM8K 35% / CodeAlpaca 35%. Each setup uses 512 calibration blocks of 1,028 tokens.',
                ha='left', fontsize=9, color='#555555')

    # Publish only after all real input values have been resolved successfully.
    output_dir.mkdir(parents=False, exist_ok=False)
    png = output_dir / 'qwen_two_seed_full_results.png'
    pdf = output_dir / 'qwen_two_seed_full_results.pdf'
    try:
        figure.savefig(png, dpi=220, facecolor='white', metadata={'Title': 'Qwen3-30B-A3B full two-seed results at 50% pruning'})
        figure.savefig(pdf, facecolor='white', metadata={'Title': 'Qwen3-30B-A3B full two-seed results at 50% pruning',
                                                       'Subject': 'Verified full-split results for 18 configurations and 90 evaluations'})
    finally:
        plt.close(figure)
    readme = output_dir / 'README.txt'
    description = (
        'Qwen3-30B-A3B — full two-seed results, 50% expert pruning\n\n'
        'The figure contains five benchmark rows and three calibration columns.\n'
        'Each panel shows seeds 1005 and 1006 separately for Replaceability (blue),\n'
        'REAP (red) and Frequency (orange). Every panel uses a 0–100% score axis.\n'
        'Labels show one decimal place; the consolidated JSON retains exact fractions.\n\n'
        'Displayed official metrics and full evaluation counts:\n'
        '- HumanEval pass@1: 164 questions\n'
        '- MBPP pass@1: 500 questions\n'
        '- GSM8K strict match: 1,319 questions\n'
        '- Math500 math_verify: 500 questions\n'
        '- MathQA accuracy: 2,985 questions\n\n'
        'GSM8K flexible extraction, Math500 exact match and MathQA normalized\n'
        'accuracy are retained in the eight-metric results.csv alongside the main metrics.\n'
        'Bars are individual seed results, not averages or uncertainty estimates.\n'
        'Only actual complete verified results are included. This study has no\n'
        'unpruned baseline or 25% pruning condition. No generated program was\n'
        'executed while making the figure.\n\n'
        f'Input: {final_path}\nInput SHA256: {input_sha256}\n'
    )
    with readme.open('x') as handle:
        handle.write(description)
    manifest = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(), 'status': 'rendered_pending_visual_inspection',
        'input_file': str(final_path), 'input_sha256': input_sha256,
        'plot_source_sha256': sha(Path(__file__).read_bytes()), 'matplotlib_version': matplotlib.__version__,
        'plotted_evaluations': 90, 'panels': 15, 'seed_values_per_panel': 6,
        'metric_selection': {task: metric for task, metric, _, _, _ in PANELS},
        'files': {path.name: {'sha256': sha(path.read_bytes()), 'bytes': path.stat().st_size} for path in (png, pdf, readme)},
        'no_pretrained_inference_or_generated_program_execution': True,
    }
    with (output_dir / 'figure_manifest.json').open('x') as handle:
        json.dump(manifest, handle, indent=2)
        handle.write('\n')
    return {'output_dir': str(output_dir), 'files': list(manifest['files']) + ['figure_manifest.json'],
            'status': 'rendered_pending_visual_inspection'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('final_results', type=Path)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    print(json.dumps(render(args.final_results, args.output_dir), indent=2))


if __name__ == '__main__':
    main()
