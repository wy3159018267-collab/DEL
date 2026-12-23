from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

from assemble_paired_contact_and_pose_20261111 import (
    COLD, CRYSTAL, DEL, INK, MUTED, POSE_ROOT, TARGET_NAMES, WORK,
    contact_colormap, paired_images,
)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/正文图_九靶点接触与共晶_纵版_2026-11-12'
WIDTH_MM, HEIGHT_MM = 180, 220


def text(fig, x, y, label, **style):
    return fig.text(x / WIDTH_MM, 1 - y / HEIGHT_MM, label, va='top', **style)


def rect(x, y, width, height):
    return [x / WIDTH_MM, 1 - (y + height) / HEIGHT_MM, width / WIDTH_MM, height / HEIGHT_MM]


def coverage_values(fig, x, y, metrics):
    text(fig, x - 2.2, y, f'{metrics["Cold_reference_overlap"] * 100:.1f}',
         ha='right', fontsize=8.4, color=COLD)
    text(fig, x, y, '→', ha='center', fontsize=8.1, color=MUTED)
    text(fig, x + 2.2, y, f'{metrics["DEL_reference_overlap"] * 100:.1f}',
         fontsize=8.4, fontweight='bold', color=DEL)


def main():
    cases = json.loads((POSE_ROOT / 'selected_protocol.json').read_text(encoding='utf-8'))['cases']
    assert len(cases) == 9 and len({case['title'] for case in cases}) == 9
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'Arial', 'pdf.fonttype': 42, 'savefig.facecolor': 'white'})
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), facecolor='white')

    text(fig, 4, 3.1, 'A  Residue contact changes', fontsize=11, fontweight='bold', color=INK)
    text(fig, 4, 8.4, 'Pooled poses across models', fontsize=7.5, color=MUTED)
    bar = fig.add_axes(rect(104, 4.6, 72, 1.9))
    mappable = matplotlib.cm.ScalarMappable(norm=Normalize(-35, 35), cmap=contact_colormap())
    colorbar = fig.colorbar(mappable, cax=bar, orientation='horizontal', ticks=[-35, -20, 0, 20, 35])
    colorbar.ax.tick_params(labelsize=7.0, length=2, pad=1.0)
    colorbar.outline.set_linewidth(.45)
    text(fig, 140, 11.4, 'DEL − Cold (percentage points)', ha='center', fontsize=7.1, color=MUTED)

    divider_y = 103.0
    fig.add_artist(Line2D([4 / WIDTH_MM, 176 / WIDTH_MM], [1 - divider_y / HEIGHT_MM] * 2,
                         transform=fig.transFigure, color='#D9E0E6', lw=.55))
    text(fig, 4, 105.7, 'B  Co-crystal pose overlays', fontsize=11, fontweight='bold', color=INK)
    text(fig, 4, 111.0, 'One selected model per target', fontsize=7.5, color=MUTED)
    handles = [Line2D([0], [0], color=color, lw=2, label=label) for color, label in
               [(CRYSTAL, 'Co-crystal'), ('#E47D30', 'Cold'), ('#1972B5', 'DEL')]]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(140 / WIDTH_MM, 1 - 105.5 / HEIGHT_MM),
               borderaxespad=0, frameon=False, ncol=3, columnspacing=1.45, fontsize=7.7)
    text(fig, 140, 111.8, 'Co-crystal coverage within 2 Å (%)', ha='center', fontsize=7.1, color=MUTED)

    margin, gap = 7, 4.8
    cell_width = (WIDTH_MM - 2 * margin - 2 * gap) / 3
    for index, case in enumerate(cases):
        row, column = divmod(index, 3)
        x = margin + column * (cell_width + gap)
        center = x + cell_width / 2
        receptor = case['jobid'].rsplit('_', 1)[0]
        directory = WORK / receptor
        render = json.loads((directory / 'render.json').read_text(encoding='utf-8'))
        assert render['jobid'] == case['jobid'] and render['source_receptors_identical']
        target = TARGET_NAMES.get(case['title'], case['title'])
        contact_y = 16.0 + row * 28.3
        overlay_y = 117.2 + row * 31.0
        contact_name = 'DDR1' if case['title'] == 'DDR1' else target
        for y, label, image in zip((contact_y, overlay_y), (contact_name, target), paired_images(directory)):
            text(fig, center, y, label, ha='center', fontsize=8.5, fontweight='bold', color=INK)
            ax = fig.add_axes(rect(x, y + 3.4, cell_width, 22.5))
            ax.imshow(image, interpolation='antialiased')
            ax.set_axis_off()
        coverage_values(fig, center, overlay_y + 26.3, case['display_metrics'])

    text(fig, 4, 212.0, 'For each target, panels A and B use the same view and scale.', fontsize=6.8, color=MUTED)
    text(fig, 4, 215.4, '* BRD4-BD2 poses are incomplete.  † DDR1 contact Jaccard decreased despite a small spatial improvement.',
         fontsize=6.8, color=MUTED)

    basename = 'Nine_targets_contact_and_crystal_vertical'
    fig.savefig(OUT / f'{basename}.pdf')
    fig.savefig(OUT / f'{basename}.png', dpi=600)
    fig.savefig(OUT / '预览.png', dpi=175)
    plt.close(fig)
    print(f'Exported {len(cases)} matched target pairs at {WIDTH_MM} × {HEIGHT_MM} mm.', flush=True)


if __name__ == '__main__':
    main()
