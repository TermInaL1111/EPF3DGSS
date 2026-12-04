"""Build the grouped Replica NVS table from E2EGS Table 1 and the EPF archive."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean


SCENES = ('room0', 'room2', 'office0', 'office2', 'office3')
METRICS = ('psnr', 'ssim', 'lpips_alex')
PAPER_URL = 'https://arxiv.org/html/2603.14684v1#S3.T1'
# Order within each scene is PSNR, SSIM, LPIPS. E2EGS labels its own row "Ours".
PUBLISHED = {
    'EvGGS': ((17.57, .32, .68), (11.28, .31, .69), (14.34, .22, .66), (14.82, .32, .73), (15.51, .28, .68)),
    r'Event-3DGS$^{*}$': ((22.27, .84, .30), (16.39, .68, .36), (15.97, .64, .51), (18.19, .60, .48), (17.82, .84, .31)),
    'IncEventGS': ((23.54, .86, .20), (23.25, .76, .27), (26.53, .49, .44), (21.27, .76, .29), (19.21, .82, .19)),
    r'IncEventGS$^{\dagger}$': ((19.81, .83, .24), (22.58, .73, .29), (27.72, .51, .40), (24.48, .83, .26), (20.04, .85, .18)),
    'E2EGS': ((23.86, .87, .19), (23.01, .77, .26), (28.01, .52, .41), (24.86, .83, .25), (20.75, .85, .19)),
}


def epf_scores(root):
    views, hashes, checkpoints = {}, {}, set()
    overview = json.loads((root / 'comparison.json').read_bytes())
    for scene in SCENES:
        raw = (root / scene / 'results.json').read_bytes()
        data = json.loads(raw)
        frames = [row['target_frame'] for row in data['rows']]
        rows = [row['log_affine_grayscale'] for row in data['rows']]
        scores = {metric: fmean(row[metric] for row in rows) for metric in METRICS}
        stored = data['scores']['log_affine_grayscale']
        if (data['scene'] != scene or len(set(frames)) != 49 or frames != sorted(frames)
                or any(abs(scores[key] - stored[key]) > 1e-9 for key in scores)
                or overview['scenes'][scene]['epf_scores']['log_affine_grayscale'] != stored):
            raise ValueError(f'{scene}: the 49-query archive or the reported means differ')
        checkpoints.add(data['weights_sha256'])
        hashes[scene] = sha256(raw).hexdigest()
        views[scene] = scores
    if len(checkpoints) != 1:
        raise ValueError('The five scenes must share the same EPF checkpoint')
    return dict(queries_per_scene=49, artifact_sha256=hashes, checkpoint_sha256=checkpoints.pop(),
                scores=views, scene_mean={key: fmean(row[key] for row in views.values()) for key in METRICS})


def latex(epf):
    metrics = r'PSNR$\uparrow$ & SSIM$\uparrow$ & LPIPS$\downarrow$'
    body = [r'''% Requires \usepackage{booktabs,graphicx}. Add replica_e2egs.bib to your bibliography.
\begin{table*}[t]
\centering
\caption{Novel view synthesis on the five Replica scenes. Published baseline values are from Table~1 of E2EGS~\cite{kim2026e2egs}. EPF is evaluated without Replica event-data adaptation. Upstream RGB DVLT pretraining includes Replica~\cite{nvidiaDvltModelCard}. EPF predicts source poses with known source intrinsics, uses reference query poses for rendering, and scores 49 grayscale queries per scene with scene-level log-affine correction and AlexNet LPIPS. The published values use the authors' evaluation settings.}
\label{tab:replica-e2egs}
\setlength{\tabcolsep}{3pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{@{}l*{5}{rrr}@{}}
\toprule''']
    body.append('Method & ' + ' & '.join(r'\multicolumn{3}{c}{' + name + '}' for name in SCENES) + r' \\')
    body.append(' '.join(r'\cmidrule(lr){%d-%d}' % (2 + i * 3, 4 + i * 3) for i in range(len(SCENES))))
    body.append(' & ' + ' & '.join([metrics] * len(SCENES)) + r' \\' + '\n' + r'\midrule')
    for name, numbers in PUBLISHED.items():
        body.append(' & '.join([name, *(f'{value:.2f}' for scene in numbers for value in scene)]) + r' \\')
    body.append(r'\midrule')
    values = [f"{epf['scores'][scene][key]:.2f}" for scene in SCENES for key in METRICS]
    body.append(' & '.join([r'\textbf{EPF (ours, no event adaptation)}', *values]) + r' \\')
    body.append(r'''\bottomrule
\end{tabular}%
}
\par\smallskip
\begin{minipage}{\textwidth}
\footnotesize $^{*}$ Camera poses estimated with E2VID and COLMAP.
$^{\dagger}$ Random Gaussian initialization without monocular depth.
\end{minipage}
\end{table*}''')
    return '\n'.join(body) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('replica', 'tex', 'data'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    epf = epf_scores(args.replica)
    args.tex.write_text(latex(epf))
    args.data.write_text(json.dumps(dict(published_source=PAPER_URL, scene_order=SCENES, published=PUBLISHED,
                                         epf=epf), indent=2, allow_nan=False) + '\n')
