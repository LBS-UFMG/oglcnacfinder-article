"""Supplementary Table S17: performance of O-GlcNAcFinder on serines and on threonines.
Input: by_residue.csv (NB22 cell 10).
"""
import io

import pandas as pd

SOURCE = (r'../data_processed/residue_type'
          r'/by_residue.csv')
TARGET = (r'../manuscript/supplementary'
          r'/table_S17_by_residue.tex')
UNITS = ['Test set', 'Lei 2025', 'Mouse brain 2025', 'HCC liver 2026', 'NOTISE 2026', 'Fu 2026',
         'All studies pooled']
METRICS = ['AUROC', 'AUPRC', 'MCC', 'SN', 'SP', 'PPV', 'ACC']
FULL = {'SN': 'Sensitivity', 'SP': 'Specificity', 'PPV': 'Precision', 'ACC': 'Accuracy'}

frame = pd.read_csv(SOURCE)
assert set(frame['unit']) == set(UNITS), sorted(set(frame['unit']))


def marked(serine, threonine, p):
    """Bold the higher of the two, with a dagger when the difference survives correction."""
    dagger = '$^\\dagger$' if p < 0.05 else ''
    if round(serine, 4) == round(threonine, 4):
        return f'{serine:.3f}', f'{threonine:.3f}'
    if serine > threonine:
        return r'\textbf{%.3f}%s' % (serine, dagger), f'{threonine:.3f}'
    return f'{serine:.3f}', r'\textbf{%.3f}%s' % (threonine, dagger)


header = (r'Metric & Serines & Threonines & Difference & 95\% interval & $p$ \\')
caption = (r'\caption{Performance of O-GlcNAcFinder on serines and on threonines, measured apart '
           r'on the same proteins. Difference is the value on serines minus the value on '
           r'threonines. The interval is the 95\% percentile interval of 2,000 bootstrap '
           r'resamplings of the proteins, and the p-value is two-sided from the same '
           r'resamplings, corrected by the method of Holm within the seven sets of each metric. '
           r'The higher of the two values is in bold, and a dagger marks a difference with '
           r'$p < 0.05$ after correction. MCC, sensitivity, specificity, precision and accuracy '
           r'use the validation cut-off of O-GlcNAcFinder. Masked residues are left out. The '
           r'number of serines, threonines and reported sites of each set is given in '
           r'Supplementary Table~S16.}')

lines = [r'\clearpage', r'\begingroup', r'\small', r'\renewcommand{\arraystretch}{1.1}',
         r'\begin{longtable}{lrrrcr}',
         caption + r'\label{stab:by_residue} \\', r'\hline', header, r'\hline', r'\endfirsthead',
         r'\multicolumn{6}{l}{\textit{Table S17, continued}} \\', r'\hline', header, r'\hline',
         r'\endhead', r'\hline', r'\endfoot']
for unit in UNITS:
    part = frame[frame['unit'] == unit].set_index('metric')
    first = part.iloc[0]
    lines.append(r'\multicolumn{6}{l}{\textit{%s}, %d proteins, %s serines and %s threonines, '
                 r'%s and %s of them reported} \\'
                 % (unit, first['proteins'], f"{first['serines']:,}",
                    f"{first['threonines']:,}", f"{first['positive S']:,}",
                    f"{first['positive T']:,}"))
    for metric in METRICS:
        row = part.loc[metric]
        serine, threonine = marked(row['S'], row['T'], row['p adjusted'])
        lines.append(f"{FULL.get(metric, metric)} & {serine} & {threonine} & "
                     f"{row['difference']:.3f} & {row['ci low']:.3f} to {row['ci high']:.3f} & "
                     f"{row['p adjusted']:.3f} \\\\")
    lines.append(r'\hline')
lines += [r'\end{longtable}', r'\endgroup', '']
io.open(TARGET, 'w', encoding='utf-8').write('\n'.join(lines))
print(TARGET, 'written,', len(frame), 'rows read')
