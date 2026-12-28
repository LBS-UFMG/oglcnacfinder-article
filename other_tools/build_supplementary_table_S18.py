"""Supplementary Table S18: the strongest cells of the preference map, as the notebook
selected them. Input: scan_preferences_reported.csv (NB22 cell 15).
"""
import io

import pandas as pd

SOURCE = (r'../data_processed/residue_type'
          r'/scan_preferences_reported.csv')
TARGET = (r'../manuscript/supplementary'
          r'/table_S18_model_preferences.tex')

frame = pd.read_csv(SOURCE)
assert list(frame.columns) == ['direction', 'position', 'amino acid', 'log2 odds ratio',
                               'ci low', 'ci high', 'p adjusted', 'sites'], list(frame.columns)

caption = (r'\caption{The cells of the preference map of Figure 10 of the main text with '
           r'the largest effect. Every residue of the $\pm$20 window of every serine and '
           r'threonine of 100 test proteins was replaced by each of the other 19 amino acids and '
           r'the site was scored again. The value is the mean change of the logit when that amino '
           r'acid is placed at that position, measured against the mean of the twenty and divided '
           r'by the logarithm of 2, so it is a log2 odds ratio. The ten cells that raise the '
           r'prediction most and the ten that lower it most are listed, ranked by that value, '
           r'which is the rule the notebook applies. Sites: the serines and threonines behind the '
           r'cell. The interval is the 95\% percentile interval of 20,000 resamplings of the '
           r'proteins and the p-value is two-sided from the same resamplings, corrected over the '
           r'800 cells by the method of Benjamini and Hochberg. With this many sites behind each '
           r'cell, 729 of the 800 differ from the mean of their position, so the size of the '
           r'effect matters rather than its significance. The whole map is in '
           r'scan\_preferences.csv of the data record.}')
header = (r'Position & Amino acid & log2 odds ratio & 95\% interval & $p$ & Sites \\')

lines = [r'\begin{table}[htbp]', r'\centering', r'\small',
         r'\renewcommand{\arraystretch}{1.15}', caption,
         r'\label{stab:model_preferences}', r'\begin{tabular}{rlrcrr}', r'\hline', header,
         r'\hline']
for direction, part in frame.groupby('direction', sort=False):
    lines.append(r'\multicolumn{6}{l}{\textit{%s}} \\' % direction.capitalize())
    for _, row in part.iterrows():
        lines.append(f"{row['position']:+d} & {row['amino acid']} & "
                     f"{row['log2 odds ratio']:.3f} & {row['ci low']:.3f} to "
                     f"{row['ci high']:.3f} & {row['p adjusted']:.4f} & {row['sites']:,} \\\\")
    lines.append(r'\hline')
lines += [r'\end{tabular}', r'\end{table}', '']
io.open(TARGET, 'w', encoding='utf-8').write('\n'.join(lines))
print(TARGET, 'written,', len(frame), 'rows')
