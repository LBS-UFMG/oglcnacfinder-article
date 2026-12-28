"""Supplementary Table S16: serines and threonines counted apart, by split and by study.
Input: counts_dataset.csv and counts_external.csv (NB22 cell 0).
"""
import io

import pandas as pd

BASE = r'../data_processed/residue_type'
TARGET = (r'../manuscript/supplementary'
          r'/table_S16_residue_counts.tex')
SPLIT_NAME = {'train': 'Training', 'val': 'Validation', 'test': 'Test'}
UNITS = ['Lei 2025', 'Mouse brain 2025', 'HCC liver 2026', 'NOTISE 2026', 'Fu 2026',
         'All studies pooled']

dataset = pd.read_csv(f'{BASE}\\counts_dataset.csv')
external = pd.read_csv(f'{BASE}\\counts_external.csv')

header = (r'Set & Residue & Reported & Not reported & Masked & Scored & Reported (\%) \\')
caption = (r'\caption{Serines and threonines counted apart, in the dataset and in the external '
           r'studies. Reported: residues a study localised as O-GlcNAc sites, the positives of '
           r'training and of evaluation. Not reported: the other serines and threonines of the '
           r'same proteins, used as negatives, which may still be modified. Masked: residues of '
           r'a modified protein whose site was reported without single-residue localisation, '
           r'left out of training and of every measure. Scored: reported plus not reported. The '
           r'last column is the share of scored residues that are reported. Performance on each '
           r'residue type is given in Supplementary Table~S17.}')


def row(name, part):
    return (f"{name} & {part['residue']} & {part['positive']:,} & {part['negative']:,} & "
            f"{part['masked']:,} & {part['unmasked']:,} & {part['positive rate (%)']:.2f} \\\\")


lines = [r'\clearpage', r'\begingroup', r'\small', r'\renewcommand{\arraystretch}{1.1}',
         r'\begin{longtable}{llrrrrr}',
         caption + r'\label{stab:residue_counts} \\', r'\hline', header, r'\hline',
         r'\endfirsthead',
         r'\multicolumn{7}{l}{\textit{Table S16, continued}} \\', r'\hline', header, r'\hline',
         r'\endhead', r'\hline', r'\endfoot',
         r'\multicolumn{7}{l}{\textit{Dataset built from the O-GlcNAcAtlas 5.0}} \\']
for split in ('train', 'val', 'test'):
    for _, part in dataset[dataset['split'] == split].iterrows():
        lines.append(row(SPLIT_NAME[split], part))
# The three splits together, which is the dataset as a whole
whole = dataset.groupby('residue', as_index=False)[['positive', 'negative', 'masked',
                                                    'unmasked']].sum()
whole['positive rate (%)'] = 100 * whole['positive'] / whole['unmasked']
for _, part in whole.iterrows():
    lines.append(row('All three splits', part))
lines.append(r'\hline')
lines.append(r'\multicolumn{7}{l}{\textit{External studies}} \\')
for unit in UNITS:
    for _, part in external[external['unit'] == unit].iterrows():
        lines.append(row(unit, part))
lines += [r'\hline', r'\end{longtable}', r'\endgroup', '']
io.open(TARGET, 'w', encoding='utf-8').write('\n'.join(lines))
print(TARGET, 'written')
