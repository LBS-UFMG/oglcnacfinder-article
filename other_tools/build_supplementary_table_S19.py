"""Supplementary Table S19: the acceptor exchanged.
Input: scan_exchange.csv and scan_exchange_by_study.csv (NB22 cell 18).
"""
import io

import pandas as pd

BASE = (r'../data_processed/residue_type')
TARGET = (r'../manuscript/supplementary'
          r'/table_S19_acceptor_exchange.tex')
ORDER = ['Test set', 'External studies', 'Lei 2025', 'Mouse brain 2025', 'HCC liver 2026',
         'NOTISE 2026', 'Fu 2026']
SITE = {'S sites reported by experiment': 'reported', 'S sites not reported': 'not reported',
        'T sites reported by experiment': 'reported', 'T sites not reported': 'not reported'}

both = pd.concat([pd.read_csv(f'{BASE}\\scan_exchange.csv'),
                  pd.read_csv(f'{BASE}\\scan_exchange_by_study.csv')], ignore_index=True)
assert set(both['set']) <= set(ORDER), sorted(set(both['set']) - set(ORDER))

caption = (r'\caption{What the model makes of the acceptor itself. The serine of every site was '
           r'turned into a threonine, and every threonine into a serine, with the rest of the '
           r'sequence untouched, on every serine and threonine of the test set and of the '
           r'external proteins, 589,947 residues of 3,874 proteins in all. The value is the mean '
           r'change of the logit divided by the logarithm of 2, so a positive value means the '
           r'model scores the same context higher with the new residue. Reported: residues a '
           r'study localised as sites. Not reported: the other serines and threonines of the '
           r'same proteins. The interval is the 95\% percentile interval of 2,000 resamplings of '
           r'the proteins and the p-value is two-sided from the same resamplings, corrected by '
           r'the method of Holm within each of the two tables, the eight comparisons of the sets '
           r'and the twenty of the studies. A protein reported by more than one study appears in '
           r'each of them.}')
header = (r'Set & Exchange & Site & Sites & Proteins & log2 odds ratio & 95\% interval & $p$ \\')

lines = [r'\clearpage', r'\begingroup', r'\small', r'\setlength{\tabcolsep}{4pt}',
         r'\renewcommand{\arraystretch}{1.1}', r'\begin{longtable}{lllrrrcr}',
         caption + r'\label{stab:acceptor_exchange} \\', r'\hline', header, r'\hline',
         r'\endfirsthead',
         r'\multicolumn{8}{l}{\textit{Table S19, continued}} \\', r'\hline', header, r'\hline',
         r'\endhead', r'\hline', r'\endfoot']
for name in ORDER:
    part = both[both['set'] == name]
    if part.empty:
        continue
    for _, row in part.sort_values(['exchange', 'site'],
                                   ascending=[True, False]).iterrows():
        lines.append(f"{name} & {row['exchange']} & {SITE[row['site']]} & {row['sites']:,} & "
                     f"{row['proteins']:,} & {row['log2 odds ratio']:.4f} & "
                     f"{row['ci low']:.4f} to {row['ci high']:.4f} & "
                     f"{row['p adjusted']:.4f} \\\\")
    lines.append(r'\hline')
lines += [r'\end{longtable}', r'\endgroup', '']
io.open(TARGET, 'w', encoding='utf-8').write('\n'.join(lines))
print(TARGET, 'written,', len(both), 'rows')
