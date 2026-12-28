"""Supplementary Table S20: the stratified top-k hit rate at k = 10.
Input: topk_stratified.csv (NB23 cell 4).
"""
import io

import pandas as pd

SOURCE = (r'../data_processed'
          r'/topk_stratification/topk_stratified.csv')
TARGET = (r'../manuscript/supplementary'
          r'/table_S20_topk_stratified.tex')
K = 10
SETS = {'Test set': 'Test set',
        'All studies pooled, all proteins': 'External studies pooled, all proteins',
        'All studies pooled, homologs removed':
            'External studies pooled, homologs removed'}
CONVENTIONS = {'localised only': 'localised sites only',
               'every candidate': 'every candidate ranked'}

frame = pd.read_csv(SOURCE)
frame = frame[(frame['k'] == K) & frame['set'].isin(SETS)]
assert not frame.empty

caption = (r'\caption{Top-$k$ hit rate at $k = 10$, by how many sites a protein carries and by '
           r'how many serines and threonines it offers. A protein counts as a hit when at least '
           r'one of its reported sites is among its ten highest ranked residues. Random: the '
           r'same quantity for ten residues drawn without replacement from that protein, '
           r'averaged over the proteins of the stratum, which is the baseline each stratum has '
           r'to beat. Enrichment is the hit rate divided by that baseline. The interval is the '
           r'95\% percentile interval of 2,000 resamplings of the proteins. Candidate strata are '
           r'the quartiles of the serine and threonine count within each set, so each holds a '
           r'quarter of its proteins. Two conventions are reported: the one of the manuscript, '
           r'where a serine or threonine of a modified protein whose site was reported without '
           r'single-residue localisation is left out of the ranking, and the one a user of the '
           r'web server meets, where every candidate is ranked and such a residue can take a '
           r'place among the ten without ever counting as a hit. Every value of $k$ from 1 to 20 '
           r'is in topk\_stratified.csv of the data record.}')
header = (r'Stratum & Proteins & Median S/T & Hit rate & 95\% interval & Random & Enrichment \\')

lines = [r'\clearpage', r'\begingroup', r'\small', r'\setlength{\tabcolsep}{4pt}',
         r'\renewcommand{\arraystretch}{1.1}', r'\begin{longtable}{lrrrcrr}',
         caption + r'\label{stab:topk_stratified} \\', r'\hline', header, r'\hline',
         r'\endfirsthead',
         r'\multicolumn{7}{l}{\textit{Table S20, continued}} \\', r'\hline', header, r'\hline',
         r'\endhead', r'\hline', r'\endfoot']
for name, label in SETS.items():
    for convention, convention_label in CONVENTIONS.items():
        for grouping in ('reported sites', 'candidates'):
            part = frame[(frame['set'] == name) & (frame['convention'] == convention)
                         & (frame['grouping'] == grouping)]
            if part.empty:
                continue
            lines.append(r'\multicolumn{7}{l}{\textit{%s}, %s, by %s} \\'
                         % (label, convention_label, grouping))
            for _, row in part.iterrows():
                lines.append(f"{row['stratum']} & {row['proteins']:,} & "
                             f"{row['median candidates']:.0f} & {row['hit rate']:.3f} & "
                             f"{row['ci low']:.3f} to {row['ci high']:.3f} & "
                             f"{row['random']:.3f} & {row['enrichment']:.2f} \\\\")
            lines.append(r'\hline')
lines += [r'\end{longtable}', r'\endgroup', '']
io.open(TARGET, 'w', encoding='utf-8').write('\n'.join(lines))
print(TARGET, 'written,', len(frame), 'rows')
