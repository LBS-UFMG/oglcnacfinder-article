"""Supplementary Table S24 from bootstrap_external.csv (notebook 21, cell 4)."""
import pandas as pd

SRC = r'../data_processed/external_validation/bootstrap_external.csv'
OUT = r'../manuscript/supplementary/table_S24_pooled_without_fly.tex'

NAME = {'LM-OGlcNAc-Site': 'LM-OGlcNAc-Site',
        'O-GlcNAcPRED-DL': 'O-GlcNAcPRED-DL',
        'Stack-OglyPred-PLM': 'Stack-OglyPred-PLM',
        'RNN-[600,75] (Seber)': 'RNN-[600,75]',
        'RNN-225 (Seber and Braatz)': 'RNN-225',
        'BSB 2025 (Arcanjo et al.)': 'Arcanjo et al. (2025)'}
ORDER = ['LM-OGlcNAc-Site', 'O-GlcNAcPRED-DL', 'RNN-[600,75] (Seber)',
         'RNN-225 (Seber and Braatz)', 'Stack-OglyPred-PLM', 'BSB 2025 (Arcanjo et al.)']
UNITS = [('All studies pooled', 'All five'),
         ('All studies pooled without Lei 2025', 'Without Lei 2025')]
SUBSET = 'proteins neither model had seen'
METRICS = ['AUROC', 'AUPRC', 'MCC']

frame = pd.read_csv(SRC)
frame = frame[frame['subset'] == SUBSET]

lines, counted = [], 0
for metric in METRICS:
    lines.append(r'\multicolumn{9}{l}{\textit{%s}} \\' % metric)
    for tool in ORDER:
        for unit, label in UNITS:
            row = frame[(frame['tool'] == tool) & (frame['unit'] == unit)
                        & (frame['metric'] == metric)]
            assert len(row) == 1, (tool, unit, metric, len(row))
            row = row.iloc[0]
            dagger = r'$^\dagger$' if row['p adjusted'] < 0.05 else ''
            higher = row['ours'] > row['tool value']
            counted += int(higher)
            ours = (r'\textbf{%.3f}%s' % (row['ours'], dagger)) if higher else '%.3f' % row['ours']
            other = '%.3f' % row['tool value'] if higher else r'\textbf{%.3f}%s' % (
                row['tool value'], dagger)
            lines.append('%s & %s & %s & %s & %s & %+.3f & %.3f to %.3f & %.3f \\\\' % (
                NAME[tool], label, f"{int(row['proteins']):,}", f"{int(row['positive']):,}",
                other + ' & ' + ours, row['difference'], row['ci low'], row['ci high'],
                row['p adjusted']))

print('pairs where O-GlcNAcFinder is higher:', counted, 'of', len(METRICS) * len(ORDER) * len(UNITS))
body = '\n'.join(lines)
header = (r'Tool & Studies & Proteins & Positive & Other tool & O-GlcNAcFinder & Difference & '
          r'95\% interval & $p$ \\')
caption = ('The pooled external comparison without the study of \\citet{lei_quantitative_2025}. Each tool '
           'is compared with O-GlcNAcFinder on the proteins neither model had seen, first on all five '
           'studies pooled and then on the same set with the proteins reported only by '
           '\\citet{lei_quantitative_2025} left out. The pooled set was rebuilt from the four other '
           'studies by the procedure that builds it from all five, with the same filter and the same '
           'scores, so O-GlcNAcFinder is scored on the same residues as the tool in each row and its '
           'value differs between rows. Difference is O-GlcNAcFinder minus the other tool. The interval '
           'is the 95\\% percentile interval of 2,000 bootstrap resamplings of the proteins, and the '
           'p-value is two-sided from the same resamplings, corrected by the method of Holm within the '
           'comparisons of each metric and set. The higher value of each pair is in bold, and a dagger '
           'marks a difference with $p < 0.05$ after correction. MCC uses each tool\'s own cut-off and '
           'the validation cut-off of O-GlcNAcFinder.')

tex = r"""\clearpage
\begingroup
\footnotesize
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.1}
\begin{longtable}{llrrrrrcr}
\caption{%s}\label{stab:pooled_without_fly} \\
\hline
%s
\hline
\endfirsthead
\multicolumn{9}{l}{\textit{Table S24, continued}} \\
\hline
%s
\hline
\endhead
\hline
\endfoot
%s
\end{longtable}
\endgroup
""" % (caption, header, header, body)

with open(OUT, 'w', encoding='utf-8') as handle:
    handle.write(tex)
print('written')
