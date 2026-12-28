"""Supplementary Table S22 from calibration_bins.csv (notebook 24, cell 1)."""
import pandas as pd

SRC = r'../data_processed/calibration_external/calibration_bins.csv'
OUT = r'../manuscript/supplementary/table_S22_calibration_bins.tex'

SETS = [('Test set', 'Test set'),
        ('All studies pooled, all proteins', 'External studies pooled, all proteins'),
        ('All studies pooled, homologs removed', 'External studies pooled, homologs removed')]
BINNINGS = [('equal count', 'bins of equal count'), ('fixed edges', 'fixed edges')]
COLUMNS = 9

frame = pd.read_csv(SRC)
lines = []
for key, label in SETS:
    for binning, binning_label in BINNINGS:
        part = frame[(frame['set'] == key) & (frame['binning'] == binning)].sort_values('bin')
        lines.append(r'\multicolumn{%d}{l}{\textit{%s, %s}} \\' % (COLUMNS, label, binning_label))
        for _, row in part.iterrows():
            lines.append('%d & %.4f & %.4f & %s & %s & %s & %.4f & %.4f & %.4f to %.4f \\\\' % (
                int(row['bin']), row['from'], row['to'],
                f"{int(row['residues']):,}", f"{int(row['proteins']):,}",
                f"{int(row['reported']):,}",
                row['mean predicted'], row['observed'], row['ci low'], row['ci high']))

body = '\n'.join(lines)
header = (r'Bin & From & To & S/T & Proteins & Reported & Predicted & Observed & 95\% interval \\')
caption = ('Every bin of the calibration analysis, for the test set and the external studies pooled. '
           'Bins of equal count are the ones drawn in Supplementary Figure S18, and the fixed edges are '
           'the same residues cut at 0, the operating cut-off of 0.0821, the candidate threshold of 0.16, '
           '0.3, 0.5 and 1. From and To are the bounds of the bin, S/T its serines and threonines, '
           'Proteins the proteins contributing at least one of them, Reported the number a study reported '
           'as a site, Predicted the mean calibrated probability of the bin and Observed the share '
           'reported. The interval is the 95\\% percentile interval of Observed over 2,000 resamplings of '
           'the proteins of the set, which accounts for the dependence between the residues of one '
           'protein. A residue '
           'no study reported counts as negative although it was never shown to be unmodified, so '
           'Observed is a lower bound. The counts at the two thresholds are summarised in Supplementary '
           'Table S21.')

tex = r"""\clearpage
\begingroup
\footnotesize
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.1}
\begin{longtable}{rrrrrrrrc}
\caption{%s}\label{stab:calibration_bins} \\
\hline
%s
\hline
\endfirsthead
\multicolumn{9}{l}{\textit{Table S22, continued}} \\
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
print(f'{len(lines)} lines written')
