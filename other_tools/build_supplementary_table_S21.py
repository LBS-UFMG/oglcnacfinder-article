"""Supplementary Table S21 from counts_by_set.csv (notebook 24, cell 0)."""
import pandas as pd

SRC = r'../data_processed/calibration_external/counts_by_set.csv'
OUT = r'../manuscript/supplementary/table_S21_calibration_counts.tex'

frame = pd.read_csv(SRC)


def split(name):
    if ', ' not in name:
        return name, 'all'
    study, variant = name.split(', ', 1)
    return study, 'all' if variant == 'all proteins' else 'homologs removed'


rows = []
for _, row in frame.iterrows():
    study, variant = split(row['set'])
    rows.append('%s & %s & %s & %s & %s & %.2f & %s & %.2f & %s & %.2f \\\\' % (
        study, variant,
        f"{int(row['proteins']):,}", f"{int(row['residues']):,}",
        f"{int(row['reported']):,}", row['reported rate (%)'],
        f"{int(row['residues >= 0.0821']):,}", row['reported among them (%)'],
        f"{int(row['residues >= 0.16']):,}", row['reported among those (%)']))

body = '\n'.join(rows)
caption = ('Residues of each set above the two thresholds of O-GlcNAcFinder. For every set used in the '
           'calibration analysis, the table gives its proteins, its serines and threonines, the number of '
           'them a study reported as a site and that number as a percentage, then the same reading '
           'restricted to the residues at or above the operating cut-off of 0.0821 and at or above the '
           'threshold of 0.16 above which the web server marks a residue as a candidate. Homologs removed '
           'means the proteins of 30\\% or more identity to the training or validation proteins of '
           'O-GlcNAcFinder were left out. A residue no study reported counts as negative although it was '
           'never shown to be unmodified, so every percentage is a lower bound. The bins behind these '
           'counts are in Supplementary Table S22 and in Supplementary Figure S18.')

tex = r"""\begin{table}[htbp]
\footnotesize
\setlength{\tabcolsep}{3pt}
\centering
\caption{%s}
\label{stab:calibration_counts}
\begin{tabular}{llrrrrrrrr}
\hline
 &  &  &  &  &  & \multicolumn{2}{c}{At or above 0.0821} & \multicolumn{2}{c}{At or above 0.16} \\
\cline{7-8} \cline{9-10}
Study & Set & Proteins & S/T & Reported & \%% & S/T & Reported \%% & S/T & Reported \%% \\
\hline
%s
\hline
\end{tabular}
\end{table}
""" % (caption, body)

with open(OUT, 'w', encoding='utf-8') as handle:
    handle.write(tex)
print(tex)
