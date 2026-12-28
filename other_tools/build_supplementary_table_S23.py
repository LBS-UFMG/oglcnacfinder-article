"""Supplementary Table S23 from calibration_summary.csv and calibration_summary_localised.csv
(notebook 24, cells 1 and 3)."""
import pandas as pd

DIR = r'../data_processed/calibration_external'
OUT = r'../manuscript/supplementary/table_S23_calibration_agreement.tex'

every = pd.read_csv(f'{DIR}/calibration_summary.csv')
localised = pd.read_csv(f'{DIR}/calibration_summary_localised.csv')
every = every[every['binning'] == 'equal count'].set_index('set')
localised = localised[localised['binning'] == 'equal count'].set_index('set')

assert (every['mean absolute difference'] - pd.read_csv(f'{DIR}/calibration_summary.csv').pipe(
    lambda f: f[f['binning'] == 'fixed edges'].set_index('set'))['mean absolute difference']
        ).abs().max() < 5e-4


def split(name):
    if ', ' not in name:
        return name, 'all'
    study, variant = name.split(', ', 1)
    return study, 'all' if variant == 'all proteins' else 'homologs removed'


rows = []
for name in every.index:
    study, variant = split(name)
    a, b = every.loc[name], localised.loc[name]
    rows.append('%s & %s & %.4f & %.4f to %.4f & %.4f & %.4f to %.4f \\\\' % (
        study, variant, a['mean absolute difference'], a['ci low'], a['ci high'],
        b['mean absolute difference'], b['ci low'], b['ci high']))

body = '\n'.join(rows)
caption = ('Agreement between the calibrated probability and the share of residues reported as sites. '
           'For each set, the value is the mean absolute difference between the two, over the 10 bins of '
           'equal count, weighted by the residues of a bin, with the 95\\% percentile interval of 2,000 '
           'resamplings of the proteins of the set. The left pair uses every protein of the set and the '
           'right pair only the proteins carrying at least one site localised to a single residue, which '
           'are the sets of Supplementary Figures S18 and S19. The binning with fixed edges gives the '
           'same value to three decimals on every set, so only the bins of equal count are shown. '
           'Homologs removed means the proteins of 30\\% or more identity to the training or validation '
           'proteins of O-GlcNAcFinder were left out. A residue no study reported counts as negative '
           'although it was never shown to be unmodified, so the difference mixes genuine miscalibration '
           'with sites that the study never reported.')

tex = r"""\begin{table}[htbp]
\small
\setlength{\tabcolsep}{5pt}
\centering
\caption{%s}
\label{stab:calibration_agreement}
\begin{tabular}{llrcrc}
\hline
 &  & \multicolumn{2}{c}{Every protein} & \multicolumn{2}{c}{With a localised site} \\
\cline{3-4} \cline{5-6}
Study & Set & Difference & 95\%% interval & Difference & 95\%% interval \\
\hline
%s
\hline
\end{tabular}
\end{table}
""" % (caption, body)

with open(OUT, 'w', encoding='utf-8') as handle:
    handle.write(tex)
print(tex)
