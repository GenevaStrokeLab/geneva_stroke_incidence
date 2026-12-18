"""Figure 2
Annual SMR in 90-day survivors, with period SMR (dashed line and 95% CI band). Run 05_smr.py first.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


smr_path = '../data/tables/smr.xlsx'
output_dir = '../data/figures'

PERIOD_OF_YEAR = {2018: 'pre', 2019: 'pre', 2020: 'pandemic', 2021: 'pandemic',
                  2022: 'post', 2023: 'post', 2024: 'post'}

# general population
REFERENCE_SMR = 1

Y_MAX = 5
# room for period labels
Y_TOP = 5.6

# (start, end) on calendar year axis
PERIOD_SPANS = {'pre': (2017.55, 2019.45), 'pandemic': (2019.55, 2021.45), 'post': (2021.55, 2024.45)}
PERIOD_NAMES = {'pre': 'Pre-pandemic', 'pandemic': 'Pandemic', 'post': 'Post-pandemic'}

NON_PANDEMIC_COLOR = '#1F6DAE'
PANDEMIC_COLOR = '#B03A2E'
POINT_COLORS = {'pre': NON_PANDEMIC_COLOR, 'pandemic': PANDEMIC_COLOR, 'post': NON_PANDEMIC_COLOR}
BACKGROUND_COLORS = {'pre': '#EBF3FA', 'pandemic': '#FAECEB', 'post': '#EBF3FA'}
BAND_COLORS = {'pre': '#96BDD9', 'pandemic': '#D49A95', 'post': '#96BDD9'}

# error bar cap, in years
CAP_HALF_WIDTH = 0.09


smr_df = pd.read_excel(smr_path, sheet_name='SMR')
smr_df = smr_df[(smr_df['cohort'] == 'landmark') & (smr_df['group'] == 'ALL')]

annual_df = smr_df[smr_df['by'] == 'year'].assign(year=lambda df: df['stratum'].astype(int)).sort_values('year')
period_df = smr_df[smr_df['by'] == 'period'].set_index('stratum')
print(period_df[['smr', 'lower', 'upper']].round(2))


plt.rcParams.update({'font.size': 10, 'axes.linewidth': 1.5, 'xtick.major.width': 1.5,
                     'ytick.major.width': 1.5, 'xtick.major.size': 5, 'ytick.major.size': 5})

fig, ax = plt.subplots(figsize=(6.8, 4.6))
ax.set_xlim(2017.5, 2024.5)
ax.set_ylim(0, Y_TOP)

for period, (start, end) in PERIOD_SPANS.items():
    period_smr = period_df.loc[period]
    ax.axvspan(start, end, color=BACKGROUND_COLORS[period], zorder=0, lw=0)
    ax.fill_between([start, end], [period_smr['lower']] * 2, [period_smr['upper']] * 2,
                    color=BAND_COLORS[period], alpha=0.55, zorder=1, lw=0)
    ax.hlines(period_smr['smr'], start, end, colors=POINT_COLORS[period], linestyles='--', lw=1.3, zorder=2)
    ax.text((start + end) / 2, Y_TOP - 0.08, PERIOD_NAMES[period], ha='center', va='top', fontsize=8.5,
            fontstyle='italic', color='#333333')
ax.axhline(REFERENCE_SMR, color='#444444', lw=0.9, ls=':', zorder=1)

for _, year_smr in annual_df.iterrows():
    color = POINT_COLORS[PERIOD_OF_YEAR[year_smr['year']]]
    year = year_smr['year']
    # upper limit cut at top of plot
    top = min(year_smr['upper'], Y_TOP)
    ax.plot([year, year], [year_smr['lower'], top], color=color, lw=1.1, zorder=4)
    for y in (year_smr['lower'], top):
        ax.plot([year - CAP_HALF_WIDTH, year + CAP_HALF_WIDTH], [y, y], color=color, lw=1.1, zorder=4)
    ax.plot(year, year_smr['smr'], 'o', color=color, ms=6.5, mec='white', mew=0.8, zorder=5)

ax.set_xticks(range(2018, 2025))
ax.set_yticks(np.arange(0, Y_MAX + 0.01, 0.5))
ax.set_ylabel('Standardized mortality ratio (SMR)', fontweight='bold')
ax.set_xlabel('Calendar year', fontweight='bold')

# remove upper and right spine
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# person-years under the x axis
trans = ax.get_xaxis_transform()
ax.text(2017.5, -0.215, 'Person-years', transform=trans, ha='right', va='center', fontsize=8, color='#444444')
for _, year_smr in annual_df.iterrows():
    ax.text(year_smr['year'], -0.215, f"{year_smr['py']:.0f}", transform=trans, ha='center', va='center',
            fontsize=8, color='#444444')

plt.tight_layout(pad=0.9)


os.makedirs(output_dir, exist_ok=True)
for extension in ['png', 'pdf']:
    fig.savefig(os.path.join(output_dir, f'figure2_smr_pandemic.{extension}'), dpi=300, bbox_inches='tight')
