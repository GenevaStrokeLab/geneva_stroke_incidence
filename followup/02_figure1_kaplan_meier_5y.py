"""Figure 1
5-year survival by stroke type. A: all patients. B: 90-day survivors (time from stroke onset).
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter


data_path = '../data/data.xlsx'
output_dir = '../data/figures'

DAYS_PER_YEAR = 365.25
# 5 years
FOLLOW_UP_DAYS = 1826
LANDMARK_DAYS = 90

# same-day deaths
MIN_DURATION_DAYS = 0.5

# column records consent: 'Non' = refusal
CONSENT_COLUMN = 'Patient refuses use of data for research'

# colors from original paper
STROKE_TYPES = {
    'Ischemic stroke': '#5a7a8c',
    'Intracerebral hemorrhage': '#b32f1e',
}

AT_RISK_YEARS = [0, 1, 2, 3, 4, 5]

# follow-up to day 1826 counted at 5 years
AT_RISK_TOLERANCE_YEARS = 0.01


raw_df = pd.read_excel(data_path, sheet_name='Database')

# first-ever ischemic stroke or ICH, no refusal
included = ((raw_df['FirstStroke'] == 1) & raw_df['Type of event'].isin(STROKE_TYPES)
            & (raw_df[CONSENT_COLUMN] != 'Non'))
raw_df = raw_df[included].reset_index(drop=True)

onset = pd.to_datetime(raw_df['onset_date'], errors='coerce')
death = pd.to_datetime(raw_df['5Y Death date'], errors='coerce')
days_to_death = (death - onset).dt.days

# censored at 5 years
survival_df = pd.DataFrame({'Type of event': raw_df['Type of event']})
survival_df['death_5y'] = days_to_death.notna() & (days_to_death <= FOLLOW_UP_DAYS)
survival_df['duration_days'] = days_to_death.where(survival_df['death_5y'], FOLLOW_UP_DAYS).astype(float)
survival_df.loc[survival_df['duration_days'] == 0, 'duration_days'] = MIN_DURATION_DAYS
survival_df['duration_years'] = survival_df['duration_days'] / DAYS_PER_YEAR

# known onset
survival_df = survival_df[onset.notna()]
survivors_90d_df = survival_df[survival_df['duration_days'] > LANDMARK_DAYS]

print(survival_df.groupby('Type of event')['death_5y'].agg(['size', 'sum']))


plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 16, 'pdf.fonttype': 42})

AT_RISK_HEADER_Y = -0.2
AT_RISK_FIRST_ROW_Y = -0.26
AT_RISK_ROW_SPACING = 0.055

# axes fraction
AT_RISK_LINE_X = (-0.11, -0.065)


def n_at_risk(durations, year):
    return int((np.asarray(durations) >= year - AT_RISK_TOLERANCE_YEARS).sum())


def plot_km_panel(ax, cohort_df, panel_letter):
    for stroke_type, color in STROKE_TYPES.items():
        type_df = cohort_df[cohort_df['Type of event'] == stroke_type]
        survival = KaplanMeierFitter().fit(type_df['duration_years'], type_df['death_5y']).survival_function_
        ax.step(np.r_[0, survival.index.values], np.r_[1, survival.iloc[:, 0].values] * 100,
                where='post', color=color, lw=2.6, label=stroke_type)

    # remove upper and right spine
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.3)
    ax.spines['bottom'].set_linewidth(1.3)

    # Set axes
    ax.set_xlim(0, 5)
    ax.set_ylim(0, 100)
    ax.set_xticks(AT_RISK_YEARS)
    ax.set_yticks(range(0, 101, 20))
    ax.tick_params(width=1.3, length=5)
    ax.set_xlabel('Years')
    ax.set_ylabel('Survival rate (%)')

    ax.legend(loc='lower right', bbox_to_anchor=(1.03, 0.06), frameon=False, handlelength=2.0)
    ax.text(-0.13, 1.04, panel_letter, transform=ax.transAxes, fontsize=21, fontweight='bold', va='bottom')

    ax.text(AT_RISK_LINE_X[0], AT_RISK_HEADER_Y, 'Number at risk:', transform=ax.transAxes, ha='left', va='center')
    for row, (stroke_type, color) in enumerate(STROKE_TYPES.items()):
        type_df = cohort_df[cohort_df['Type of event'] == stroke_type]
        y = AT_RISK_FIRST_ROW_Y - row * AT_RISK_ROW_SPACING
        ax.plot(AT_RISK_LINE_X, [y, y], transform=ax.transAxes, color=color, lw=3.2, clip_on=False)
        for year in AT_RISK_YEARS:
            ax.text(year, y, str(n_at_risk(type_df['duration_years'], year)), transform=ax.get_xaxis_transform(),
                    ha='center', va='center')


fig, (all_ax, survivor_ax) = plt.subplots(1, 2, figsize=(17.56, 6.8))

# A: all patients, B: 90-day survivors
plot_km_panel(all_ax, survival_df, 'A')
plot_km_panel(survivor_ax, survivors_90d_df, 'B')

# room for at-risk tables
fig.subplots_adjust(left=0.068, right=0.975, top=0.91, bottom=0.24, wspace=0.25)


os.makedirs(output_dir, exist_ok=True)
fig.savefig(os.path.join(output_dir, 'figure1_kaplan_meier_5y.png'), dpi=300)
fig.savefig(os.path.join(output_dir, 'figure1_kaplan_meier_5y.pdf'))
