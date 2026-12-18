"""Figure S1
Survival of 90-day survivors by calendar period, restarted at each period start:
- pre-pandemic: time 0 = day 90 after onset
- pandemic: time 0 = 2020-01-01
- post-pandemic: time 0 = 2022-01-01

Follow-up to death or end of period. Patients reaching day 90 after 2020-01-01 (stroke Oct-Dec 2019) enter the pandemic curve at day 90 (delayed entry).
Pairwise Cox models with delayed entry, period as only covariate. Patients contribute to several periods: robust standard errors clustered by patient (Lin & Wei, JASA 1989).
"""
import os
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lifelines import CoxPHFitter, KaplanMeierFitter



data_path = '../data/data.xlsx'
output_dir = '../data/figures'
results_path = '../data/tables/figureS1_period_km.xlsx'

DAYS_PER_YEAR = 365.25
LANDMARK_DAYS = 90

# same-day deaths
MIN_DURATION_DAYS = 0.1

STROKE_TYPES = ['Ischemic stroke', 'Intracerebral hemorrhage']

# column records consent: 'Non' = refusal
CONSENT_COLUMN = 'Patient refuses use of data for research'

# (start, first day after period, color)
PERIODS = {
    'Pre-pandemic (2018-2019)': (pd.Timestamp('2018-01-01'), pd.Timestamp('2020-01-01'), '#5a7a8c'),
    'Pandemic (2020-2021)': (pd.Timestamp('2020-01-01'), pd.Timestamp('2022-01-01'), '#b32f1e'),
    'Post-pandemic (2022-2024)': (pd.Timestamp('2022-01-01'), pd.Timestamp('2025-01-01'), '#95BF8F'),
}
PRE_PANDEMIC = 'Pre-pandemic (2018-2019)'

AT_RISK_YEARS = [0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]


raw_df = pd.read_excel(data_path, sheet_name='Database')

# first-ever ischemic stroke or ICH, no refusal
included = ((raw_df['FirstStroke'] == 1) & raw_df['Type of event'].isin(STROKE_TYPES)
            & (raw_df[CONSENT_COLUMN] != 'Non'))
raw_df = raw_df[included].reset_index(drop=True)

patients_df = pd.DataFrame({
    'onset': pd.to_datetime(raw_df['onset_date'], errors='coerce'),
    # all deaths, also after 5 years
    'death': pd.to_datetime(raw_df['5Y Death date'], errors='coerce'),
})
patients_df = patients_df[patients_df['onset'].notna()].reset_index(drop=True)

# 90-day survivors
days_to_death = (patients_df['death'] - patients_df['onset']).dt.days
survivors_90d_df = patients_df[~(days_to_death <= LANDMARK_DAYS)].copy()
survivors_90d_df['day_90'] = survivors_90d_df['onset'] + pd.Timedelta(days=LANDMARK_DAYS)
print(len(survivors_90d_df))


def period_cohort(period):
    """Entry, exit and death per patient, in years since period start (pre-pandemic: since day 90)."""
    start, end, _ = PERIODS[period]

    if period == PRE_PANDEMIC:
        origin = survivors_90d_df['day_90']
        # day 90 after period end: no time at risk
        at_risk = origin < end
    else:
        origin = pd.Series(start, index=survivors_90d_df.index)
        # alive at period start
        at_risk = survivors_90d_df['death'].isna() | (survivors_90d_df['death'] > start)

    patients, origin = survivors_90d_df[at_risk], origin[at_risk]
    death_in_period = patients['death'] < end
    stop = patients['death'].where(death_in_period, end)
    duration_years = (stop - origin).clip(lower=pd.Timedelta(days=MIN_DURATION_DAYS)) / pd.Timedelta(days=DAYS_PER_YEAR)

    # delayed entry: day 90 after period start
    entry_years = (patients['day_90'] - origin).clip(lower=pd.Timedelta(0)) / pd.Timedelta(days=DAYS_PER_YEAR)
    return pd.DataFrame({'patient_id': patients.index, 'entry': entry_years, 'duration_years': duration_years,
                         'death': death_in_period})


cohorts = {period: period_cohort(period) for period in PERIODS}
print(pd.DataFrame({period: [len(cohort_df), int(cohort_df['death'].sum())] for period, cohort_df in cohorts.items()},
                   index=['patients', 'deaths']))


def pairwise_cox(cohorts):
    rows = []
    for first, second in combinations(cohorts, 2):
        pair_df = pd.concat([cohorts[first].assign(second_period=0), cohorts[second].assign(second_period=1)])
        pair_df = pair_df[pair_df['duration_years'] > pair_df['entry']]

        # same patient in both periods: robust standard errors by patient
        model = CoxPHFitter().fit(pair_df[['patient_id', 'duration_years', 'death', 'entry', 'second_period']],
                                  'duration_years', 'death', entry_col='entry', cluster_col='patient_id')
        summary = model.summary.loc['second_period']
        rows.append({
            'period_a': first, 'patients_a': len(cohorts[first]), 'deaths_a': int(cohorts[first]['death'].sum()),
            'period_b': second, 'patients_b': len(cohorts[second]), 'deaths_b': int(cohorts[second]['death'].sum()),
            'HR': summary['exp(coef)'], 'HR lower 95%': summary['exp(coef) lower 95%'],
            'HR upper 95%': summary['exp(coef) upper 95%'], 'p': summary['p'],
        })
    return pd.DataFrame(rows)


cox_df = pairwise_cox(cohorts)

os.makedirs(os.path.dirname(results_path), exist_ok=True)
cox_df.to_excel(results_path, sheet_name='Cox (robust SE)', index=False)
print(cox_df.round(3))


AT_RISK_HEADER_Y = -0.175
AT_RISK_FIRST_ROW_Y = -0.24
AT_RISK_ROW_SPACING = 0.055

# axes fraction
AT_RISK_LINE_X = (-0.11, -0.06)

# survival range magnified by inset; all curves stay above 80%
ZOOM_X_MAX = 1.5
ZOOM_Y_RANGE = (80, 100)

# axes fraction; empty area below curves, above legend
ZOOM_INSET_BOUNDS = (0.40, 0.36, 0.58, 0.42)


def n_at_risk(cohort_df, year):
    if year == 0:
        return len(cohort_df)
    return int(((cohort_df['entry'] <= year) & (cohort_df['duration_years'] >= year)).sum())


def survival_curve(cohort_df):
    kmf = KaplanMeierFitter().fit(cohort_df['duration_years'], cohort_df['death'], entry=cohort_df['entry'])
    survival = kmf.survival_function_
    return np.r_[0, survival.index.values], np.r_[1, survival.iloc[:, 0].values] * 100


fig, ax = plt.subplots(figsize=(8.6, 5.0))
curves = {period: survival_curve(cohort_df) for period, cohort_df in cohorts.items()}

for period, (years, survival) in curves.items():
    _, _, color = PERIODS[period]
    ax.step(years, survival, where='post', color=color, lw=1.5, label=f'{period} (n = {len(cohorts[period])})')

# remove upper and right spine
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Set axes
ax.set_xlim(0, AT_RISK_YEARS[-1])
ax.set_ylim(0, 100)
ax.set_xticks(AT_RISK_YEARS)
ax.set_yticks(range(0, 101, 20))
ax.set_xlabel('Years from start of period')
ax.set_ylabel('Survival rate (%)')
ax.legend(loc='lower right', frameon=False, bbox_to_anchor=(1.0, 0.02))

inset = ax.inset_axes(ZOOM_INSET_BOUNDS)
for period, (years, survival) in curves.items():
    _, _, color = PERIODS[period]
    inset.step(years, survival, where='post', color=color, lw=1.3)
inset.set_xlim(0, ZOOM_X_MAX)
inset.set_ylim(*ZOOM_Y_RANGE)
inset.set_xticks([0, 0.5, 1.0, 1.5])
inset.set_yticks(range(80, 101, 5))
inset.tick_params(labelsize=8)
inset.spines['top'].set_visible(False)
inset.spines['right'].set_visible(False)

ax.text(AT_RISK_LINE_X[0], AT_RISK_HEADER_Y, 'Number at risk:', transform=ax.transAxes, ha='left', va='center')
for row, (period, cohort_df) in enumerate(cohorts.items()):
    _, _, color = PERIODS[period]
    y = AT_RISK_FIRST_ROW_Y - row * AT_RISK_ROW_SPACING
    ax.plot(AT_RISK_LINE_X, [y, y], transform=ax.transAxes, color=color, lw=1.5, clip_on=False)
    for year in AT_RISK_YEARS:
        ax.text(year, y, str(n_at_risk(cohort_df, year)), transform=ax.get_xaxis_transform(), ha='center', va='center')


os.makedirs(output_dir, exist_ok=True)
fig.savefig(os.path.join(output_dir, 'figureS1_period_km.png'), dpi=440, bbox_inches='tight')
fig.savefig(os.path.join(output_dir, 'figureS1_period_km.pdf'), bbox_inches='tight')
