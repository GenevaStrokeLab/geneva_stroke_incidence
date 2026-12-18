"""Tables 1-3, Supplementary Tables 1-8
Baseline characteristics, causes of death, Kaplan-Meier and Cox models.
Whole cohort and 90-day survivors, all strokes and by stroke type.
Pandemic period (2020-2021) as time-varying covariate. Variables with p < 0.10 in univariable analysis enter the multivariable model.
"""
import os
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, CoxTimeVaryingFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test, proportional_hazard_test
from scipy.stats import chi2, chi2_contingency, fisher_exact, mannwhitneyu


data_path = '../data/data.xlsx'
results_path = '../data/tables/baseline_cox.xlsx'

DAYS_PER_YEAR = 365.25
# 5 years
FOLLOW_UP_DAYS = 1826
LANDMARK_DAYS = 90

# same-day deaths
MIN_DURATION_DAYS = 0.5

# pandemic exposure, time-varying
PANDEMIC_START = pd.Timestamp('2020-01-01')
PANDEMIC_END = pd.Timestamp('2022-01-01')

# univariable p to enter multivariable model
SELECTION_P = 0.10

STROKE_TYPES = {'Ischemic stroke': 'IS', 'Intracerebral hemorrhage': 'ICH'}

# column records consent: 'Non' = refusal
CONSENT_COLUMN = 'Patient refuses use of data for research'

MEDICAL_HISTORY = {
    'htn': 'MedHist Hypertension', 'dm': 'MedHist Diabetes', 'hlp': 'MedHist Hyperlipidemia',
    'smoking': 'MedHist Smoking', 'af': 'MedHist Atrial Fibr.', 'chd': 'MedHist CHD',
    'pad': 'MedHist PAD', 'ivt': 'IVT_dichoto', 'iat': 'IAT',
}
CARDIOVASCULAR = ['htn', 'dm', 'hlp', 'smoking', 'af', 'chd', 'pad']

LABELS = {
    'age': 'Age at stroke onset (per year)', 'female': 'Female sex',
    'prestroke_mrs': 'Pre-stroke mRS (per point)', 'nihss_admission': 'NIHSS on admission (per point)',
    'stroke_type': 'Stroke type (ICH vs IS)', 'reperfusion': 'Acute reperfusion therapy (IVT or EVT)',
    'embolic_occlusion': 'Embolic occlusion (vs other TOAST)',
    'hypertensive_ich': 'Hypertensive etiology (vs other ICH causes)',
    'htn': 'Hypertension', 'dm': 'Diabetes mellitus', 'hlp': 'Hyperlipidemia', 'smoking': 'Smoking history',
    'af': 'Atrial fibrillation', 'chd': 'Coronary heart disease', 'pad': 'Peripheral artery disease',
    'period_exposure': 'COVID-19 pandemic period',
}
ETIOLOGIES = {
    'IS': ['Embolic occlusion', 'Large artery atherosclerosis', 'Other determined cause',
           'Small artery occlusion', 'Undetermined cause'],
    'ICH': ['Hypertensive', 'Vascular malformation', 'Cerebral amyloid angiopathy',
            'Antithrombotic-related', 'Other', 'Undetermined cause'],
}
CAUSES_OF_DEATH = ['Fatal stroke', 'Non-vascular death', 'Other vascular death', 'Unknown / not available']

BASE_COVARIATES = ['age', 'female', 'prestroke_mrs', 'htn', 'af', 'chd', 'dm', 'hlp', 'pad', 'smoking', 'nihss_admission']
MODEL_COVARIATES = {
    'all': BASE_COVARIATES + ['stroke_type', 'period_exposure'],
    'IS': BASE_COVARIATES + ['reperfusion', 'embolic_occlusion', 'period_exposure'],
    'ICH': BASE_COVARIATES + ['hypertensive_ich', 'period_exposure'],
}

# correlated with atrial fibrillation (phi below): univariable only
NOT_IN_MULTIVARIABLE = ['embolic_occlusion']


def yes_no(value):
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower()
    if text in ('yes', '1', '1.0', 'true'):
        return 1.0
    if text in ('no', '0', '0.0', 'false'):
        return 0.0
    return np.nan


def map_cause(value):
    if pd.isna(value):
        return np.nan
    text = ' '.join(str(value).strip().lower().split())
    if text.startswith('fatal stroke'):
        return 'Fatal stroke'
    if 'recurrence' in text:
        return 'Other vascular death'
    if text.startswith('non vascular') or text.startswith('non-vascular'):
        return 'Non-vascular death'
    if 'other vascular' in text or 'heart failure' in text or 'aortic' in text:
        return 'Other vascular death'
    if text in ('unknown', 'not available'):
        return 'Unknown / not available'
    if text in ('pneumonia', 'dementia', 'covid') or 'hip fracture' in text or 'cancer' in text:
        return 'Non-vascular death'
    return 'Unclassified: ' + text


def map_toast(value):
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower()
    if 'large' in text and 'athero' in text:
        return 'Large artery atherosclerosis'
    if 'embolism' in text or 'cardiac' in text or 'pfo' in text:
        return 'Embolic occlusion'
    if 'small' in text or 'lacunar' in text:
        return 'Small artery occlusion'
    if 'unknown' in text or 'incomplete' in text or 'undetermined' in text:
        return 'Undetermined cause'
    return 'Other determined cause'


def map_ich(value):
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower()
    if 'hypertens' in text:
        return 'Hypertensive'
    if 'vascular' in text or 'malformation' in text or 'avm' in text or 'cavernoma' in text:
        return 'Vascular malformation'
    if 'amyloid' in text or 'caa' in text:
        return 'Cerebral amyloid angiopathy'
    if any(key in text for key in ('anticoagul', 'antiplatelet', 'antithrombotic', 'thrombotic')):
        return 'Antithrombotic-related'
    if 'unknown' in text or 'undetermined' in text:
        return 'Undetermined cause'
    return 'Other'


raw_df = pd.read_excel(data_path, sheet_name='Database')

# first-ever ischemic stroke or ICH, no refusal
included = ((raw_df['FirstStroke'] == 1) & raw_df['Type of event'].isin(STROKE_TYPES)
            & (raw_df[CONSENT_COLUMN] != 'Non'))
raw_df = raw_df[included].reset_index(drop=True)

patients_df = pd.DataFrame({
    'subtype': raw_df['Type of event'].map(STROKE_TYPES),
    'dob': pd.to_datetime(raw_df['DOB'].astype(str), format='%Y%m%d', errors='coerce'),
    'onset': pd.to_datetime(raw_df['onset_date'], errors='coerce'),
    # all deaths, also after 5 years
    'death': pd.to_datetime(raw_df['5Y Death date'], errors='coerce'),
    'cause': raw_df['5Y Death cause'].map(map_cause),
    'prestroke_mrs': pd.to_numeric(raw_df['Prestroke disability (Rankin)'], errors='coerce'),
    'nihss_admission': pd.to_numeric(raw_df['NIH on admission'], errors='coerce'),
})
for variable, column in MEDICAL_HISTORY.items():
    patients_df[variable] = raw_df[column].map(yes_no)

# 1 = male, 2 = female
sex = raw_df['Sex'].astype(str).str.strip()
patients_df['female'] = np.select([sex.isin(['2', '2.0']), sex.isin(['1', '1.0'])], [1.0, 0.0], np.nan)

patients_df['reperfusion'] = np.where((patients_df['ivt'] == 1) | (patients_df['iat'] == 1), 1.0,
                                      np.where(patients_df['ivt'].notna() | patients_df['iat'].notna(), 0.0, np.nan))
patients_df['stroke_type'] = (patients_df['subtype'] == 'ICH').astype(float)
patients_df['age'] = (patients_df['onset'] - patients_df['dob']).dt.days / DAYS_PER_YEAR

patients_df['toast'] = np.where(patients_df['subtype'] == 'IS', raw_df['Etiology TOAST'].map(map_toast), np.nan)
patients_df['ich_etiology'] = np.where(patients_df['subtype'] == 'ICH', raw_df['Etiology Hemo'].map(map_ich), np.nan)
patients_df['embolic_occlusion'] = np.where(patients_df['toast'].isna(), np.nan,
                                            (patients_df['toast'] == 'Embolic occlusion').astype(float))
patients_df['hypertensive_ich'] = np.where(patients_df['ich_etiology'].isna(), np.nan,
                                           (patients_df['ich_etiology'] == 'Hypertensive').astype(float))


# 5-year outcome from dates, censored at day 1826
days_to_death = (patients_df['death'] - patients_df['onset']).dt.days
patients_df['event'] = (days_to_death.notna() & (days_to_death <= FOLLOW_UP_DAYS)).astype(float)
patients_df['duration_days'] = np.where(patients_df['event'] == 1, days_to_death, FOLLOW_UP_DAYS).astype(float)
patients_df.loc[patients_df['onset'].isna(), ['event', 'duration_days']] = np.nan
patients_df.loc[patients_df['duration_days'] == 0, 'duration_days'] = MIN_DURATION_DAYS
patients_df['duration_years'] = patients_df['duration_days'] / DAYS_PER_YEAR

# known onset and outcome
patients_df = patients_df[patients_df['onset'].notna() & patients_df['event'].notna()].reset_index(drop=True)

# 90-day survivors, time origin moved to day 90
survivors_90d_df = patients_df[patients_df['duration_days'] > LANDMARK_DAYS].copy().reset_index(drop=True)
survivors_90d_df['duration_days'] -= LANDMARK_DAYS
survivors_90d_df['duration_years'] = survivors_90d_df['duration_days'] / DAYS_PER_YEAR
survivors_90d_df['onset'] = survivors_90d_df['onset'] + pd.Timedelta(days=LANDMARK_DAYS)

COHORTS = {'whole': patients_df, 'landmark': survivors_90d_df}

print(pd.concat({name: cohort_df.groupby('subtype')['event'].agg(['size', 'sum']) for name, cohort_df in COHORTS.items()}))

# Baseline characteristics (Table 1, Supplementary Tables 1-2)
def median_iqr(values, decimals=1):
    values = pd.to_numeric(values, errors='coerce').dropna()
    return f'{values.median():.{decimals}f} ({values.quantile(.25):.{decimals}f}-{values.quantile(.75):.{decimals}f})'


def n_percent(values):
    values = values.dropna()
    return f'{int(values.sum())} ({100 * values.mean():.1f})'


def categorical_p(values, group):
    table = pd.crosstab(values, group)
    # Fisher if expected count < 5
    if table.shape == (2, 2) and (chi2_contingency(table)[3] < 5).any():
        return fisher_exact(table.values)[1]
    return chi2_contingency(table)[1]


def baseline_table(cohort_df, kind):
    dead_df, alive_df = cohort_df[cohort_df['event'] == 1], cohort_df[cohort_df['event'] == 0]
    rows = []

    def add_row(label, describe, p=np.nan):
        rows.append({'variable': label, 'all': describe(cohort_df), 'dead_5y': describe(dead_df),
                     'alive_5y': describe(alive_df), 'p': p})

    add_row('Age, y', lambda df: median_iqr(df['age']), mannwhitneyu(dead_df['age'], alive_df['age']).pvalue)
    add_row('Female sex', lambda df: n_percent(df['female']), categorical_p(cohort_df['female'], cohort_df['event']))
    add_row('Pre-stroke mRS', lambda df: median_iqr(df['prestroke_mrs'], 0),
            mannwhitneyu(dead_df['prestroke_mrs'], alive_df['prestroke_mrs']).pvalue)
    add_row('Admission NIHSS', lambda df: median_iqr(df['nihss_admission'], 0),
            mannwhitneyu(dead_df['nihss_admission'].dropna(), alive_df['nihss_admission'].dropna()).pvalue)
    if kind == 'all':
        add_row('Ischemic stroke', lambda df: n_percent(1 - df['stroke_type']),
                categorical_p(cohort_df['stroke_type'], cohort_df['event']))
        add_row('Intracerebral hemorrhage', lambda df: n_percent(df['stroke_type']))
    if kind == 'IS':
        add_row('IVT or EVT', lambda df: n_percent(df['reperfusion']), categorical_p(cohort_df['reperfusion'], cohort_df['event']))

    # Bonferroni correction, 7 comparisons
    for variable in CARDIOVASCULAR:
        add_row(LABELS[variable], lambda df, variable=variable: n_percent(df[variable]),
                min(len(CARDIOVASCULAR) * categorical_p(cohort_df[variable], cohort_df['event']), 1.0))

    if kind in ('IS', 'ICH'):
        column = 'toast' if kind == 'IS' else 'ich_etiology'
        add_row('Etiology', lambda df: '', chi2_contingency(pd.crosstab(cohort_df[column], cohort_df['event']))[1])
        for etiology in ETIOLOGIES[kind]:
            add_row('  ' + etiology, lambda df, etiology=etiology:
                    f'{(df[column] == etiology).sum()} ({100 * (df[column] == etiology).sum() / df[column].notna().sum():.1f})')
    return pd.DataFrame(rows)


tables = {}
for kind in ['all', 'IS', 'ICH']:
    cohort_df = patients_df if kind == 'all' else patients_df[patients_df['subtype'] == kind]
    tables[f'baseline_{kind}'] = baseline_table(cohort_df, kind)

print(tables['baseline_all'])


# atrial fibrillation vs embolic occlusion, ischemic strokes
phi_rows = []
for name, cohort_df in COHORTS.items():
    complete_df = cohort_df[cohort_df['subtype'] == 'IS'][['af', 'embolic_occlusion']].dropna()
    table = pd.crosstab(complete_df['af'], complete_df['embolic_occlusion'])
    phi_rows.append({'cohort': name, 'n': len(complete_df), 'phi': complete_df['af'].corr(complete_df['embolic_occlusion']),
                     'p': chi2_contingency(table, correction=False)[1]})
tables['phi_af_embolic'] = pd.DataFrame(phi_rows)
print(tables['phi_af_embolic'])
# Causes of death (Supplementary Table 3)
causes_df = pd.DataFrame({
    f'{name}_cohort': cohort_df[cohort_df['event'] == 1]['cause'].value_counts().reindex(CAUSES_OF_DEATH).fillna(0).astype(int)
    for name, cohort_df in COHORTS.items()
})
tables['causes_of_death'] = causes_df.rename_axis('cause').reset_index()
print(tables['causes_of_death'])


# Kaplan-Meier, IS vs ICH
# 5 years after onset
HORIZON_YEARS = {'whole': 5.0, 'landmark': (FOLLOW_UP_DAYS - LANDMARK_DAYS) / DAYS_PER_YEAR}

km_rows = []
for name, cohort_df in COHORTS.items():
    is_df, ich_df = cohort_df[cohort_df['subtype'] == 'IS'], cohort_df[cohort_df['subtype'] == 'ICH']
    p_value = logrank_test(is_df['duration_years'], ich_df['duration_years'], is_df['event'], ich_df['event']).p_value
    for subtype, subtype_df in [('IS', is_df), ('ICH', ich_df)]:
        kmf = KaplanMeierFitter().fit(subtype_df['duration_years'], subtype_df['event'])
        km_rows.append({'cohort': name, 'subtype': subtype, 'n': len(subtype_df), 'deaths': int(subtype_df['event'].sum()),
                        'survival_5y': float(kmf.predict(HORIZON_YEARS[name])), 'logrank_p_IS_vs_ICH': p_value})
tables['km_survival'] = pd.DataFrame(km_rows)
print(tables['km_survival'])
# Cox models (Tables 2-3, Supplementary Tables 4-7)
def split_at_pandemic(cohort_df, static_covariates):
    """One row per patient and exposure interval, times in years since time origin.

       origin     2020-01-01            2022-01-01       exit
         |-----------|-----pandemic = 1-----|------------X
    """
    rows = []
    for _, patient in cohort_df.iterrows():
        exit_days, event = float(patient['duration_days']), int(patient['event'])
        pandemic_start = (PANDEMIC_START - patient['onset']).days
        pandemic_end = (PANDEMIC_END - patient['onset']).days
        cuts = sorted({0.0, exit_days} | {float(day) for day in (pandemic_start, pandemic_end) if 0 < day < exit_days})

        for start, stop in zip(cuts[:-1], cuts[1:]):
            row = {'id': patient['id'], 'start': start / DAYS_PER_YEAR, 'stop': stop / DAYS_PER_YEAR,
                   'event': event if stop == exit_days else 0,
                   'period_exposure': 1.0 if pandemic_start <= (start + stop) / 2 < pandemic_end else 0.0}
            row.update({covariate: patient[covariate] for covariate in static_covariates})
            rows.append(row)
    return pd.DataFrame(rows)


def fit_time_varying(cohort_df, static_covariates):
    long_df = split_at_pandemic(cohort_df, static_covariates)
    return CoxTimeVaryingFitter().fit(long_df, id_col='id', start_col='start', stop_col='stop', event_col='event')


def hazard_ratio(summary, covariate):
    row = summary.loc[covariate]
    return {'HR': np.exp(row['coef']), 'lower': np.exp(row['coef lower 95%']),
            'upper': np.exp(row['coef upper 95%']), 'p': row['p']}


def cox_models(cohort_df, covariates):
    """Univariable models, then multivariable model with selected covariates (complete cases)."""
    cohort_df = cohort_df.reset_index(drop=True).copy()
    cohort_df['id'] = cohort_df.index

    univariable = {}
    for covariate in covariates:
        if covariate == 'period_exposure':
            summary = fit_time_varying(cohort_df, []).summary
            counts = {'n': len(cohort_df), 'deaths': int(cohort_df['event'].sum())}
        else:
            complete_df = cohort_df[['duration_years', 'event', covariate]].dropna()
            summary = CoxPHFitter().fit(complete_df, 'duration_years', 'event').summary
            counts = {'n': len(complete_df), 'deaths': int(complete_df['event'].sum())}
        univariable[covariate] = hazard_ratio(summary, covariate) | counts

    selected = [covariate for covariate in covariates
                if univariable[covariate]['p'] < SELECTION_P and covariate not in NOT_IN_MULTIVARIABLE]
    static_covariates = [covariate for covariate in selected if covariate != 'period_exposure']
    complete_df = cohort_df.dropna(subset=static_covariates)
    if 'period_exposure' in selected:
        summary = fit_time_varying(complete_df, static_covariates).summary
    else:
        summary = CoxPHFitter().fit(complete_df[['duration_years', 'event'] + static_covariates],
                                    'duration_years', 'event').summary
    multivariable = {covariate: hazard_ratio(summary, covariate) for covariate in selected}

    rows = []
    for covariate in covariates:
        row = {'variable': LABELS[covariate]}
        row.update({f'uni_{key}': value for key, value in univariable[covariate].items()})
        row.update({f'multi_{key}': value for key, value in multivariable.get(covariate, {}).items()})
        rows.append(row)
    return pd.DataFrame(rows), len(complete_df), int(complete_df['event'].sum())


for name, cohort_df in COHORTS.items():
    for group, covariates in MODEL_COVARIATES.items():
        group_df = cohort_df if group == 'all' else cohort_df[cohort_df['subtype'] == group]
        cox_df, n_multivariable, deaths_multivariable = cox_models(group_df, covariates)
        tables[f'cox_{name}_{group}'] = cox_df
        print(f'Cox {name} / {group}: multivariable n = {n_multivariable}, deaths = {deaths_multivariable}')

print(tables['cox_landmark_all'].round(3))


# Proportional hazards, Schoenfeld residuals (Supplementary Table 8)
schoenfeld_covariates = BASE_COVARIATES + ['stroke_type']

rows = []
for name, cohort_df in COHORTS.items():
    complete_df = cohort_df[['duration_years', 'event'] + schoenfeld_covariates].dropna()
    model = CoxPHFitter().fit(complete_df, 'duration_years', 'event')
    test = proportional_hazard_test(model, complete_df, time_transform='rank').summary
    counts = {'n': len(complete_df), 'deaths': int(complete_df['event'].sum())}

    for covariate in schoenfeld_covariates:
        rows.append({'cohort': name, 'variable': LABELS[covariate], 'chi2': test.loc[covariate, 'test_statistic'],
                     'p': test.loc[covariate, 'p']} | counts)
    total = test['test_statistic'].sum()
    rows.append({'cohort': name, 'variable': 'Global', 'chi2': total,
                 'p': chi2.sf(total, len(schoenfeld_covariates))} | counts)
tables['schoenfeld'] = pd.DataFrame(rows)
print(tables['schoenfeld'].round(3))


os.makedirs(os.path.dirname(results_path), exist_ok=True)
with pd.ExcelWriter(results_path) as writer:
    for sheet_name, table in tables.items():
        table.to_excel(writer, sheet_name=sheet_name, index=False)
