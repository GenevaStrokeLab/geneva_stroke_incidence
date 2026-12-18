"""Standardized mortality ratios (Supplementary Table 9)
SMR against the general population of Geneva.
- 90-day survivors (landmark): person-time from day 90 after onset to death or 2024-12-31
- whole cohort: person-time from onset

Person-time split by calendar year, attained age group (0-59, 60-79, 80+) and month since stroke.
Expected deaths = person-time x sex-, age- and year-specific Geneva mortality rates. 95% CI: Byar's approximation.
Period comparison: Poisson regression of observed deaths, offset log(expected), pandemic as reference;
crude and adjusted for log(time since stroke) (monthly bands, value = band midpoint).
"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import chi2


data_path = '../data/data.xlsx'
# Office cantonal de la statistique (OCSTAT), Geneva, statistique.ge.ch, sheets 'Male' and 'Female' compiled from:
# deaths per year by age group and sex: T 01.03.5.03, Décès selon le groupe d'âges et le sexe, depuis 1969
#   (downloaded February 2026)
deaths_path = '../data/deaths_total.xls'
# resident population at 31 December by five-year age group:
#   T 01.01.1.03B, Population résidante masculine selon le groupe d'âges quinquennal, depuis 2000
#   T 01.01.1.03C, Population résidante féminine selon le groupe d'âges quinquennal, depuis 2000
population_path = '../data/general_population_age.xls'
results_path = '../data/tables/smr.xlsx'

DAYS_PER_YEAR = 365.25
MONTH_DAYS = DAYS_PER_YEAR / 12
LANDMARK_DAYS = 90

# no death date: alive at end of follow-up
END_OF_FOLLOW_UP = pd.Timestamp('2024-12-31')

STROKE_TYPES = {'Ischemic stroke': 'IS', 'Intracerebral hemorrhage': 'ICH'}

# column records consent: 'Non' = refusal
CONSENT_COLUMN = 'Patient refuses use of data for research'

PERIOD_OF_YEAR = {2018: 'pre', 2019: 'pre', 2020: 'pandemic', 2021: 'pandemic',
                  2022: 'post', 2023: 'post', 2024: 'post'}
REFERENCE_PERIOD = 'pandemic'

# 7 years x 2 sexes x 3 age groups
N_RATE_STRATA = 42

# OCSTAT age bands of the deaths file
DEATHS_AGE_GROUPS = {
    '<1': '0-59', '1 - 9': '0-59', '10 - 19': '0-59', '20 - 29': '0-59', '30 - 39': '0-59',
    '40 - 49': '0-59', '50 - 59': '0-59', '60 - 69': '60-79', '70 - 79': '60-79',
    '80 - 89': '80+', '90+': '80+',
}


def population_age_group(label):
    """OCSTAT population rows ('0', '1 - 4', '5 - 9', ..., '95 et plus') to 0-59 / 60-79 / 80+."""
    text = str(label).strip()
    if text in ('', 'nan') or 'Total' in text:
        return None
    if text in ('0', '1 - 4'):
        return '0-59'
    if ' - ' in text:
        lower, upper = (int(age) for age in text.split(' - '))
        if upper <= 59:
            return '0-59'
        if lower >= 60 and upper <= 79:
            return '60-79'
        if lower >= 80:
            return '80+'
        return None
    if 'plus' in text or '+' in text:
        return '80+'
    return None


# Geneva mortality rates: deaths / resident population, per year, sex and age group
rates = []
for sex in ['Male', 'Female']:
    deaths_df = pd.read_excel(deaths_path, sheet_name=sex)
    deaths_df = deaths_df.rename(columns={deaths_df.columns[0]: 'year'})
    deaths_df['year'] = pd.to_numeric(deaths_df['year'], errors='coerce')
    deaths_df = deaths_df.dropna(subset=['year']).melt(id_vars='year', var_name='age_band', value_name='deaths')
    deaths_df['age_group'] = deaths_df['age_band'].map(DEATHS_AGE_GROUPS)
    deaths_df = deaths_df.dropna(subset=['age_group']).groupby(['year', 'age_group'], as_index=False)['deaths'].sum()

    population_df = pd.read_excel(population_path, sheet_name=sex)
    population_df = population_df.rename(columns={population_df.columns[0]: 'age_row'})
    population_df['age_group'] = population_df['age_row'].apply(population_age_group)
    year_columns = [column for column in population_df.columns if str(column).strip().isdigit()]
    population_df = (population_df.dropna(subset=['age_group'])
                     .melt(id_vars='age_group', value_vars=year_columns, var_name='year', value_name='population')
                     .groupby(['year', 'age_group'], as_index=False)['population'].sum())

    deaths_df['year'] = deaths_df['year'].astype(int)
    population_df['year'] = population_df['year'].astype(int)
    rates.append(deaths_df.merge(population_df, on=['year', 'age_group']).assign(sex=sex))

rates_df = pd.concat(rates, ignore_index=True)
rates_df['rate'] = rates_df['deaths'] / rates_df['population']
rates_df = rates_df[rates_df['year'].between(2018, 2024)][['year', 'sex', 'age_group', 'deaths', 'population', 'rate']]
assert len(rates_df) == N_RATE_STRATA


raw_df = pd.read_excel(data_path, sheet_name='Database')

# first-ever ischemic stroke or ICH, no refusal
included = ((raw_df['FirstStroke'] == 1) & raw_df['Type of event'].isin(STROKE_TYPES)
            & (raw_df[CONSENT_COLUMN] != 'Non'))
raw_df = raw_df[included].reset_index(drop=True)

patients_df = pd.DataFrame({
    'subtype': raw_df['Type of event'].map(STROKE_TYPES),
    # 1 = male, 2 = female
    'sex': raw_df['Sex'].astype(str).str.strip().map({'1': 'Male', '2': 'Female'}),
    'dob': pd.to_datetime(raw_df['DOB'].astype(str), format='%Y%m%d', errors='coerce'),
    'onset': pd.to_datetime(raw_df['onset_date'], errors='coerce'),
    'death': pd.to_datetime(raw_df['5Y Death date'], errors='coerce'),
})
patients_df = patients_df[patients_df['onset'].notna()].reset_index(drop=True)

days_to_death = (patients_df['death'] - patients_df['onset']).dt.days
patients_df['early_death'] = days_to_death.notna() & (days_to_death < LANDMARK_DAYS)
patients_df['exit'] = patients_df['death'].where(patients_df['death'].notna(), END_OF_FOLLOW_UP).clip(upper=END_OF_FOLLOW_UP)
print(len(patients_df), patients_df['early_death'].sum())


def age_group_at(dob, date):
    if date < dob + pd.DateOffset(years=60):
        return '0-59'
    return '60-79' if date < dob + pd.DateOffset(years=80) else '80+'


def months_since(onset, date):
    return int((date - onset).days // MONTH_DAYS)


def day_number(date):
    return (date - pd.Timestamp('1900-01-01')).days


def split_follow_up(dob, onset, start, end):
    """Split [start, end) at 1 January, 60th/80th birthdays and every month since onset.

       start   1 Jan    60th birthday         1 Jan      end
         |-------|------------|-----------------|---------|
    """
    birthday_60, birthday_80 = day_number(dob + pd.DateOffset(years=60)), day_number(dob + pd.DateOffset(years=80))
    onset_day, start_day, end_day = day_number(onset), day_number(start), day_number(end)
    new_years = [day_number(pd.Timestamp(year=year, month=1, day=1)) for year in range(start.year + 1, end.year + 2)]
    months = [onset_day + k * MONTH_DAYS for k in range(int((start_day - onset_day) // MONTH_DAYS) + 1,
                                                       int((end_day - onset_day) // MONTH_DAYS) + 2)]
    cuts = sorted({cut for cut in new_years + months + [birthday_60, birthday_80] if start_day < cut < end_day}
                  | {start_day, end_day})

    pieces = []
    for piece_start, piece_end in zip(cuts[:-1], cuts[1:]):
        middle = (piece_start + piece_end) / 2
        year = (pd.Timestamp('1900-01-01') + pd.Timedelta(days=piece_start)).year
        age_group = '0-59' if middle < birthday_60 else ('60-79' if middle < birthday_80 else '80+')
        pieces.append((year, age_group, int((middle - onset_day) // MONTH_DAYS), (piece_end - piece_start) / DAYS_PER_YEAR))
    return pieces


def byar(observed, expected):
    lower = 0.5 * chi2.ppf(0.025, 2 * observed) / expected if observed > 0 else 0.0
    upper = 0.5 * chi2.ppf(0.975, 2 * (observed + 1)) / expected
    return observed / expected, lower, upper


def person_time(cohort):
    """Person-time with expected deaths, and observed deaths, per stratum."""
    cohort_df = patients_df[~patients_df['early_death']] if cohort == 'landmark' else patients_df

    rows = []
    for _, patient in cohort_df.iterrows():
        start = patient['onset'] + pd.Timedelta(days=LANDMARK_DAYS) if cohort == 'landmark' else patient['onset']
        for year, age_group, month, years in split_follow_up(patient['dob'], patient['onset'], start, patient['exit']):
            rows.append({'subtype': patient['subtype'], 'sex': patient['sex'], 'year': year,
                         'age_group': age_group, 'month': month, 'py': years})
    person_time_df = pd.DataFrame(rows).merge(rates_df[['year', 'sex', 'age_group', 'rate']], on=['year', 'sex', 'age_group'], how='left')
    assert person_time_df['rate'].notna().all()
    person_time_df['exp'] = person_time_df['py'] * person_time_df['rate']

    deaths_df = cohort_df[cohort_df['death'].notna() & (cohort_df['death'] <= END_OF_FOLLOW_UP)].copy()
    deaths_df['year'] = deaths_df['death'].dt.year
    deaths_df['age_group'] = [age_group_at(dob, death) for dob, death in zip(deaths_df['dob'], deaths_df['death'])]
    deaths_df['month'] = [months_since(onset, death) for onset, death in zip(deaths_df['onset'], deaths_df['death'])]
    deaths_df['obs'] = 1

    for df in (person_time_df, deaths_df):
        df['period'] = df['year'].map(PERIOD_OF_YEAR)
        df['all'] = 'total'
    return person_time_df, deaths_df


def smr_table(person_time_df, deaths_df, by):
    table = person_time_df.groupby(by).agg(exp=('exp', 'sum'), py=('py', 'sum')).join(deaths_df.groupby(by)['obs'].sum())
    table['obs'] = table['obs'].fillna(0)
    table[['smr', 'lower', 'upper']] = [byar(observed, expected) for observed, expected in zip(table['obs'], table['exp'])]
    table['obs'] = table['obs'].astype(int)
    return table.reset_index().rename(columns={by: 'stratum'})


def compare_periods(person_time_df, deaths_df):
    """SMR ratios vs pandemic, crude and adjusted for log(time since stroke)."""
    table = (person_time_df.groupby(['period', 'month'])['exp'].sum().to_frame()
             .join(deaths_df.groupby(['period', 'month'])['obs'].sum()).fillna(0).reset_index())
    table = table[table['exp'] > 0]

    # band midpoint; first band starts at day 90
    band_start = np.maximum(table['month'] * MONTH_DAYS, LANDMARK_DAYS)
    table['years_since_stroke'] = (band_start + (table['month'] + 1) * MONTH_DAYS) / 2 / DAYS_PER_YEAR
    table['log_years_since_stroke'] = np.log(table['years_since_stroke'])

    rows = []
    for model_name, adjustment in [('crude', ''), ('adjusted_log_tss', ' + log_years_since_stroke')]:
        model = smf.glm(f"obs ~ C(period, Treatment('{REFERENCE_PERIOD}'))" + adjustment, table,
                        family=sm.families.Poisson(), offset=np.log(table['exp'])).fit()
        ci = model.conf_int()
        for period in ['pre', 'post']:
            term = f"C(period, Treatment('{REFERENCE_PERIOD}'))[T.{period}]"
            rows.append({'model': model_name, 'comparison': f'{period} vs {REFERENCE_PERIOD}', 'ratio': np.exp(model.params[term]),
                         'lower': np.exp(ci.loc[term, 0]), 'upper': np.exp(ci.loc[term, 1]), 'p': model.pvalues[term]})
        if adjustment:
            term = 'log_years_since_stroke'
            rows.append({'model': model_name, 'comparison': 'log(time since stroke), per e-fold', 'ratio': np.exp(model.params[term]),
                         'lower': np.exp(ci.loc[term, 0]), 'upper': np.exp(ci.loc[term, 1]), 'p': model.pvalues[term]})
    return rows


smr_tables, comparison_rows = [], []
for cohort in ['landmark', 'whole']:
    person_time_df, deaths_df = person_time(cohort)
    for group in ['ALL', 'IS', 'ICH']:
        group_person_time_df = person_time_df if group == 'ALL' else person_time_df[person_time_df['subtype'] == group]
        group_deaths_df = deaths_df if group == 'ALL' else deaths_df[deaths_df['subtype'] == group]

        for by in ['period', 'year', 'age_group', 'all']:
            table = smr_table(group_person_time_df, group_deaths_df, by)
            smr_tables.append(table.assign(cohort=cohort, group=group, by=by))

        # period comparison in 90-day survivors only
        if cohort == 'landmark':
            comparison_rows += [{'group': group} | row for row in compare_periods(group_person_time_df, group_deaths_df)]

smr_df = pd.concat(smr_tables, ignore_index=True)
smr_df = smr_df[['cohort', 'group', 'by'] + [column for column in smr_df if column not in ('cohort', 'group', 'by')]]
comparison_df = pd.DataFrame(comparison_rows)

print(smr_df[(smr_df['cohort'] == 'landmark') & (smr_df['group'] == 'ALL') & (smr_df['by'] == 'period')].round(2))


print(comparison_df.round(3))


os.makedirs(os.path.dirname(results_path), exist_ok=True)
with pd.ExcelWriter(results_path) as writer:
    smr_df.to_excel(writer, sheet_name='SMR', index=False)
    comparison_df.to_excel(writer, sheet_name='Period comparison', index=False)
    rates_df.to_excel(writer, sheet_name='Population rates', index=False)
