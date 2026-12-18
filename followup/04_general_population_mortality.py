"""General population mortality
Canton of Geneva, 2018-2024. Crude annual and period mortality, and negative binomial model of monthly deaths
(period + calendar month, offset = log mean annual population). Rate ratios: pandemic vs other period.

Source: OCSTAT, tables T 01.03.5.01 (deaths by month, update 21.07.2026) and T 01.01.3.01 (resident population at 31 December, update 27.02.2026).
"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


results_path = '../data/tables/general_population.xlsx'

PERIOD_OF_YEAR = {2018: 'pre', 2019: 'pre', 2020: 'pandemic', 2021: 'pandemic',
                  2022: 'post', 2023: 'post', 2024: 'post'}

# deaths per month, January to December
DEATHS = {
    2018: [339, 276, 332, 247, 270, 282, 269, 230, 277, 303, 260, 308],
    2019: [306, 308, 277, 248, 278, 273, 281, 238, 257, 302, 299, 331],
    2020: [338, 307, 385, 456, 275, 258, 279, 265, 277, 345, 672, 407],
    2021: [325, 245, 262, 297, 255, 237, 240, 279, 257, 246, 274, 377],
    2022: [372, 304, 293, 277, 298, 282, 318, 275, 288, 317, 302, 396],
    2023: [329, 281, 296, 301, 299, 281, 288, 270, 284, 281, 329, 354],
    2024: [342, 280, 280, 284, 274, 262, 302, 270, 300, 318, 287, 356],
}

# resident population at 31 December
POPULATION = {2017: 498221, 2018: 501748, 2019: 506765, 2020: 508774,
              2021: 511921, 2022: 517802, 2023: 524379, 2024: 530246}

# mean of 31 December of previous and current year
MEAN_POPULATION = {year: (POPULATION[year - 1] + POPULATION[year]) / 2 for year in DEATHS}


tables = {}

tables['annual'] = pd.DataFrame([{'year': year, 'deaths': sum(DEATHS[year]), 'mean_population': MEAN_POPULATION[year],
                                  'rate_per_1000': 1000 * sum(DEATHS[year]) / MEAN_POPULATION[year]} for year in DEATHS])

period_rows = []
for period in ['pre', 'pandemic', 'post']:
    years = [year for year in DEATHS if PERIOD_OF_YEAR[year] == period]
    deaths = sum(sum(DEATHS[year]) for year in years)
    person_years = sum(MEAN_POPULATION[year] for year in years)
    period_rows.append({'period': period, 'deaths': deaths, 'person_years': person_years,
                        'rate_per_1000': 1000 * deaths / person_years})
tables['period'] = pd.DataFrame(period_rows)

print(tables['annual'].round(2))


monthly_df = pd.DataFrame([{'year': year, 'month': month + 1, 'deaths': deaths, 'population': MEAN_POPULATION[year]}
                           for year, months in DEATHS.items() for month, deaths in enumerate(months)])
monthly_df['period'] = pd.Categorical(monthly_df['year'].map(PERIOD_OF_YEAR), ['pandemic', 'pre', 'post'])
monthly_df['month'] = monthly_df['month'].astype('category')

# pandemic vs each other period: model fitted with that period as reference
irr_rows = []
for reference in ['pre', 'post']:
    formula = f"deaths ~ C(period, Treatment('{reference}')) + C(month)"
    model = smf.negativebinomial(formula, data=monthly_df, offset=np.log(monthly_df['population'])).fit(disp=0, maxiter=500)
    term = f"C(period, Treatment('{reference}'))[T.pandemic]"
    coefficient, standard_error = model.params[term], model.bse[term]
    irr_rows.append({'comparison': f'pandemic vs {reference}', 'IRR': np.exp(coefficient),
                     'lower': np.exp(coefficient - 1.96 * standard_error),
                     'upper': np.exp(coefficient + 1.96 * standard_error), 'p': model.pvalues[term]})
tables['negative_binomial'] = pd.DataFrame(irr_rows)

# overdispersion check
poisson_model = smf.glm(formula, data=monthly_df, family=sm.families.Poisson(),
                        offset=np.log(monthly_df['population'])).fit()
print(f"NB alpha = {model.params['alpha']:.4f}, Poisson dispersion = {poisson_model.pearson_chi2 / poisson_model.df_resid:.2f}")
print(tables['negative_binomial'].round(4))


os.makedirs(os.path.dirname(results_path), exist_ok=True)
with pd.ExcelWriter(results_path) as writer:
    for sheet_name, table in tables.items():
        table.to_excel(writer, sheet_name=sheet_name, index=False)
