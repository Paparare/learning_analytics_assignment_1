"""
Research Question:
    Does students' sense of belonging moderate the relationship between
    help-giving reply characteristics and perceived helpfulness in online
    peer interactions?

Dataset:
    Jeng, A., Bosch, N., & Perry, M. (2022). Data for: Sense of Belonging
    Predicts Perceived Helpfulness in Online Peer Help-Giving Interactions.
    University of Illinois at Urbana-Champaign.
    DOI: 10.13012/B2IDB-2872989_V1

Tools: Python 3 (pandas, numpy, matplotlib, seaborn, scipy, statsmodels)
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, chi2_contingency, ttest_ind
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from matplotlib.patches import Patch
import warnings
warnings.filterwarnings('ignore')

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 200,
    'savefig.bbox': 'tight',
})
sns.set_theme(style='whitegrid', font_scale=0.95)

PALETTE = ['#2563EB', '#F59E0B', '#10B981', '#EF4444', '#8B5CF6']

import os
OUTPUT_DIR = './output'
os.makedirs(OUTPUT_DIR, exist_ok=True)


print("=" * 70)
print("STEP 1: LOADING DATA")
print("=" * 70)

survey = pd.read_csv('survey-data_2022-07-08.csv', encoding='utf-8-sig')
examples = pd.read_csv('examples_2022-07-08.csv', encoding='utf-8-sig')

print(f"Survey data shape: {survey.shape[0]} rows × {survey.shape[1]} columns")
print(f"Unique participants: {survey['data.id'].nunique()}")
print(f"Examples per participant: {survey.groupby('data.id').size().unique()}")
print(f"Examples data: {examples.shape[0]} help-giving examples")
print(f"Missing values in survey: {survey.isnull().sum().sum()}")
print()

print("=" * 70)
print("STEP 2: DATA WRANGLING")
print("=" * 70)


belonging_items = ['bel_1', 'bel_2_r', 'bel_3', 'bel_4_r', 'bel_5_r', 'bel_6']
survey['belonging'] = survey[belonging_items].mean(axis=1)

def cronbach_alpha(item_df):
    k = item_df.shape[1]
    item_variances = item_df.var(axis=0, ddof=1).sum()
    total_variance = item_df.sum(axis=1).var(ddof=1)
    return (k / (k - 1)) * (1 - item_variances / total_variance)

participant_items = survey.groupby('data.id')[belonging_items].first()
alpha = cronbach_alpha(participant_items)

belonging_scores = survey.groupby('data.id')['belonging'].first()
print(f"Sense of Belonging (6 items):")
print(f"  Cronbach's α = {alpha:.3f}")
print(f"  M = {belonging_scores.mean():.2f}, SD = {belonging_scores.std():.2f}")
print(f"  Range: {belonging_scores.min():.2f} – {belonging_scores.max():.2f}")

participant_data = (survey.groupby('data.id')
                    .first()[['belonging', 'year', 'gender', 'race']]
                    .reset_index())

q33, q66 = participant_data['belonging'].quantile([0.333, 0.667])
participant_data['belonging_group'] = pd.cut(
    participant_data['belonging'],
    bins=[-np.inf, q33, q66, np.inf],
    labels=['Low', 'Medium', 'High']
)
print(f"\nBelonging groups (tertile split):")
print(f"  Low (≤ {q33:.2f}):    n = {(participant_data['belonging_group'] == 'Low').sum()}")
print(f"  Medium (≤ {q66:.2f}): n = {(participant_data['belonging_group'] == 'Medium').sum()}")
print(f"  High (> {q66:.2f}):   n = {(participant_data['belonging_group'] == 'High').sum()}")

survey = survey.merge(
    participant_data[['data.id', 'belonging_group']],
    on='data.id', how='left'
)

example_means = survey.groupby('example_num')['rating'].mean().reset_index()
example_means.columns = ['example_num', 'mean_rating']
examples_renamed = examples.rename(columns={'example': 'example_num'})
example_info = example_means.merge(examples_renamed, on='example_num')

eq33, eq66 = example_info['mean_rating'].quantile([0.333, 0.667])
example_info['reply_quality'] = pd.cut(
    example_info['mean_rating'],
    bins=[-np.inf, eq33, eq66, np.inf],
    labels=['Low Quality', 'Medium Quality', 'High Quality']
)

def classify_reply_strategy(row):
    """
    Classify help-giving reply
    """
    reply = str(row['help_giving_reply']).lower()

    has_formula = any(w in reply for w in [
        'formula', '=', 'equation', 'calculate', 'sqrt', 'multiply'
    ])
    has_procedure = any(w in reply for w in [
        'first,', 'step', '1)', '2)', 'need to', 'you will'
    ])
    has_content = has_formula or has_procedure

    has_reference = any(w in reply for w in [
        'page', 'textbook', 'workbook', 'see p.', 'lecture'
    ])

    has_social = any(w in reply for w in [
        "don't worry", "i was also", "not alone",
        "oh yeah", "those were tough", "same issue", "same problem",
        ":)"
    ])

    if has_content and has_social:
        return 'Content + Social'
    elif has_content:
        return 'Content Only'
    elif has_reference and has_social:
        return 'Reference + Social'
    elif has_reference:
        return 'Reference Only'
    elif has_social:
        return 'Social Only'
    else:
        return 'Other'

example_info['reply_strategy'] = example_info.apply(classify_reply_strategy, axis=1)

print("\n--- Reply Strategy Classification ---")
for _, row in example_info.sort_values('example_num').iterrows():
    print(f"  Example {row['example_num']:2d}: {row['reply_strategy']:<22s} "
          f"(mean rating = {row['mean_rating']:.2f})")

survey = survey.merge(
    example_info[['example_num', 'mean_rating', 'reply_quality', 'reply_strategy']],
    on='example_num', how='left'
)

year_labels = {1: 'Freshman', 2: 'Sophomore', 3: 'Junior', 4: 'Senior'}
gender_labels = {1: 'Woman/Non-binary', 2: 'Man'}
race_labels = {
    1: 'Asian/Asian American', 2: 'Black/African American',
    3: 'Hispanic/Latino', 4: 'White', 5: 'Other'
}
participant_data['gender_label'] = participant_data['gender'].map(gender_labels)
participant_data['year_label'] = participant_data['year'].map(year_labels)
participant_data['race_label'] = participant_data['race'].map(race_labels)

print("\n--- Demographics (N = 223) ---")
for col, label in [('year_label', 'Year'), ('gender_label', 'Gender'), ('race_label', 'Race')]:
    print(f"\n{label}:")
    counts = participant_data[col].value_counts()
    for category, n in counts.items():
        print(f"  {category}: {n} ({n / len(participant_data) * 100:.1f}%)")

print()


# fig 1


print("=" * 70)
print("STEP 3: GENERATING FIGURES")
print("=" * 70)

fig1, axes = plt.subplots(2, 2, figsize=(12, 10))
fig1.suptitle('Figure 1: Descriptive Overview of Survey Data',
              fontsize=14, fontweight='bold', y=1.01)

ax = axes[0, 0]
bel = participant_data['belonging']
ax.hist(bel, bins=15, color=PALETTE[0], alpha=0.7, edgecolor='white')
ax.axvline(bel.mean(), color='red', linestyle='--', linewidth=1.5,
           label=f'Mean = {bel.mean():.2f}')
ax.set_xlabel('Sense of Belonging (Composite Score)')
ax.set_ylabel('Number of Participants')
ax.set_title('(a) Distribution of Sense of Belonging')
ax.legend()

ax = axes[0, 1]
rating_counts = survey['rating'].value_counts().sort_index()
bars = ax.bar(rating_counts.index, rating_counts.values,
              color=PALETTE[1], alpha=0.8, edgecolor='white')
ax.set_xlabel('Helpfulness Rating')
ax.set_ylabel('Frequency')
ax.set_title('(b) Distribution of Helpfulness Ratings')
ax.set_xticks([1, 2, 3, 4, 5])
ax.set_xticklabels(['Not\nhelpful', 'Slightly\nhelpful', 'Somewhat\nhelpful',
                     'Helpful', 'Very\nhelpful'])
for bar, val in zip(bars, rating_counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
            str(val), ha='center', va='bottom', fontsize=9)

ax = axes[1, 0]
sorted_ex = example_info.sort_values('mean_rating')
strategy_colors = {
    'Content + Social': PALETTE[2], 'Content Only': PALETTE[0],
    'Reference + Social': PALETTE[3], 'Reference Only': PALETTE[4],
    'Social Only': PALETTE[1], 'Other': '#888888'
}
bar_colors = [strategy_colors.get(s, '#888888') for s in sorted_ex['reply_strategy']]
ax.barh(range(len(sorted_ex)), sorted_ex['mean_rating'],
        color=bar_colors, alpha=0.85, edgecolor='white')
ax.set_yticks(range(len(sorted_ex)))
ax.set_yticklabels([f"Ex {int(e)}" for e in sorted_ex['example_num']], fontsize=8)
ax.set_xlabel('Mean Helpfulness Rating')
ax.set_title('(c) Mean Rating by Example (colored by strategy)')
ax.axvline(3, color='grey', linestyle=':', alpha=0.5)
legend_elements = [Patch(facecolor=v, label=k)
                   for k, v in strategy_colors.items()
                   if k in sorted_ex['reply_strategy'].values]
ax.legend(handles=legend_elements, loc='lower right', fontsize=7)

ax = axes[1, 1]
sns.boxplot(data=participant_data, x='gender_label', y='belonging',
            palette=[PALETTE[0], PALETTE[1]], ax=ax, width=0.5)
ax.set_xlabel('Gender')
ax.set_ylabel('Sense of Belonging')
ax.set_title('(d) Belonging by Gender')

plt.tight_layout()
fig1.savefig(os.path.join(OUTPUT_DIR, 'figure1_overview.png'), dpi=200, bbox_inches='tight')
print("  Figure 1 saved: figure1_overview.png")


# fig 2

fig2, axes = plt.subplots(1, 2, figsize=(14, 6))
fig2.suptitle('Figure 2: Sense of Belonging Moderates Perceived Helpfulness '
              'Across Reply Strategies',
              fontsize=13, fontweight='bold', y=1.02)

ax = axes[0]
strategies_order = ['Social Only', 'Reference Only', 'Reference + Social',
                    'Content Only', 'Content + Social']
filtered = survey[survey['reply_strategy'].isin(strategies_order)]
interaction_means = (filtered.groupby(['belonging_group', 'reply_strategy'])['rating']
                     .mean().reset_index())
pivot = interaction_means.pivot(index='reply_strategy',
                                columns='belonging_group', values='rating')
pivot = pivot.reindex(strategies_order)

x = np.arange(len(strategies_order))
width = 0.25
group_colors = {'Low': PALETTE[3], 'Medium': PALETTE[1], 'High': PALETTE[2]}

for i, group in enumerate(['Low', 'Medium', 'High']):
    if group in pivot.columns:
        vals = pivot[group].values
        bars = ax.bar(x + (i - 1) * width, vals, width,
                      label=f'{group} Belonging',
                      color=group_colors[group], alpha=0.85, edgecolor='white')
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.03,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=7)

ax.set_xticks(x)
ax.set_xticklabels(strategies_order, rotation=20, ha='right', fontsize=8)
ax.set_ylabel('Mean Helpfulness Rating')
ax.set_title('(a) Mean Rating by Belonging Group × Reply Strategy')
ax.legend(fontsize=8)
ax.set_ylim(0, 5.2)

ax = axes[1]
quality_colors = {'Low Quality': PALETTE[3], 'Medium Quality': PALETTE[1],
                  'High Quality': PALETTE[2]}
quality_markers = {'Low Quality': 'o', 'Medium Quality': 's', 'High Quality': '^'}

for quality in ['Low Quality', 'Medium Quality', 'High Quality']:
    subset = survey[survey['reply_quality'] == quality]
    agg = subset.groupby('data.id').agg(
        {'belonging': 'first', 'rating': 'mean'}
    ).reset_index()

    ax.scatter(agg['belonging'], agg['rating'], alpha=0.3, s=20,
               color=quality_colors[quality], marker=quality_markers[quality],
               label=quality)

    coeffs = np.polyfit(agg['belonging'], agg['rating'], 1)
    fit_fn = np.poly1d(coeffs)
    x_line = np.linspace(agg['belonging'].min(), agg['belonging'].max(), 100)
    ax.plot(x_line, fit_fn(x_line), color=quality_colors[quality], linewidth=2)

ax.set_xlabel('Sense of Belonging (Composite Score)')
ax.set_ylabel('Mean Helpfulness Rating')
ax.set_title('(b) Belonging vs. Rating by Reply Quality')
ax.legend(fontsize=8)

plt.tight_layout()
fig2.savefig(os.path.join(OUTPUT_DIR, 'figure2_interaction.png'), dpi=200, bbox_inches='tight')
print("  Figure 2 saved: figure2_interaction.png")


# fig 3

fig3, axes = plt.subplots(1, 2, figsize=(13, 5.5))
fig3.suptitle('Figure 3: Social Support Mentions and Belonging',
              fontsize=13, fontweight='bold', y=1.02)

ax = axes[0]
ss_rate = survey.groupby('belonging_group')['social_support'].mean().reset_index()
bars = ax.bar(ss_rate['belonging_group'], ss_rate['social_support'] * 100,
              color=[PALETTE[3], PALETTE[1], PALETTE[2]],
              alpha=0.85, edgecolor='white', width=0.5)
for bar, val in zip(bars, ss_rate['social_support'] * 100):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
            f'{val:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
ax.set_xlabel('Belonging Group')
ax.set_ylabel('% Mentioning Social Support')
ax.set_title('(a) Social Support Mention Rate by Belonging Group')
ax.set_ylim(0, max(ss_rate['social_support'] * 100) * 1.4)

ax = axes[1]
heatmap = survey.groupby(['belonging_group', 'social_support'])['rating'].mean().unstack()
heatmap.columns = ['No SS Mention', 'SS Mention']
sns.heatmap(heatmap, annot=True, fmt='.2f', cmap='YlOrRd', ax=ax,
            linewidths=1, linecolor='white',
            cbar_kws={'label': 'Mean Rating'})
ax.set_xlabel('Social Support Mentioned in Explanation')
ax.set_ylabel('Belonging Group')
ax.set_title('(b) Mean Rating by Belonging × Social Support Mention')

plt.tight_layout()
fig3.savefig(os.path.join(OUTPUT_DIR, 'figure3_social_support.png'), dpi=200, bbox_inches='tight')
print("  Figure 3 saved: figure3_social_support.png")


# fig 4

fig4, axes = plt.subplots(1, 2, figsize=(13, 5.5))
fig4.suptitle('Figure 4: Response Engagement Patterns',
              fontsize=13, fontweight='bold', y=1.02)

ax = axes[0]
sns.boxplot(data=survey, x='belonging_group', y='resp_len',
            order=['Low', 'Medium', 'High'],
            palette=[PALETTE[3], PALETTE[1], PALETTE[2]],
            ax=ax, width=0.5, showfliers=False)
ax.set_xlabel('Belonging Group')
ax.set_ylabel('Open-Ended Response Length (characters)')
ax.set_title('(a) Explanation Length by Belonging Group')

ax = axes[1]
participant_agg = survey.groupby('data.id').agg({
    'belonging': 'first',
    'rating': 'mean',
    'social_support': 'mean',
    'resp_len': 'mean'
}).reset_index()

ax.scatter(participant_agg['belonging'], participant_agg['rating'],
           alpha=0.5, s=30, color=PALETTE[0], edgecolors='white', linewidth=0.5)

coeffs = np.polyfit(participant_agg['belonging'], participant_agg['rating'], 1)
fit_fn = np.poly1d(coeffs)
x_line = np.linspace(participant_agg['belonging'].min(),
                     participant_agg['belonging'].max(), 100)
ax.plot(x_line, fit_fn(x_line), color=PALETTE[3], linewidth=2)

r, p = pearsonr(participant_agg['belonging'], participant_agg['rating'])
ax.set_xlabel('Sense of Belonging')
ax.set_ylabel('Mean Helpfulness Rating (per participant)')
ax.set_title(f'(b) Belonging vs. Mean Rating (r = {r:.3f}, p = {p:.3f})')

plt.tight_layout()
fig4.savefig(os.path.join(OUTPUT_DIR, 'figure4_engagement.png'), dpi=200, bbox_inches='tight')
print("  Figure 4 saved: figure4_engagement.png")

print()


print("=" * 70)
print("STEP 4: STATISTICAL ANALYSES")
print("=" * 70)

print("\n--- TABLE 1: Participant Demographics (N = 223) ---\n")
print(f"{'Variable':<25s} {'Category':<25s} {'n':>5s} {'%':>8s}")
print("-" * 65)

for col, label in [('year_label', 'Year'), ('gender_label', 'Gender'),
                    ('race_label', 'Race/Ethnicity')]:
    counts = participant_data[col].value_counts()
    first = True
    for category, n in counts.items():
        var_name = label if first else ''
        print(f"{var_name:<25s} {category:<25s} {n:>5d} {n / 223 * 100:>7.1f}%")
        first = False
    print()


print("\nTABLE 2\n")

survey['belonging_c'] = survey['belonging'] - survey['belonging'].mean()
survey['social_support_c'] = survey['social_support'] - survey['social_support'].mean()
survey['reply_quality_num'] = survey['reply_quality'].map({
    'Low Quality': 0, 'Medium Quality': 1, 'High Quality': 2
})

model1 = smf.ols('rating ~ belonging_c', data=survey).fit(
    cov_type='cluster', cov_kwds={'groups': survey['data.id']}
)

model2 = smf.ols('rating ~ belonging_c * social_support_c', data=survey).fit(
    cov_type='cluster', cov_kwds={'groups': survey['data.id']}
)

model3 = smf.ols(
    'rating ~ belonging_c * reply_quality_num + social_support_c',
    data=survey
).fit(cov_type='cluster', cov_kwds={'groups': survey['data.id']})

print(f"{'Predictor':<35s} {'Model 1':>18s} {'Model 2':>18s} {'Model 3':>18s}")
print("-" * 90)

def format_coef(model, param):
    if param not in model.params:
        return '—'
    b = model.params[param]
    se = model.bse[param]
    p = model.pvalues[param]
    stars = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else '†' if p < 0.10 else ''
    return f"{b:.3f} ({se:.3f}){stars}"

rows = [
    ('Intercept', 'Intercept'),
    ('Belonging (centered)', 'belonging_c'),
    ('Social support (centered)', 'social_support_c'),
    ('Belonging × Social support', 'belonging_c:social_support_c'),
    ('Reply quality: Medium', 'reply_quality_num[T.1]'),
    ('Reply quality: High', 'reply_quality_num[T.2]'),
    ('Belonging × Quality: Medium', 'belonging_c:reply_quality_num[T.1]'),
    ('Belonging × Quality: High', 'belonging_c:reply_quality_num[T.2]'),
]

for label, param in rows:
    m1 = format_coef(model1, param)
    m2 = format_coef(model2, param)
    m3 = format_coef(model3, param)
    print(f"{label:<35s} {m1:>18s} {m2:>18s} {m3:>18s}")

print("-" * 90)
print(f"{'R²':<35s} {model1.rsquared:>18.3f} {model2.rsquared:>18.3f} {model3.rsquared:>18.3f}")
print()
print("Note: Cluster-robust SE (clustered by participant). †p < .10, *p < .05, ***p < .001.")



print("\n\n TABLE 3 ---\n")

survey_filtered = survey[survey['reply_strategy'].isin(strategies_order)]
anova_model = smf.ols(
    'rating ~ C(belonging_group) * C(reply_strategy)',
    data=survey_filtered
).fit()
anova_table = anova_lm(anova_model, typ=2)

print(f"{'Source':<30s} {'SS':>10s} {'df':>6s} {'F':>10s} {'p':>12s}")
print("-" * 70)
for source, row in anova_table.iterrows():
    label = source.replace('C(', '').replace(')', '').replace(':', ' × ')
    if source == 'Residual':
        print(f"{label:<30s} {row['sum_sq']:>10.2f} {int(row['df']):>6d} {'—':>10s} {'—':>12s}")
    else:
        p_str = '< .001***' if row['PR(>F)'] < 0.001 else f"{row['PR(>F)']:.3f}"
        print(f"{label:<30s} {row['sum_sq']:>10.2f} {int(row['df']):>6d} "
              f"{row['F']:>10.2f} {p_str:>12s}")
print()
print("Note: ***p < .001.")


print("\nT 4\n")

corr_vars = ['belonging', 'rating', 'social_support', 'resp_len']
corr_labels = ['Belonging', 'Rating', 'SS Mention', 'Resp. Length']

print(f"{'Variable':<15s}", end='')
for label in corr_labels:
    print(f" {label:>14s}", end='')
print()
print("-" * 72)

for i, (var_i, label_i) in enumerate(zip(corr_vars, corr_labels)):
    print(f"{label_i:<15s}", end='')
    for j, var_j in enumerate(corr_vars):
        if j < i:
            print(f" {'':>14s}", end='')  # below diagonal: blank
        elif j == i:
            print(f" {'—':>14s}", end='')
        else:
            r, p = pearsonr(participant_agg[var_i], participant_agg[var_j])
            stars = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
            print(f" {f'{r:.3f}{stars}':>14s}", end='')
    print()

print()
print("Note: *p < .05, **p < .01, ***p < .001.")


print("\n EFFECT SIZES\n")

high = survey[survey['belonging_group'] == 'High']['rating']
low = survey[survey['belonging_group'] == 'Low']['rating']
pooled_sd = np.sqrt((high.std()**2 + low.std()**2) / 2)
d = (high.mean() - low.mean()) / pooled_sd
print(f"Cohen's d (High vs Low belonging on rating): {d:.3f}")

# t-test
t, p = ttest_ind(high, low)
print(f"Independent t-test: t = {t:.3f}, p = {p:.4f}")

print("\nMean Rating by Belonging Group:")
for grp in ['Low', 'Medium', 'High']:
    subset = survey[survey['belonging_group'] == grp]['rating']
    print(f"  {grp:>8s}: M = {subset.mean():.3f}, SD = {subset.std():.3f}, n = {len(subset)}")

# Chi-square
print()
ct = pd.crosstab(survey['belonging_group'], survey['social_support'])
chi2, p_chi, dof, expected = chi2_contingency(ct)
cramers_v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
print(f"Chi-square (belonging group × social support):")
print(f"  χ²({dof}) = {chi2:.2f}, p = {p_chi:.4f}, Cramér's V = {cramers_v:.3f}")

# correlation
r, p = pearsonr(participant_agg['belonging'], participant_agg['rating'])
print(f"\nParticipant-level correlation (belonging × mean rating):")
print(f"  r = {r:.3f}, p = {p:.4f}")

print()
print("=" * 70)
print("ALL ANALYSES COMPLETE")
print(f"Figures saved to: {os.path.abspath(OUTPUT_DIR)}/")
print("=" * 70)
