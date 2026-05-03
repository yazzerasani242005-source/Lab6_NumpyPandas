import numpy as np
import pandas as pd

STUDENT_NAME = "Yazzer Asani"
STUDENT_ID = 250701

file_name = "Most Popular Programming Languages.csv"
df = pd.read_csv(file_name)

df['Month'] = pd.to_datetime(df['Month'])

language_columns = sorted(df.columns[1:])

last_three_digits = STUDENT_ID % 1000
language_index = last_three_digits % len(language_columns)
assigned_language = language_columns[language_index]

print("Student Name:", STUDENT_NAME)
print("Student ID:", STUDENT_ID)
print("Assigned Language:", assigned_language)

lang_data = df[['Month', assigned_language]].copy()
lang_data = lang_data.rename(columns={assigned_language: "Popularity"})

lang_data['Growth_Rate'] = lang_data['Popularity'].pct_change() * 100
lang_data['Moving_Avg'] = lang_data['Popularity'].rolling(window=6).mean()
lang_data['Moving_STD'] = lang_data['Popularity'].rolling(window=6).std()

growth_threshold = 5
decline_threshold = -5

conditions = [
    lang_data['Growth_Rate'] > growth_threshold,
    lang_data['Growth_Rate'] < decline_threshold
]
choices = ['Growth', 'Decline']

lang_data['Phase'] = np.select(conditions, choices, default='Stable')

summary_stats = lang_data['Popularity'].describe()

phase_counts = lang_data['Phase'].value_counts()

initial_popularity = lang_data['Popularity'].iloc[0]
final_popularity = lang_data['Popularity'].iloc[-1]
overall_growth = ((final_popularity - initial_popularity) / initial_popularity) * 100

print("\n--- Data Table (First 15 Rows) ---")
print(lang_data.head(15))

print("\n--- Statistical Summary ---")
print(summary_stats)

print("\n--- Growth Phase Counts ---")
print(phase_counts)

print("\n--- Key Performance Metrics ---")
print("Initial Popularity:", initial_popularity)
print("Final Popularity:", final_popularity)
print("Overall Growth Percentage:", overall_growth)

mean_growth = np.mean(lang_data['Growth_Rate'].dropna())
std_growth = np.std(lang_data['Growth_Rate'].dropna())

lifecycle_conditions = [
    (lang_data['Growth_Rate'] > 0) & (lang_data['Growth_Rate'] < mean_growth),
    (lang_data['Growth_Rate'] >= mean_growth),
    (lang_data['Growth_Rate'].abs() <= 1),
    (lang_data['Growth_Rate'] < 0) & (lang_data['Growth_Rate'] < (-1 * std_growth))
]
lifecycle_choices = ['Introduction', 'Growth', 'Maturity', 'Decline']

lang_data['Lifecycle_Phase'] = np.select(lifecycle_conditions, lifecycle_choices, default='Stable')

lifecycle_counts = lang_data['Lifecycle_Phase'].value_counts()
dominant_stage = lifecycle_counts.idxmax()

print("\n--- Lifecycle Phase Counts ---")
print(lifecycle_counts)

print("\nDominant Lifecycle Stage:", dominant_stage)