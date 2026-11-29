import pandas as pd
import glob
import os

data_dir = '../data_processed/'
results_dir = '../results/'
os.makedirs(results_dir, exist_ok=True)

files = glob.glob(os.path.join(data_dir, '*_Final.csv'))
dictionary = []

for file in files:
    filename = os.path.basename(file).replace('_Final.csv', '')
    tech, country = filename.split('_')[0], filename.split('_')[1]

    df = pd.read_csv(file)

    # ---- THE FIX: replace column by NAME, not by iloc, and force [ns] ----
    date_col = df.columns[0]
    value_col = df.columns[1]
    df[date_col]  = pd.to_datetime(df[date_col]).astype('datetime64[ns]')
    df[value_col] = pd.to_numeric(df[value_col], errors='coerce')

    # Calculate metadata
    start_date    = df[date_col].iloc[0].strftime('%Y-%m-%d')
    end_date      = df[date_col].iloc[-1].strftime('%Y-%m-%d')
    num_weeks     = len(df)
    missing_weeks = int(df[value_col].isna().sum())
    peak_value    = df[value_col].max()
    peak_date     = df.loc[df[value_col].idxmax(), date_col].strftime('%Y-%m-%d')

    has_clear_peak = "Yes" if peak_value >= 90 else "No"

    dictionary.append({
        'Technology': tech,
        'Country': country,
        'Start_Date': start_date,
        'End_Date': end_date,
        'Total_Weeks': num_weeks,
        'Missing_Weeks': missing_weeks,
        'Peak_Date': peak_date,
        'Peak_Value': round(float(peak_value), 2),
        'Clear_Peak_Identified': has_clear_peak
    })

dict_df = pd.DataFrame(dictionary)
dict_df.to_csv(os.path.join(results_dir, 'data_dictionary.csv'), index=False)
print("Phase 1 Complete: Saved data_dictionary.csv")