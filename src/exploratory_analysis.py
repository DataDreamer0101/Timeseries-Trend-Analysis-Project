import pandas as pd
import numpy as np
import glob
import os
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss

data_dir    = '../data_processed/'
results_dir = '../results/'
plot_dir    = '../plots/'
os.makedirs(results_dir, exist_ok=True)
os.makedirs(plot_dir,    exist_ok=True)

files = glob.glob(os.path.join(data_dir, '*_Final.csv'))
stationarity_results = []

print("Running Stationarity Tests...")
for file in files:
    filename = os.path.basename(file).replace('_Final.csv', '')
    df = pd.read_csv(file)
    value_col = df.columns[1]

    # drop NaNs so ADF/KPSS see a clean series
    series = pd.to_numeric(df[value_col], errors='coerce').dropna().to_numpy()

    adf_p  = np.nan
    kpss_p = np.nan
    try:
        adf_p = adfuller(series, autolag='AIC')[1]
    except Exception:
        pass
    try:
        kpss_p = kpss(series, regression='c', nlags='auto')[1]
    except Exception:
        pass

    # distinguish "test failed" from "test said non-stationary"
    adf_verdict  = 'Error' if pd.isna(adf_p)  else ('Yes' if adf_p  < 0.05 else 'No')
    kpss_verdict = 'Error' if pd.isna(kpss_p) else ('Yes' if kpss_p > 0.05 else 'No')

    stationarity_results.append({
        'Series':          filename,
        'ADF_p_value':     adf_p,
        'ADF_Stationary':  adf_verdict,
        'KPSS_p_value':    kpss_p,
        'KPSS_Stationary': kpss_verdict,
    })

stat_df = pd.DataFrame(stationarity_results)
stat_df.to_csv(os.path.join(results_dir, 'stationarity_results.csv'), index=False)
print("Saved stationarity_results.csv")

# ---- STL on representative series ----
representative_series = ['ChatGPT_WW_Final.csv', 'HumaneAIPin_WW_Final.csv']
print("Running STL Decomposition...")

for target in representative_series:
    file_path = os.path.join(data_dir, target)
    if not os.path.exists(file_path):
        print(f"  skip (missing): {target}")
        continue

    df = pd.read_csv(file_path)
    date_col  = df.columns[0]
    value_col = df.columns[1]

    # ---- THE FIX: replace column by name + force [ns] ----
    df[date_col]  = pd.to_datetime(df[date_col]).astype('datetime64[ns]')
    df[value_col] = pd.to_numeric(df[value_col], errors='coerce')

    # set a proper DatetimeIndex, regular weekly frequency, fill gaps
    df = df.set_index(date_col).asfreq('W-SUN')
    df[value_col] = df[value_col].interpolate('linear').ffill().bfill()

    if len(df) < 2 * 52:
        print(f"  skip (too short for period=52): {target} len={len(df)}")
        continue

    stl = STL(df[value_col], period=52, robust=True)
    res = stl.fit()

    fig = res.plot()
    fig.set_size_inches(12, 8)
    fig.suptitle(f"STL Decomposition: {target}", fontsize=14, fontweight='bold')

    plot_name = target.replace('_Final.csv', '_STL.png')
    fig.savefig(os.path.join(plot_dir, plot_name), bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved STL plot: {plot_name}")

print("Phase 2 Complete: All exploratory analysis done.")