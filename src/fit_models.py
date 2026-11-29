import pandas as pd
import numpy as np
import glob
import os
from scipy.optimize import curve_fit

data_dir = '../data_processed/'
results_dir = '../results/'
os.makedirs(results_dir, exist_ok=True)

# --- Model Definitions ---
def bass_model(t, p, q, m): return m * ((p + q)**2 / p) * np.exp(-(p + q) * t) / ((1 + (q / p) * np.exp(-(p + q) * t))**2)
def gompertz_model(t, a, b, c): return a * np.exp(-b * np.exp(-c * t))
def logistic_model(t, L, k, t0): return L / (1 + np.exp(-k * (t - t0)))
def weibull_model(t, A, k, lam): return A * (k / lam) * (t / lam)**(k - 1) * np.exp(-(t / lam)**k)

# --- Domain Mapper ---
def get_domain(tech_name):
    ai = ['ChatGPT', 'Gemini', 'DeepSeek', 'Claude', 'PerplexityAI']
    hardware = ['RabbitR1', 'HumaneAIPin', 'MetaQuest3', 'AppleVisionPro']
    software = ['CursorAI', 'BoltNew', 'ReplitAgent']
    if tech_name in ai: return 'AI'
    elif tech_name in hardware: return 'Hardware'
    elif tech_name in software: return 'Software'
    return 'Other'

# --- Main Loop ---
files = glob.glob(os.path.join(data_dir, '*_Final.csv'))
results = []

for file in files:
    filename = os.path.basename(file).replace('_Final.csv', '')
    tech, country = filename.split('_')[0], filename.split('_')[1]
    domain = get_domain(tech)
    
    df = pd.read_csv(file)
    t = np.arange(1, len(df) + 1)
    y = df.iloc[:, 1].values
    
    # Skip short or completely flat series
    if len(y) < 15 or np.max(y) < 5:
        continue

    max_y = np.max(y)
    row = {'Technology': tech, 'Country': country, 'Domain': domain, 'Data_Points': len(y)}
    
    # 1. Fit Bass
    try:
        # Dynamic initial guess: m is roughly the max value
        popt, _ = curve_fit(bass_model, t, y, p0=[0.01, 0.3, max_y], bounds=([0.0001, 0.001, max_y*0.5], [0.5, 2.0, max_y*2]), maxfev=50000)
        r2 = 1 - (np.sum((y - bass_model(t, *popt))**2) / np.sum((y - np.mean(y))**2))
        p, q, m = popt
        row.update({'Bass_R2': r2, 'Bass_PeakTime': np.log(q/p) / (p+q) if q > p else 0, 'Bass_PeakHeight': m})
    except: row.update({'Bass_R2': np.nan, 'Bass_PeakTime': np.nan, 'Bass_PeakHeight': np.nan})

    # 2. Fit Gompertz
    try:
        popt, _ = curve_fit(gompertz_model, t, y, p0=[max_y, 5, 0.02], bounds=([max_y*0.5, 0.01, 0.001], [max_y*2, 50, 0.5]), maxfev=50000)
        r2 = 1 - (np.sum((y - gompertz_model(t, *popt))**2) / np.sum((y - np.mean(y))**2))
        row.update({'Gompertz_R2': r2})
    except: row.update({'Gompertz_R2': np.nan})

    # 3. Fit Logistic
    try:
        popt, _ = curve_fit(logistic_model, t, y, p0=[max_y, 0.05, 50], bounds=([max_y*0.5, 0.001, 1], [max_y*2, 1.0, 300]), maxfev=50000)
        r2 = 1 - (np.sum((y - logistic_model(t, *popt))**2) / np.sum((y - np.mean(y))**2))
        L, k, t0 = popt
        row.update({'Logistic_R2': r2, 'Logistic_PeakTime': t0, 'Logistic_PeakHeight': L})
    except: row.update({'Logistic_R2': np.nan, 'Logistic_PeakTime': np.nan, 'Logistic_PeakHeight': np.nan})

    # 4. Fit Weibull
    try:
        popt, _ = curve_fit(weibull_model, t, y, p0=[max_y, 2, 10], bounds=([max_y*0.5, 0.1, 1], [max_y*2, 10, 100]), maxfev=50000)
        r2 = 1 - (np.sum((y - weibull_model(t, *popt))**2) / np.sum((y - np.mean(y))**2))
        A, k, lam = popt
        row.update({'Weibull_R2': r2, 'Weibull_PeakTime': lam * ((k - 1) / k)**(1 / k) if k > 1 else 1, 'Weibull_PeakHeight': A})
    except: row.update({'Weibull_R2': np.nan, 'Weibull_PeakTime': np.nan, 'Weibull_PeakHeight': np.nan})

    # Determine Best Model
    r2s = {k: row.get(f'{k}_R2', -99) for k in ['Bass', 'Gompertz', 'Logistic', 'Weibull']}
    best_model = max(r2s, key=r2s.get)
    
    row['Best_Model'] = best_model
    row['Best_R2'] = r2s[best_model]
    
    # Extract True Peak Time
    if best_model == 'Bass': row['True_PeakTime'] = row['Bass_PeakTime']
    elif best_model == 'Logistic': row['True_PeakTime'] = row['Logistic_PeakTime']
    elif best_model == 'Weibull': row['True_PeakTime'] = row['Weibull_PeakTime']
    else: row['True_PeakTime'] = np.nan 
        
    results.append(row)
    
    # Format the print statement to cleanly show 'nan' if it fails
    r2_display = f"{r2s[best_model]:.3f}" if not np.isnan(r2s[best_model]) else "FAILED"
    print(f"{tech:15s} ({country}): Best = {best_model:10s} (R2 = {r2_display})")

master_df = pd.DataFrame(results)
master_df.to_csv(os.path.join(results_dir, 'master_parameters2.csv'), index=False)
print(f"\nSaved to results/master_parameters.csv!")