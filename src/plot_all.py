import pandas as pd
import matplotlib.pyplot as plt
import glob
import os

data_dir = '../data_processed/'
plot_dir = '../plots/'
os.makedirs(plot_dir, exist_ok=True)

files = glob.glob(os.path.join(data_dir, '*_Final.csv'))
print(f"Found {len(files)} files to plot.")

for file in files:
    filename = os.path.basename(file)
    try:
        df = pd.read_csv(file)

        # Force nanosecond precision (what matplotlib expects) and pass numpy arrays
        dates  = pd.to_datetime(df.iloc[:, 0]).astype('datetime64[ns]').to_numpy()
        values = pd.to_numeric(df.iloc[:, 1], errors='coerce').to_numpy()

        plt.figure(figsize=(10, 4))
        plt.plot(dates, values, color='blue', linewidth=2)

        title = filename.replace('_Final.csv', '').replace('_', ' ')
        plt.title(f"Trend Verification: {title}", fontweight='bold')
        plt.xlabel("Date")
        plt.ylabel("Normalized Interest (0-100)")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        plt.savefig(os.path.join(plot_dir, f"{title}.png"))
        plt.close()

    except Exception as e:
        print(f"Error plotting {filename}: {e}")

print("All plots saved to the 'plots' folder!")