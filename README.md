# Domain-Stratified Early-Phase Forecasting of Technology Diffusion

**An Empirical Evaluation of Google Trends Data**  
**Course:** Time Series Analysis and Forecasting (DS-473)  
**Institution:** Department of Creative Technologies, Faculty of Computing & Artificial Intelligence, Air University, Islamabad  
**Instructor:** Dr. Qurat Ul Ain

## Team Members (Group 9)
| Name | Roll Number |
| :--- | :--- |
| Ahmed Ali Subhani | 242888 |
| Summaya Khalid Rao | 242850 |
| Hira Naseer | 242856 |
| Malaika Noor | 241984 |

---

## Overview
Can early-phase Google Trends search interest predict when an emerging technology will peak—before its lifecycle finishes? This project evaluates **60 weekly search-interest series** across **12 technologies**, **3 domains** (*AI*, *Hardware*, *Software*), and **5 regional markets** (*US, UK, India, Pakistan, Worldwide*).

By stratifying technologies by domain, fitting structural diffusion curves (**Bass**, **Logistic**, **Weibull**, **Gompertz**), and calibrating early-phase bias using domain-specific truncation windows (**40% Hardware/Software, 60% AI**), our framework outperforms classical time-series baselines while uncovering asymmetric global-to-local adoption lags for Pakistan.

---

## Key Findings
- **Dominant Diffusion Model (`N = 60` raw series):** **Weibull** won **33/60** series (55%), followed by **Logistic** (**15/60**, 25%) and **Bass** (**12/60**, 20%). **Gompertz** was picked 20 times by BIC but yielded **0/60** final wins under R² selection after forced inflection peaks produced 55.66-week (AI) and 51.69-week (Software) errors.
- **Calibration Accuracy (Out-of-Sample):**
  - **Hardware (40% truncation, `N = 15`):** `True = −0.17 + 1.01 × Early` | `R² = 0.997` | Row-LOOCV **2.40 wks** | LOTO-CV **4.65 wks**
  - **AI Platforms (60% truncation, `N = 9`):** `True = 4.44 + 0.60 × Early` | `R² = 0.985` | Row-LOOCV **4.81 wks** | LOTO-CV **32.87 wks**
  - **Software (40% truncation, `N = 3`):** `True = −20.08 + 2.08 × Early` | `R² = 0.996` | Exploratory only (`CV skipped, N < 4`)
- **Benchmark Comparison (Raw Data MAE):**
  | Model | MAE | Notes |
  | :--- | :--- | :--- |
  | **Diffusion Calibration (HW 40%)** | **2.40 wks** | Row-LOOCV (`n = 15`) |
  | **Diffusion Calibration (AI 60%)** | **4.81 wks** | Row-LOOCV (`n = 9`) |
  | Naive | 14.80 | `n = 55` |
  | ETS (Exponential Smoothing) | 16.05 | `n = 45` (10 dropped) |
  | Seasonal Naive (52-wk) | 19.60 | `n = 55` |
  | Prophet [9] | 22.06 | `n = 55` |
  | SARIMA (1,1,1)(1,1,1,52) | 90.76B | Diverged on raw spikes |
- **Statistical Robustness:**
  - **Fixed-Effects Slope Interaction (`N = 24, R² = 0.990`):** AI slope (`0.5967`) vs. Hardware slope (`1.0115`), difference `+0.4148` (`t = 3.878, p = 0.0009`).
  - **Historical-Median Baseline:** AI Row-LOOCV improved by **89.5%** (`4.81` vs. `45.62` wks; Wilcoxon `p = 0.0020`).
- **Pakistan Adoption Lag:** Utility AI lagged significantly behind global leaders (**ChatGPT: +56 wks vs. US, +80 vs. IN**; **Claude: +37 wks vs. US**), whereas viral hardware fads and sudden news events peaked immediately (**Rabbit R1, Humane AI Pin, DeepSeek: 0 wks vs. US**; **Apple Vision Pro: +1 wk**).
- **Gartner Hype Cycle Audit:** Empirical Google Trends classifications aligned with *Peak of Inflated Expectations* for hardware fads (*Rabbit R1*, *Humane AI Pin*), flagged sustained growth earlier than Gartner's *Innovation Trigger* for *ChatGPT* and *Claude*, and tracked developer coding agents (*Cursor AI*, *Bolt.new*, *Replit Agent*) absent from Gartner placements.

---

## Dataset Structure
12 technologies × 5 regions (`US, UK, IN, PK, WW`) = **60 weekly series**:
- **AI Platforms (5):** ChatGPT, Claude, Gemini, DeepSeek\*, PerplexityAI
- **Consumer Hardware (4):** Rabbit R1, Humane AI Pin, Meta Quest 3, Apple Vision Pro
- **Developer Software (3):** Cursor AI, Replit Agent, Bolt.new

*\*Five DeepSeek series span 99 weeks (<104-week minimum required for STL `period = 52`) and are excluded from STL decomposition only (`N = 55` valid decomposed series).*

### Trend Classification Taxonomy (`N = 55`)
- **Continuous Growth:** 36 (65.5%)
- **Spike & Crash (Fad):** 15 (27.3%)
- **Flat / No Interest:** 2 (3.6%)
- **Sustained Plateau (Utility):** 1 (1.8%) — Meta Quest 3 (UK)
- **Volatile / Mixed:** 1 (1.8%) — Humane AI Pin (WW)

---

## Repository Structure
```text
├── notebooks/
│   ├── Phase_2_to_5.ipynb              # STL, classification, diffusion fits, calibration, benchmarks, lag & robustness
│   └── Phase_6_Audit_and_Fixes.ipynb   # Final verification and audit scripts
├── data_processed/                     # Aligned weekly Google Trends CSVs (*_Final.csv)
├── data_decomposed/                    # STL Trend, Seasonal, and Residual outputs (*_Decomposed.csv)
├── results/
│   ├── seasonality_report.csv
│   ├── stationarity_results.csv
│   ├── trend_classifications.csv
│   ├── decay_rates.csv
│   ├── final_calibration_data_v2.csv
│   ├── empirical_lag_matrix.csv
│   └── gartner_validation_final.csv
├── report/
│   └── Group9_ProjectReport_IEEE_Final.pdf
├── presentation/
│   └── Group9_Project_Presentation_v4.pptx
└── README.md

Setup & Reproduction
Clone the repository:
git clone <your-repo-url>
cd <your-repo-folder>

Install dependencies:
pip install pandas numpy scipy statsmodels scikit-learn matplotlib seaborn prophet jupyter
Run the pipeline:
Open notebooks/Phase_2_to_5.ipynb and run cells sequentially.
