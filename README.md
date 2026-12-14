# Trust Over Verification
### Predicting Reliance on AI Chatbots and Social Media for Health Decisions with Interpretable Machine Learning

**Rayane Berro & Hala Damaj** · M2 Data Science · Lebanese University · 2026

📄 [Paper (IEEE format)](paper/Trust_Over_Verification_paper.pdf) · 🌐 [Live demo](https://berrorayane123.github.io/AI-Health-Reliance/demo/) · 📓 [Notebook](notebook/ML_Model_Reliance.ipynb) · 🎤 [Presentation](paper/presentation.pptx)

---

## Overview
More and more people use ChatGPT or social media to understand symptoms, medications and test results. This project asks **who actually makes health decisions based on these sources, and why**.

We collected a questionnaire (**N = 108**), analysed it with **statistics (SPSS)**, and built an **interpretable machine learning model** that predicts reliance on new people and explains each prediction.

![Framework](figures/Fig_Framework.png)

## Key findings
| | |
|---|---|
| **Say–do gap** | 63.9% said they would follow their doctor over AI, yet **52.8%** had made a health decision mainly based on AI or social media |
| **Main driver** | **Trust in AI**: each one-point increase multiplies the odds of reliance by **2.64** (logistic regression) |
| **Habits** | Frequent AI use and asking AI first: **71%** of those who ask AI first relied on it, vs **26%** of those who contact a doctor first |
| **No effect** | Verification behaviour, health literacy, age, gender and education |
| **Final model** | Compact logistic regression (19 factors): **AUC 0.73** on unseen participants vs **0.50** for a baseline |

**In short: people rely on AI for health decisions because they trust it, not because they verified the information.**

<p align="center">
  <img src="figures/Fig_AITrust.png" width="48%">
  <img src="figures/Fig_FirstAction.png" width="48%">
</p>

## Methods
**Statistics (SPSS 23)**
- Descriptive statistics and Cronbach's alpha
- Chi-square / Fisher's exact tests (Cramér's V) and Mann-Whitney U tests (effect size r)
- Benjamini-Hochberg FDR correction across 21 tests
- Binary logistic regression (odds ratios, Nagelkerke R², Hosmer-Lemeshow, VIF, ROC)

**Machine learning (Python, scikit-learn, XGBoost, SHAP)**
- Preprocessing pipeline (one-hot encoding, scaling) fitted inside each fold to avoid data leakage
- Five classifiers (LR, Decision Tree, Random Forest, SVM, XGBoost) tuned with **nested cross-validation**
- **Overfitting check** (training vs test AUC, learning curves) and regularisation
- Compact interpretable model, baseline comparison and **SHAP** explanations

| Model | AUC (nested CV) |
|---|---|
| **Logistic regression** | **0.733** |
| Random forest | 0.722 |
| SVM | 0.699 |
| XGBoost | 0.647 |
| Decision tree | 0.625 |

<p align="center">
  <img src="figures/Fig_Overfitting.png" width="45%">
  <img src="figures/Fig_Compact.png" width="51%">
</p>

## Interactive demo
The [web demo](https://berrorayane123.github.io/AI-Health-Reliance/demo/) runs the final model in the browser: build a profile and see the predicted chance of reliance, how each answer contributes to it, and the single change that would move it most.

<p align="center"><img src="figures/Fig_Demo.png" width="45%"></p>

## Repository structure
| Folder | Content |
|---|---|
| `paper/` | IEEE-style paper (PDF) and presentation |
| `notebook/` | Machine learning notebook and the cleaned, anonymised dataset (`clean_data.csv`) |
| `spss/` | SPSS data (`.sav`), all outputs (`.spv`) and labels syntax |
| `reports/` | Detailed results of every step (SPSS and ML) and the final model report |
| `figures/` | Figures used in the paper |
| `demo/` | Interactive web demo (`index.html` + `model_compact.js`) |

## How to run
- **Notebook:** open `notebook/ML_Model_Reliance.ipynb` (Python 3.12) and select *Run All*. The first cell installs the required libraries.
- **SPSS:** open `spss/Questionnaire_108.sav` (data) or `spss/SPSS_All_Results.spv` (all outputs).
- **Demo:** open `demo/index.html` in a browser, or use the [live version](https://berrorayane123.github.io/AI-Health-Reliance/demo/).

## Limitations
Small convenience sample (N = 108), mostly aged 18–24 in Lebanon; self-reported, cross-sectional data, so the results show associations, not causes. The demo is a research tool, not medical advice.
