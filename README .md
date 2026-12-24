# Spam SMS Filter

AI Course Project by Abrar Ahmed
ID: 242031064

## Description
A system that checks an SMS and classifies it as **Spam** or **Not Spam**. The user pastes an SMS into a simple window and gets the result with a confidence percentage.

## Technology
- Python
- pandas, scikit-learn
- Tkinter (GUI)

## Method
1. **Dataset:** SMS Spam Collection (about 5,500 messages labeled ham or spam)
2. **Preprocessing:** lowercase, remove symbols, replace links and numbers with tokens
3. **Feature extraction:** TF-IDF (single words and word pairs, English stop words removed)
4. **Model:** Multinomial Naive Bayes
5. **Evaluation:** 80% training, 20% testing

## Results
| Metric | Value |
|---|---|
| Accuracy | 98.45% |
| Test messages | 1032 |
| False positives (normal marked spam) | 3 |
| False negatives (spam missed) | 13 |
| Spam precision / recall | 0.97 / 0.90 |

## Analysis and Design
- SDLC model: Waterfall
- Actor: User
- Functional requirements: enter SMS, preprocess text, classify, show result
- Non-functional requirements: fast response, accuracy above 95%, easy-to-use interface
- Diagrams: Use Case, DFD (Level 0 and 1), Flowchart

## How to Run
1. Install the libraries:
   ```
   pip install pandas scikit-learn
   ```
2. Keep `spam_sms_filter.py` and `spam.csv` in the same folder.
3. Run:
   ```
   python spam_sms_filter.py
   ```
4. Paste an SMS in the window and click **Check**.

## Files
- `spam_sms_filter.py`: model training and GUI
- `spam.csv`: dataset
- `README.md`: this file

## Limitations and Future Work
- Works on English SMS only
- Future work: Bangla SMS support, a larger dataset, a deep learning model
