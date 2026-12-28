# AI Code Detector

Estimates a 0–100 "AI suspicion" score for a coding submission from how it was typed, not from the code itself. A Streamlit app lets you explore the data and score a new submission.

## Results

| Model | Mean absolute error (76 test rows) |
| --- | ---: |
| Always predict the training mean | 31.4 |
| **K-nearest neighbours (k = 4)** | **10.8** |

The feature set and `k` were chosen using the same rows that produce this score, so expect a somewhat higher error on new data. A separate test set or nested cross-validation would give a fairer estimate.

## How it works

1. Start with 400 submissions and remove 20 with outlying keystroke counts.
2. Keep features whose correlation with the score passes a threshold.
3. Standardise the features and average the scores of the 4 most similar submissions.

The six features are total keystrokes, variation in time between keys, backspace ratio, pasted-character ratio, time on the problem and time to first key. Pasted-character ratio has the strongest correlation with the score (0.68).

## Run it

```bash
git clone https://github.com/skyaax/ai_code_detector_ut.git
cd ai_code_detector_ut
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run main.py
```

- **Explore:** filter submissions and see how the score varies with each feature.
- **Predict:** enter typing measurements to get a score and the closest past submissions.

## Files

- `notebook.ipynb`: cleaning, feature selection, training and evaluation
- `main.py`: Streamlit app
- `data-4.csv`, `data-4-cleaned.csv`: original and cleaned data
- `knn_model.joblib`, `scaler.joblib`: trained model and scaler

## Limitations

The dataset is small, and the score is only an estimate. It is not evidence that someone used AI and should not be used to accuse anyone.
