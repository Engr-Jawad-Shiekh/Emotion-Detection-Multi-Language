# Emotion Detection in Text (English + Urdu)

![Emotion Classifier App Screenshot](./images/index.png)

A **Streamlit** web application that detects the emotion expressed in English text using Natural Language Processing (NLP), displays the result with an **emoji** and **Urdu translation**, visualizes class probabilities, and tracks usage metrics with SQLite.

---

## Features

- **Emotion Prediction (`Home`):** Enter any text to predict one of 8 emotions with a confidence score, matching emoji, Urdu translation, and an interactive **Altair** probability bar chart.
- **Usage & Model Monitoring (`Monitor`):** Tracks page visits and prediction history in a local SQLite database (`./data/data.db`) with **Altair** bar charts and a **Plotly** pie chart.
- **About (`About`):** Brief overview of the application and stack.

### Supported Emotions

| Emotion | Emoji | Urdu Translation |
|---|---|---|
| Anger | 😠 | غصہ |
| Disgust | 🤮 | نفرت |
| Fear | 😨😱 | خوف |
| Joy | 😂 | خوشی |
| Neutral | 😐 | غیر جانبدار |
| Sadness | 😔 | اداسی |
| Shame | 😳 | شرمندگی |
| Surprise | 😮 | حیرت |

*(The app also maps `happy` → 🤗 / خوش and `sad` → 😔 / اداس in its lookup dictionaries.)*

---

## Screenshots

| Page Metrics | Emotion Classifier Metrics |
|---|---|
| ![Page Metrics 1](./images/Page-Metrics-1.png) | ![Emotion Classifier Metrics](./images/Emotion-Classifier-Metrics.png) |

![Page Metrics 2](./images/Page-Metrics-2.png)

---

## Dataset & Methodology

- **Dataset:** 34,792 labeled text rows (`data/emotion_dataset.csv` and `data/emotion_dataset_raw.csv`, excluded from Git via `.gitignore`) covering the 8 emotions above.
- **Preprocessing:** Removing stop words, punctuation, and user handles, and converting text to lowercase (using `neattext` in the training notebook).
- **Model Pipeline:** Scikit-learn `Pipeline` (`CountVectorizer` + `LogisticRegression`) saved to `models/emotion_classifier_pipe_lr.pkl`.
  - Logistic Regression achieved **62%** accuracy on the test split.
  - Note: The saved pickle file was created with `scikit-learn 1.2.0`; loading it with a newer version emits a non-fatal `InconsistentVersionWarning`.

---

## Project Structure

```text
Emotion-Detection-in-Text/
├── app.py                              # Main Streamlit application
├── track_utils.py                      # SQLite logging helpers (page visits & predictions)
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── .gitignore                          # Git ignore rules
├── models/
│   └── emotion_classifier_pipe_lr.pkl  # Pretrained scikit-learn pipeline loaded by app.py
├── images/                             # Screenshots used in this README
├── data/                               # Local datasets & SQLite DB (gitignored)
└── notebooks/                          # Model training notebook (gitignored)
```

---

## Local Setup & Running

### 1. Clone the repository
```bash
git clone https://github.com/SannketNikam/Emotion-Detection-in-Text.git
cd Emotion-Detection-in-Text
```

### 2. Create and activate a virtual environment (recommended)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```
On macOS/Linux:
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit app
```bash
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

---

## Deployment Notes

### Streamlit Community Cloud (Recommended)
1. Push `app.py`, `track_utils.py`, `models/emotion_classifier_pipe_lr.pkl`, `requirements.txt`, `README.md`, and `images/` to GitHub (do **not** commit `venv/`, `.idea/`, `__pycache__/`, or the unused duplicate root `emotion_classifier_pipe_lr.pkl`).
2. Before deploying to a clean environment where `data/` does not exist (since `data/` is in `.gitignore`), make sure `track_utils.py` creates the `./data` folder before calling `sqlite3.connect('./data/data.db')` (e.g., `os.makedirs('./data', exist_ok=True)`).
3. In [Streamlit Community Cloud](https://share.streamlit.io/), select your GitHub repository, set the main file path to `app.py`, and deploy.

### Note on Vercel
Vercel does **not** natively support long-running Streamlit WebSocket servers. To deploy on Vercel, convert the inference logic into a Python serverless API (`FastAPI` or `Flask`) with a separate frontend (HTML/JS or Next.js), and replace local SQLite storage with an external database if you want persistent monitoring logs.

---

## Tech Stack

- **UI & Hosting:** Streamlit
- **Data & Visualization:** NumPy, Pandas, Altair, Plotly, Seaborn
- **Machine Learning & NLP:** scikit-learn, joblib, NeatText
- **Tracking & Storage:** SQLite (`sqlite3`), pytz
