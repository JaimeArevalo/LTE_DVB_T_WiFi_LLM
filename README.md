# Classification Pipeline (DVB-T / WiFi / LTE)

This repository contains three Python classifiers that implement the same signal‑processing and classification pipeline, differing **only in the LLM backend used and slightly different prompts**:

- **ChatGPT (OpenAI)** → `classify_fullpaper_chatgpt.py`
- **Gemini (Google)** → `classify_fullpaper_gemini.py`
- **DeepSeek** → `classify_fullpaper_deepseek.py`

All three scripts perform **Signal Classification** for the following classes:

- **DVB‑T**
- **LTE**
- **WiFi**

Download the dataset from [Here](https://github.com/felixsuarez0727/LTE_DVB_T_WiFi_Dataset)

Uncompress the zip file and set the folders inside the folder dataset.
---

## 🚀 Features

### 1. **Signal Preprocessing**
Each script:
- Reads complex IQ samples from raw `.bin` files  
- Normalizes the signal  
- Handles real/imag data alignment  

### 2. **Feature Extraction**
The core extraction function (`compute_features_for_llm`) is the same across all scripts, producing >40 statistical descriptors:

- **High‑order raw moments:** 2nd, 3rd, 4th, 6th, 8th  
- **High‑order cumulants:** C4, C6, C8  
- **Normalized cumulant ratios**  
- **Magnitude & envelope statistics:** mean, variance, skewness, kurtosis  
- **PAPR** (Peak‑to‑Average Power Ratio)  
- **Estimated SNR**  
- **Autocorrelation (lag‑1)**  
- **16‑band FFT spectral summary**

These features are fed to the LLM as structured JSON‑like text.

---

## 🧠 LLM-Based Classification

Each script builds a prompt containing:

1. **Instruction ("I")**: Explains the meaning of the features and classification task  
2. **Context ("C")**: Provides exemplar labeled signals from the training pool  
3. **Statistics ("S")**: Provides the query signal’s extracted features  

The LLM must respond strictly with:
```json
{"Pred": "CLASS", "Conf": 0.87}
```

Each backend differs only in:
- API call implementation  
- Model name  
- LLM instructions (slightly different tuning per model)

---

## 📁 Input / Output

### Input Folders
- **Training/Exemplar pool** → used to generate examples inside the prompt  
- **Test folder** → contains `.bin` IQ files to classify  

### Output
Each script generates:
- A JSON file with:
  - metadata (accuracy, timing, model used)
  - per‑file predictions
- Confusion matrix images (via `ConfusionMatrixFromJSON`)
- Optional prompt logs (`--debug`)

Example output file:
```
results_gpt-5_20251120_213500.json
```

---

## ▶️ How to Run
### Setting Python Environment
```bash
python -m venv venv

CMD: .\venv\Scripts\activate.bat 
PowerShell: .\venv\Scripts\Activate.ps1
Bash: source venv/bin/activate  
```

## 🧱 Dependencies

Make sure to install:

```bash
pip install -r requirements.txt
```

Additional:
- DeepSeek → requires `DEEPSEEK_API_KEY`
- Gemini → requires `GEMINI_API_KEY`
- OpenAI → requires `OPENAI_API_KEY`

For PowerShell:

$env:DEEPSEEK_API_KEY = "PASTE THE API KEY"
$env:GEMINI_API_KEY = "PASTE THE API KEY"
$env:OPENAI_API_KEY = "PASTE THE API KEY"

---

### Basic usage:
```bash
python classify_fullpaper_<model>.py <pool_folder> <test_folder>
```

### Optional flags:
- `--debug` → save full prompts to `prompt_debug_logs/`
- `--limit N` → limit number of exemplars used in prompt

### Example:
```bash
python classify_fullpaper_chatgpt.py ./train_pool ./test_signals --debug --limit 5
```
### Gemini (2.5 Pro)
Gemini-2.5-Pro achieved a 90.6% accuracy rate, failing to classify three specific files correctly by identifying DVB-T signals as WiFi. The model took a total of 700.27 seconds (approximately 11.6 minutes) to finish, averaging 21.88 seconds per file. Although the script was configured to use four parallel workers, Gemini was still slower than the single-threaded DeepSeek model, suggesting higher per-call latency. The implementation uses the google.generativeai library with a prompt containing "Strong indicators" and "Critical rules," but the model struggled to differentiate classes in lower-confidence scenarios.

```bash
python .\classify_fullpaper_gemini.py .\dataset\train\ .\dataset\test\
```

![Confusion Matrix Percentage Values](pictures/confusion_matrix/confusion_matrix_gemini-2.5-pro_percentage_20251121_160946.jpg)

### ChatGPT (GPT-5)
Based on the analysis of the Python scripts and JSON results, ChatGPT-5 demonstrated perfect performance by correctly identifying all 32 DVB-T, LTE, and WiFi signals for a 100% accuracy rate. However, it was the slowest model tested, requiring over 15 minutes (913.76 seconds) to complete the batch, with an average processing time of 28.56 seconds per file. This high latency resulted from the script being restricted to a single worker, as the code explicitly notes that the API does not support multiple workers. The implementation utilizes the standard OpenAI Python client and an "I-C-S" (Instruction, Context, Status) prompt structure, which relies on the model's inherent knowledge of digital standards rather than explicit decision rules.

```bash
python .\classify_fullpaper_chatgtp.py .\dataset\train\ .\dataset\test\
```
![Confusion Matrix Percentage Values](pictures/confusion_matrix/confusion_matrix_gpt-5_percentage_20251121_181612.jpg)

### DeepSeek (R3)

DeepSeek-Chat proved to be the most efficient model, matching GPT-5’s 100% accuracy while operating significantly faster. It completed the task in just over 3.4 minutes (204.67 seconds), averaging 6.40 seconds per file, despite also being limited to a single thread. The implementation directs the OpenAI client to the DeepSeek base URL and employs a prompt strategy that includes specific "UNIVERSAL DECISION RULES," such as identifying cumulants as primary discriminators. This explicit chain-of-thought guidance likely contributed to its superior balance of speed and accuracy.

```bash
python .\classify_fullpaper_deepseek.py .\dataset\train\ .\dataset\test\
```

![Confusion Matrix Percentage Values](pictures/confusion_matrix/confusion_matrix_deepseek-chat_percentage_20251122_212010.jpg)
---

| Feature       | ChatGPT (GPT-5)  | DeepSeek (DeepSeek-Chat) | Gemini (Gemini-2.5-Pro)           |
| ------------- | ---------------- | ------------------------ | --------------------------------- |
| Accuracy      | 100% (32/32)     | 100% (32/32)             | 90.6% (29/32)                     |
| Total Time    | 913.76 sec       | 204.67 sec               | 700.27 sec                        |
| Avg Time/File | 28.56 sec        | 6.40 sec                 | 21.88 sec                         |
| Concurrency   | Single-threaded  | Single-threaded          | 4 Workers                         |
| Result        | Perfect but slow | Perfect and fast         | Good but prone to specific errors |

## 🧩 Differences Between Scripts

| Script | Backend | API | Workers Supported | Model Name |
|--------|---------|------|-------------------|------------|
| `classify_fullpaper_chatgpt.py` | OpenAI | `openai` | 1 | gpt‑5 |
| `classify_fullpaper_gemini.py` | Google Gemini | `google.generativeai` | yes | gemini‑2.5‑pro |
| `classify_fullpaper_deepseek.py` | DeepSeek | `OpenAI` client w/custom URL | 1 | deepseek‑chat |

Everything else—feature extraction, prompt building, JSON parsing, pipeline logic—is shared.

---

## 📊 Accuracy Metrics

Each classifier computes:
- Total predictions  
- Cleaned accuracy (confidence‑filtered)  
- Invalid/UNKNOWN count  
- Total & average processing time  

Confusion matrices are generated automatically.

---



## 📎 Notes

- `.bin` files must contain interleaved `float32` IQ data.  
- Scripts auto-normalize and handle odd-length arrays.  
- Worker count is limited for some APIs due to rate limits.  

---

## 🧪 Summary

This repository offers a unified testbed for evaluating **LLM-based transmission‑standard classification** using multiple AI backends with identical preprocessing and feature extraction.

- The dataset used in this work comes from:

    [1] J. Fontaine, Technology-Recognition-dataset-of-real-life-LTE-WiFi-and-DVB-T, GitHub, 2019. [\[Technology-Recognition-dataset-of-real-life-LTE-WiFi-and-DVB-T\]](https://github.com/JaronFontaine/Technology-Recognition-dataset-of-real-life-LTE-WiFi-and-DVB-T)

```
@misc{fontaine2019technology,
  author = {Fontaine, Jaron},
  title = {Technology Recognition Dataset of Real-Life LTE, WiFi, and DVB-T},
  year = {2019},
  howpublished = {Dataset, GitHub},
  url = {https://github.com/JaronFontaine/Technology-Recognition-dataset-of-real-life-LTE-WiFi-and-DVB-T},
  note = {Accessed: 2025-09-27}
}
```