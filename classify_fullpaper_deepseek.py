#!/usr/bin/env python3
"""
Enhanced AMC classification: DVB-T / WiFi / LTE
Features: cumulants, moments, magnitude stats, PAPR, normalized cumulants,
          spectral summary (16 bands), autocorrelation, envelope stats
Parallelized with ProcessPoolExecutor using ChatGPT API (OpenAI)
It works with deepseek!
"""

import os
import sys
import glob
import time
import json
import math
import numpy as np
from scipy.stats import skew, kurtosis
from concurrent.futures import ProcessPoolExecutor, as_completed
from openai import OpenAI


from gen_matrix import ConfusionMatrixFromJSON

# ============================================================
# Config
# ============================================================
MODEL_NAME = "deepseek-chat"
CONF_THRESHOLD = 0.60
DEBUG_PROMPT_DIR = "prompt_debug_logs"
NUM_WORKERS = 1 #DeepSeek does not support multiple workers

# ============================================================
# Utilities
# ============================================================
def read_iq_file(path):
    data = np.fromfile(path, dtype=np.float32)
    if data.size % 2 != 0:
        data = data[:-1]
    return data[0::2] + 1j*data[1::2]

def normalize_iq(iq):
    mu = np.mean(iq)
    sigma = np.std(iq)
    if sigma == 0:
        return iq - mu
    return (iq - mu)/sigma

# ============================================================
# Feature extraction
# ============================================================
def compute_features_for_llm(x):
    """Compute enhanced features for AMC classification"""
    x = normalize_iq(x)
    re, im = np.real(x), np.imag(x)
    mag = np.abs(x)
    n = len(x)

    # Moments
    def m(q,p):
        return np.mean((x**q) * np.conj(x**(p-q)))
    m2_0, m2_1 = m(2,2), m(2,1)
    m3_0 = m(3,3)
    m4_0, m4_1, m4_2 = m(4,4), m(4,1), m(4,2)
    m6_0, m6_3 = m(6,6), m(6,3)
    m8_0 = m(8,8)

    # Cumulants
    c4_0 = m4_0 - 3*m2_0**2
    c4_1 = m4_1 - 3*m2_1*m2_0
    c4_2 = m4_2 - abs(m2_0)**2 - 2*m2_1**2
    c6_0 = m6_0 - 15*m4_0*m2_0 + 30*m3_0**2
    c6_3 = m6_3 - 9*c4_2*m2_1 - 6*m2_1**2
    c8_0 = m8_0 - 28*m6_0*m2_0 - 35*m4_2 + 420*m4_0*m2_0**2 - 630*m4_0**2

    # Energy and SNR
    power = np.mean(mag**2)
    noise_var = np.median(np.abs(x - np.mean(x))**2)
    est_snr_db = 10*np.log10(power/(noise_var+1e-12))

    # PAPR
    papr = np.max(mag)**2/(np.mean(mag**2)+1e-12)

    # FFT summary: 16 bands
    fft_vals = np.fft.fft(x)
    fft_mag = np.abs(fft_vals)**2
    fft_bands = np.array_split(fft_mag, 16)
    fft_summary = [float(np.mean(band)/power) for band in fft_bands]

    # Envelope stats
    env_skew = skew(mag)
    env_kurt = kurtosis(mag)

    # Autocorrelation lag 1 (short-term)
    acf1 = np.corrcoef(mag[:-1], mag[1:])[0,1]

    # Feature dictionary
    features = {
        # Moments and cumulants
        'm2_0_re': float(np.real(m2_0)),
        'm2_0_im': float(np.imag(m2_0)),
        'm2_1_re': float(np.real(m2_1)),
        'm2_1_im': float(np.imag(m2_1)),
        'm3_0_re': float(np.real(m3_0)),
        'm4_0_re': float(np.real(m4_0)),
        'm4_2_re': float(np.real(m4_2)),
        'c4_0_re': float(np.real(c4_0)),
        'c4_0_abs': float(abs(c4_0)),
        'c4_1_re': float(np.real(c4_1)),
        'c4_2_re': float(np.real(c4_2)),
        'c4_2_abs': float(abs(c4_2)),
        'c6_0_re': float(np.real(c6_0)),
        'c6_3_re': float(np.real(c6_3)),
        'c6_0_over_m2_0': float(abs(c6_0/m2_0)) if abs(m2_0)>0 else 0.0,
        'c6_3_over_m2_1': float(abs(c6_3/m2_1)) if abs(m2_1)>0 else 0.0,
        'c8_0_re': float(np.real(c8_0)),

        # Basic stats
        'mean_re': float(np.mean(re)),
        'mean_im': float(np.mean(im)),
        'var_re': float(np.var(re)),
        'var_im': float(np.var(im)),
        'skew_re': float(skew(re)),
        'skew_im': float(skew(im)),
        'kurt_re': float(kurtosis(re)),
        'kurt_im': float(kurtosis(im)),

        # Magnitude stats
        'mag_mean': float(np.mean(mag)),
        'mag_var': float(np.var(mag)),
        'mag_skew': float(env_skew),
        'mag_kurt': float(env_kurt),
        'papr': float(papr),

        # Energy/SNR
        'power': float(power),
        'est_snr_db': float(round(est_snr_db,3)),

        # Autocorrelation
        'acf1': float(round(acf1,6)),

        # FFT bands
        **{f'fft_band_{i}': float(round(fft_summary[i],6)) for i in range(16)}
    }

    # Round all floats
    for k in features:
        if isinstance(features[k], float):
            features[k] = float(round(features[k],6))

    return features

# ============================================================
# Exemplars selection
# ============================================================
def select_exemplars_from_pool(pool_folder, class_prefixes, classes, max_total=None):
    per_class_files = {cls: [] for cls in classes}
    all_files = glob.glob(os.path.join(pool_folder, "*.bin"))
    for f in all_files:
        name = os.path.basename(f).lower()
        for pref, cls in zip(class_prefixes, classes):
            if name.startswith(pref):
                per_class_files[cls].append(f)
                break

    exemplars = []
    for cls in classes:
        files = per_class_files[cls]
        feats_list = []
        for f in files:
            try:
                x = read_iq_file(f)
                feats = compute_features_for_llm(x)
                feats_list.append((f, feats))
            except: continue
        feats_sorted = sorted(feats_list, key=lambda t: t[1]['est_snr_db'], reverse=True)
        for fpath, feats in feats_sorted:
            exemplars.append((feats, cls, fpath))
            if max_total and len(exemplars) >= max_total:
                return exemplars
    return exemplars

# ============================================================
# Prompt building 
# ============================================================
def linearize_stats(stats):
    keys = sorted(stats.keys())
    return "{ " + ", ".join(f"{k}: {stats[k]}" for k in keys) + " }"

def build_prompt_I_C_S(exemplars, query_stats, classes_list):
    I = (
    "You are an expert in digital communication and signal statistics.\n"
    "You will receive statistical descriptors extracted from a complex IQ signal:\n"
    "- high-order raw moments (2nd, 3rd, 4th, 6th, 8th)\n"
    "- high-order cumulants (4th, 6th, 8th) and normalized cumulant ratios\n"
    "- magnitude and envelope statistics (mean, variance, skewness, kurtosis)\n"
    "- PAPR and estimated SNR\n"
    "- short-lag autocorrelation\n"
    "- 16-band normalized FFT energy distribution\n"
    "\n"
    "CLASS DEFINITIONS:\n"
    "- DVB-T: high PAPR, large high-order cumulants, wide/even FFT energy spread.\n"
    "- WiFi: moderate PAPR, noticeable envelope skew/kurtosis, FFT with mid-band peaks.\n"
    "- LTE: low PAPR, smoother/smaller cumulants, moderately flat FFT shape.\n"
    "\n"
    "UNIVERSAL DECISION RULES (apply strictly):\n"
    "1. Cumulants and normalized cumulant ratios are the PRIMARY discriminators.\n"
    "2. Magnitude statistics and PAPR are SECONDARY discriminators.\n"
    "3. FFT bands are TERTIARY indicators, used only to break ties.\n"
    "4. Never classify using FFT similarity alone.\n"
    "5. Combine ALL features jointly as a multivariate pattern, not individually.\n"
    "6. If the features do not clearly match a class, return UNKNOWN.\n"
    "\n"
    "Your task: classify the signal.\n"
    "Reply ONLY with JSON of the form: {\"Pred\": \"CLASS\", \"Conf\": 0.87}.\n"
    f"Pred must be one of: {', '.join(classes_list)} (or UNKNOWN). Do NOT explain."
)

    C = "\n".join(f"Example {i}: {linearize_stats(f)} --> {lbl}" 
                  for i, (f, lbl, _) in enumerate(exemplars,1))
    S = f"Query: {linearize_stats(query_stats)}\nAnswer:"
    return I + "\n\n" + C + "\n\n" + S

# ============================================================
# JSON parsing & API call 
# ============================================================
def extract_first_json_object(text):
    start = None; depth=0
    for i,ch in enumerate(text):
        if ch=="{":
            if start is None: start=i
            depth+=1
        elif ch=="}" and start is not None:
            depth-=1
            if depth==0: return text[start:i+1]
    return None

def safe_load_json(txt):
    try: return json.loads(txt)
    except: 
        fixed = txt.replace("'", "\"").replace(",}", "}").replace(",]", "]")
        return json.loads(fixed)

def parse_model_response(text, classes_list):
    if not text: return "UNKNOWN", None, text
    obj_txt = extract_first_json_object(text)
    if obj_txt:
        try:
            o = safe_load_json(obj_txt)
            pred = o.get("Pred","UNKNOWN")
            conf = o.get("Conf",None)
            pred_low = pred.lower()
            for cls in classes_list:
                if pred_low.replace("-","") == cls.lower().replace("-",""):
                    pred = cls
                    break
            else: pred = pred.upper()
            if isinstance(conf,(int,float)):
                if conf>1.0: conf/=100.0
                conf = min(max(float(conf),0.0),1.0)
            else: conf = None
            return pred, conf, text
        except: pass
    return "UNKNOWN", None, text

# ============================================================
# DeepSeek call
# ============================================================
def call_deepseek_api(prompt):
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("Missing DEEPSEEK_API_KEY")

    client = OpenAI(
        api_key=api_key,
        base_url="https://api.deepseek.com"
    )

    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "You are an expert in digital communication standards."},
                {"role": "user", "content": prompt}
            ]
        )

        # 🔥 FIX: DeepSeek usa message.content, NO message["content"]
        text = resp.choices[0].message.content.strip()

        # Intento directo
        try:
            return json.loads(text)
        except:
            obj_txt = extract_first_json_object(text)
            if obj_txt:
                return safe_load_json(obj_txt)

            return {"Pred": "UNKNOWN", "Conf": 0}

    except Exception as e:
        raise RuntimeError(f"DeepSeek API error: {e}")



# ============================================================
# Worker
# ============================================================
def classify_single_file(args):
    filepath, exemplars, classes, prefixes, debug = args
    fname = os.path.basename(filepath)
    start = time.time()
    try:
        x = read_iq_file(filepath)
        feats = compute_features_for_llm(x)
    except Exception as e:
        return fname, "ERROR", None, 0.0, f"read error: {e}"

    prompt = build_prompt_I_C_S(exemplars, feats, classes)
    if debug:
        os.makedirs(DEBUG_PROMPT_DIR, exist_ok=True)
        with open(os.path.join(DEBUG_PROMPT_DIR,f"prompt_{fname.replace('/','_')}.txt"),"w") as f:
            f.write(prompt)
    try:
        model_json = call_deepseek_api(prompt)
        model_text = json.dumps(model_json)
    except Exception as e:
        print(f"API error: {e}")
        return fname,"ERROR",None,time.time()-start,f"API error: {e}"

    pred, conf, _ = parse_model_response(model_text, classes)
    elapsed = time.time()-start

    true_class = None
    for pref, cls in zip(prefixes, classes):
        if fname.lower().startswith(pref):
            true_class = cls
            break

    return fname, pred, conf, elapsed, true_class

# ============================================================
# Main loop
# ============================================================
def classify_folder_fullpaper(pool_folder, test_folder, classes, prefixes, debug=False, exemplar_limit=None):
    log_dir_json = './logs/jsons/'
    os.makedirs(log_dir_json, exist_ok=True)

    log_dir_console = './logs/console_logs/'
    os.makedirs(log_dir_console, exist_ok=True)

    console_log = []

    def log(msg):
        print(msg)
        console_log.append(msg)

    log("Selecting exemplars...")
    exemplars = select_exemplars_from_pool(pool_folder, prefixes, classes, exemplar_limit)
    log(f"Exemplars loaded: {len(exemplars)}")

    test_files = sorted(glob.glob(os.path.join(test_folder, "*.bin")))
    if not test_files:
        log("No .bin files found in test folder.")
        return

    log(f"Processing {len(test_files)} test files in parallel...\n")

    total = len(test_files)
    correct = cleaned_total = cleaned_correct = invalid = 0
    total_time = 0.0

    # JSON structure 
    results = {
        "metadata": {
            "model": MODEL_NAME,
            "confidence_threshold": CONF_THRESHOLD,
            "train_path": pool_folder,
            "test_path": test_folder,
            "total_files": total,
            "total_time_seconds": None,          
            "average_time_per_file": None,       
            "cleaned_accuracy": None,            
            "correct_predictions": None,    
            "incorrect_predictions": None,    
            "invalid_unknown": None              
        },
        "predictions": []
    }

    args_list = [(tf, exemplars, classes, prefixes, debug) for tf in test_files]
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as exe:
        futures = {exe.submit(classify_single_file,a): a[0] for a in args_list}
        for fut in as_completed(futures):
            fname = os.path.basename(futures[fut])
            try:
                fname, pred, conf, elapsed, true_class = fut.result()
            except Exception as e:
                log(f"{fname}: error -> {e}")

                results["predictions"].append({
                    "filename": fname,
                    "true_class": None,
                    "predicted_class": "ERROR",
                    "confidence": None,
                    "time_seconds": None,
                    "note": str(e)
                })
                continue

            total_time += elapsed
            conf_val = conf if isinstance(conf, (int, float)) else None
            conf_str = f"{conf_val*100:.1f}%" if conf_val is not None else "N/A"

            log(f"{fname:<40} | Pred: {pred:<10} | Conf: {conf_str:<6} | Time: {elapsed:6.2f}s")

            results["predictions"].append({
                "filename": fname,
                "true_class": true_class,
                "predicted_class": pred,
                "confidence": conf_val,
                "confidence_percent": conf_str,
                "time_seconds": float(round(elapsed, 6))
            })

            if true_class and pred == true_class:
                correct += 1

            if pred != "UNKNOWN" and conf and conf >= CONF_THRESHOLD:
                cleaned_total += 1
                if true_class and pred == true_class:
                    cleaned_correct += 1
            else:
                invalid += 1

    avg = (total_time / total) if total > 0 else 0.0
    cleaned_accuracy = (cleaned_correct / cleaned_total) if cleaned_total > 0 else 0.0

    results["metadata"]["total_time_seconds"] = float(round(total_time, 6))
    results["metadata"]["average_time_per_file"] = float(round(avg, 6))
    results["metadata"]["cleaned_accuracy"] = float(round(cleaned_accuracy, 6))
    results["metadata"]["correct_predictions"] = int(correct)
    results["metadata"]["incorrect_predictions"] = int(total - correct - invalid)
    results["metadata"]["invalid_unknown"] = int(invalid)

    log("\n=== RESULTS ===")
    if cleaned_total > 0:
        log(f"Cleaned accuracy: {100*cleaned_correct/cleaned_total:.2f}% ({cleaned_correct}/{cleaned_total})")
    else:
        log("Cleaned accuracy: 0% (no valid predictions)")
    log(f"Invalid/unknown: {invalid}/{total}")
    log(f"Total time: {total_time:.2f}s  |  Avg: {avg:.2f}s/file")

    ts = time.strftime("%Y%m%d_%H%M%S")
    
    # --- Guardar JSON ---
    try:
        output_file = log_dir_json + f"results_{MODEL_NAME}_{ts}.json"
         
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        log(f"\nJSON saved to: {output_file}")

        # Confusion matrix
        generator = ConfusionMatrixFromJSON(
            json_path=output_file,
            output_dir="./pictures/confusion_matrix/",
            classes=CLASSES,
            datetime_val=ts
        )
        cm, cm_percent = generator.generate_matrices()

    except Exception as e:
        log(f"Error saving JSON: {e}")

    # ============================================================
    # Save log file
    # ============================================================
    log_file = log_dir_console + f"log_{MODEL_NAME}_{ts}.txt"
    
    with open(log_file, "w", encoding="utf-8") as f:
        f.write("\n".join(console_log))

    log(f"Console log saved to: {log_file}")

# ============================================================
# CLI
# ============================================================
if __name__=="__main__":
    if len(sys.argv)<3:
        print("Usage: python classify_fullpaper_deepseek.py <folder_examples_pool> <folder_test> [--debug] [--limit N]")
        sys.exit(1)

    pool = sys.argv[1]
    test = sys.argv[2]
    debug_flag = "--debug" in sys.argv
    exemplar_limit = None
    if "--limit" in sys.argv:
        try: exemplar_limit = int(sys.argv[sys.argv.index("--limit")+1])
        except: exemplar_limit = None

    CLASSES = ["LTE","DVB-T","WiFi"]
    DEFAULT_PREFIXES = ["lte","dvbt","wf"]

    classify_folder_fullpaper(pool, test, CLASSES, DEFAULT_PREFIXES, debug_flag, exemplar_limit)
