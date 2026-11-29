import os
import re
import numpy as np
import pandas as pd
import spacy
from scipy import stats

# ==============================================================================
# 1. FILE CONFIGURATION
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_EXCEL = os.path.join(BASE_DIR, "OpenAlex_Philology_IntroLitReview_EN_2021_2023.xlsx")
FALLBACK_TEXT_DIR = os.path.join(BASE_DIR, "corpus_intro_litreview_en")
CLEANED_DIR = os.path.join(BASE_DIR, "cleaned_intro_litreview_en")

OUTPUT_REPORT_XLSX = os.path.join(BASE_DIR, "AcademicWeight_IntroLitReview_Report.xlsx")
OUTPUT_CORPUS_CSV = os.path.join(BASE_DIR, "Updated_Corpus_IntroLitReview_60.csv")

os.makedirs(CLEANED_DIR, exist_ok=True)

print("Loading spaCy language model (en_core_web_sm)...")
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    os.system("python3 -m spacy download en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

nlp.max_length = 2_000_000


# ==============================================================================
# 2. PUBLISHER HEADER/FOOTER & PDF ARTIFACT CLEANING
# ==============================================================================
def clean_intro_litreview_text(raw_text: str) -> str:
    """
    Removes PDF extraction noise specific to Intro/LitReview corpora:
    - Inline copyright notices (Cambridge, Frontiers, Benjamins, etc.)
    - Running headers/footers with journal names, page ranges, ISSN, and DOIs
    - Hyphenated line-breaks and ligatures (ﬁ -> fi, ﬂ -> fl)
    """
    if not raw_text:
        return ""

    # Normalize Unicode ligatures
    text = raw_text.replace("ﬁ", "fi").replace("ﬂ", "fl")

    # Rejoin hyphenated line breaks
    text = re.sub(r'(\w+)-\s*\n\s*(\w+)', r'\1\2', text)
    text = re.sub(r'\s+', ' ', text)

    # Remove inline Cambridge / Elsevier / Frontiers / Benjamins copyright blocks
    text = re.sub(
        r'©\s*The Author\(s\).*?Published online by Cambridge University Press',
        ' ',
        text,
        flags=re.IGNORECASE
    )
    text = re.sub(
        r'Published online by Cambridge University Press',
        ' ',
        text,
        flags=re.IGNORECASE
    )
    text = re.sub(
        r'This is an Open Access article, distributed under the terms of the Creative Commons Attribution licence.*?(?:properly cited\.|4\.0/\))',
        ' ',
        text,
        flags=re.IGNORECASE
    )

    # Remove ISSN, DOI strings, and URLs
    text = re.sub(r'\b\d{4}-\d{3}[\dX]/\d+\s*\$\d+\.\d+\b', ' ', text)
    text = re.sub(r'https?://\S+|www\.\S+|doi:\s*10\.\d{4,9}/\S+|10\.\d{4,9}/[-._;()/:A-Za-z0-9]+', ' ', text, flags=re.IGNORECASE)

    # Remove running headers like "572 Language in Society 52:4 (2023) AUTHOR NAME"
    text = re.sub(
        r'\b\d{1,4}\s+Language in Society\s+\d+[:\(]\d+[\)\d\s–-]*[A-Z\s]{3,40}(?=\s+[a-z\(])',
        ' ',
        text
    )

    text = re.sub(r'\s+', ' ', text).strip()
    return text


def benjamini_hochberg(p_values):
    p_arr = np.asarray(p_values, dtype=float)
    n = len(p_arr)
    ranked_indices = np.argsort(p_arr)
    sorted_p = p_arr[ranked_indices]

    ranks = np.arange(1, n + 1)
    adjusted = sorted_p * n / ranks
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)

    result = np.empty(n, dtype=float)
    result[ranked_indices] = adjusted
    return result


# ==============================================================================
# 3. CALIBRATION CONSTANTS FROM app.py (Humanities - Intro / Literature Review)
# ==============================================================================
SYNTAX_LABELS = {"acl", "advcl", "parataxis", "dislocated", "appos", "conj"}

MU_MDD, SIGMA_MDD = 2.540, 0.350
MU_SYN, SIGMA_SYN = 0.1116, 0.038
MU_IMP, SIGMA_IMP = 0.4683, 0.050
MU_SEM, SIGMA_SEM = 0.2517, 0.050

TARGET_PROD = 0.585
TARGET_STYL = 0.125
TARGET_MAT  = 0.100
TARGET_STAT = 0.072

MAX_STYL = TARGET_STYL + 0.08
MAX_STAT = TARGET_STAT + 0.07
WINDOW_SIZE = 200


def analyze_intro_app_sync(rel_path: str):
    if pd.isna(rel_path):
        return [np.nan] * 12

    raw_rel = str(rel_path).strip()
    candidate_1 = os.path.join(BASE_DIR, raw_rel)
    candidate_2 = os.path.join(FALLBACK_TEXT_DIR, os.path.basename(raw_rel))

    if os.path.exists(candidate_1):
        file_path = candidate_1
    elif os.path.exists(candidate_2):
        file_path = candidate_2
    else:
        print(f"[Error] File not found: {raw_rel}")
        return [np.nan] * 12

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        raw_text = f.read()

    text = clean_intro_litreview_text(raw_text)

    cleaned_save_path = os.path.join(CLEANED_DIR, os.path.basename(file_path))
    with open(cleaned_save_path, "w", encoding="utf-8") as out_f:
        out_f.write(text)

    doc = nlp(text)
    tokens_words = [t for t in doc if t.is_alpha]
    total_tokens = len(tokens_words)

    if total_tokens < 20:
        return [total_tokens] + [np.nan] * 11

    # --- 7 Non-Overlapping Markedness Metrics ---
    m_material = sum(1 for t in tokens_words if 9 <= len(t.text) <= 10) / total_tokens
    m_semantic = sum(1 for t in tokens_words if t.pos_ == "NOUN") / total_tokens
    m_implicational = sum(
        1 for t in tokens_words if t.head != t and any(c.is_alpha for c in t.children)
    ) / total_tokens

    syntax_marked_cnt = 0
    total_dist = 0
    num_rel = 0

    for sent in doc.sents:
        sent_words = [t for t in sent if t.is_alpha]
        word_idx_map = {t.i: idx for idx, t in enumerate(sent_words)}

        for token in sent_words:
            if token.head != token and token.head.i in word_idx_map:
                total_dist += abs(word_idx_map[token.i] - word_idx_map[token.head.i])
                num_rel += 1
                if token.dep_ in SYNTAX_LABELS:
                    syntax_marked_cnt += 1

    mdd = round(total_dist / num_rel, 3) if num_rel > 0 else 0.0
    m_abstract_syntax = (syntax_marked_cnt / num_rel) if num_rel > 0 else 0.0

    lemmas = [t.lemma_.lower() for t in tokens_words]
    if total_tokens <= WINDOW_SIZE:
        m_productive = len(set(lemmas)) / total_tokens
    else:
        ttr_windows = [
            len(set(lemmas[i : i + WINDOW_SIZE])) / WINDOW_SIZE
            for i in range(total_tokens - WINDOW_SIZE + 1)
        ]
        m_productive = sum(ttr_windows) / len(ttr_windows)

    m_stylistic = sum(1 for t in tokens_words if t.pos_ in {"ADJ", "ADV"}) / total_tokens
    m_statistical = sum(1 for t in tokens_words if len(t.text) > 10) / total_tokens

    # --- Two-Component PASI Calculation (from app.py) ---
    syn_balance = np.exp(-(
        ((mdd - MU_MDD) ** 2) / (2 * (SIGMA_MDD ** 2)) +
        ((m_abstract_syntax - MU_SYN) ** 2) / (2 * (SIGMA_SYN ** 2)) +
        ((m_implicational - MU_IMP) ** 2) / (2 * (SIGMA_IMP ** 2))
    ))

    s_prod = 1.0 / (1.0 + np.exp(-22.0 * (m_productive - TARGET_PROD)))
    s_mat  = 1.0 / (1.0 + np.exp(-25.0 * (m_material - TARGET_MAT)))
    s_sem  = np.exp(-((m_semantic - MU_SEM) ** 2) / (2 * (SIGMA_SEM ** 2)))

    if m_stylistic < TARGET_STYL:
        s_styl = 1.0 / (1.0 + np.exp(-30.0 * (m_stylistic - TARGET_STYL)))
    elif m_stylistic > MAX_STYL:
        s_styl = np.exp(-((m_stylistic - MAX_STYL) ** 2) / (2 * (0.04 ** 2)))
    else:
        s_styl = 1.0

    if m_statistical < TARGET_STAT:
        s_stat = 1.0 / (1.0 + np.exp(-25.0 * (m_statistical - TARGET_STAT)))
    elif m_statistical > MAX_STAT:
        s_stat = np.exp(-((m_statistical - MAX_STAT) ** 2) / (2 * (0.035 ** 2)))
    else:
        s_stat = 1.0

    markedness_density = (
        0.35 * s_prod +
        0.25 * s_styl +
        0.15 * s_mat +
        0.15 * s_sem +
        0.10 * s_stat
    )

    pasi_raw = 100.0 * (0.40 * syn_balance + 0.60 * markedness_density)
    pasi_score = round(max(5.0, min(pasi_raw, 100.0)), 1)

    return [
        total_tokens,
        pasi_score,
        round(syn_balance * 100, 1),
        round(markedness_density * 100, 1),
        mdd,
        round(m_abstract_syntax * 100, 2),
        round(m_material * 100, 2),
        round(m_semantic * 100, 2),
        round(m_implicational * 100, 2),
        round(m_productive * 100, 2),
        round(m_stylistic * 100, 2),
        round(m_statistical * 100, 2)
    ]


if __name__ == "__main__":
    if not os.path.exists(INPUT_EXCEL):
        raise FileNotFoundError(
            f"Excel file '{INPUT_EXCEL}' not found.\n"
            f"Files inside {BASE_DIR}: {os.listdir(BASE_DIR)}"
        )

    df = pd.read_excel(INPUT_EXCEL) if INPUT_EXCEL.endswith(".xlsx") else pd.read_csv(INPUT_EXCEL)

    metric_cols = [
        "PASI (%)",
        "Syn_Balance (%)",
        "Mark_Density (%)",
        "MDD (tokens)",
        "MR (%)",
        "Mmat (%)",
        "Msem (%)",
        "Mimp (%)",
        "Mprod (%)",
        "Mstyl (%)",
        "Mstat (%)"
    ]
    all_output_cols = ["Cleaned_Word_Count"] + metric_cols

    print(f"Cleaning and analyzing {len(df)} Intro/LitReview files...")
    results = df["File Path"].apply(analyze_intro_app_sync)
    df[all_output_cols] = pd.DataFrame(results.tolist(), index=df.index)

    df.to_csv(OUTPUT_CORPUS_CSV, index=False)

    if "Group (Factor)" in df.columns:
        valid_df = df.dropna(subset=["PASI (%)"])
        high = valid_df[valid_df["Group (Factor)"] == "High_Status"]
        low = valid_df[valid_df["Group (Factor)"] == "Low_Status"]

        mw_rows = []
        raw_p_values = []

        for col in metric_cols:
            u_stat, p_u = stats.mannwhitneyu(high[col], low[col], alternative="two-sided")
            lev_stat, p_lev = stats.levene(high[col], low[col])

            n1, n2 = len(high[col]), len(low[col])
            r_abs = abs(1 - (2 * u_stat) / (n1 * n2))

            raw_p_values.append(p_u)
            mw_rows.append({
                "Metric": col,
                "High_Mean": round(high[col].mean(), 2),
                "High_SD": round(high[col].std(), 2),
                "High_Median": round(high[col].median(), 2),
                "High_IQR": round(high[col].quantile(0.75) - high[col].quantile(0.25), 2),
                "Low_Mean": round(low[col].mean(), 2),
                "Low_SD": round(low[col].std(), 2),
                "Low_Median": round(low[col].median(), 2),
                "Low_IQR": round(low[col].quantile(0.75) - low[col].quantile(0.25), 2),
                "Levene_F": round(lev_stat, 4),
                "Levene_p": round(p_lev, 4),
                "MannWhitney_U": round(u_stat, 1),
                "Effect_Size_r": round(r_abs, 3),
                "MannWhitney_p_raw": p_u
            })

        fdr_p_values = benjamini_hochberg(raw_p_values)
        for idx, row in enumerate(mw_rows):
            row["MannWhitney_p_FDR"] = round(fdr_p_values[idx], 5)
            row["MannWhitney_p_raw"] = round(row["MannWhitney_p_raw"], 5)
            row["Significant_FDR_0.05"] = "Yes" if fdr_p_values[idx] < 0.05 else "No"

        df_group_stats = pd.DataFrame(mw_rows)

        print(f"\n=== INTRO / LITREVIEW RESULTS (High n={len(high)} vs Low n={len(low)}) ===")
        print(f"{'Metric':18s} | {'High (M ± SD)':15s} | {'Low (M ± SD)':15s} | {'U-test p':9s} | {'FDR p':9s} | {'Effect |r|':10s}")
        print("-" * 92)
        for _, r in df_group_stats.iterrows():
            sig_mark = "*" if r["MannWhitney_p_FDR"] < 0.05 else " "
            print(
                f"{r['Metric']:18s} | {r['High_Mean']:6.2f} ± {r['High_SD']:5.2f} | "
                f"{r['Low_Mean']:6.2f} ± {r['Low_SD']:5.2f} | "
                f"{r['MannWhitney_p_raw']:9.5f} | {r['MannWhitney_p_FDR']:8.5f}{sig_mark} | {r['Effect_Size_r']:8.3f}"
            )

        with pd.ExcelWriter(OUTPUT_REPORT_XLSX, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name="Corpus_IntroLitReview_Metrics", index=False)
            df_group_stats.to_excel(writer, sheet_name="MannWhitney_FDR_Stats", index=False)

        print(f"\nDone! Report saved to:\n  - {OUTPUT_REPORT_XLSX}\n  - {OUTPUT_CORPUS_CSV}\n  - Cleaned files in: {CLEANED_DIR}")
