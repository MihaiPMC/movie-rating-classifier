import math
import pandas as pd
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path


CSV_PATH = Path("cleaned_movies.csv")
if not CSV_PATH.is_file():
    CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "cleaned_movies.csv"
RATING_THRESHOLD = 7
MAX_ROWS = None

DIRECTOR_WEIGHT = 5
STAR_WEIGHT = 3

TITLE_COL = "title"
DIRECTOR_COL = "Director"
STAR_COLS = ["Star1", "Star2", "Star3", "Star4"]
RATING_COL = "IMDB_Rating"


def fit_naive_bayes(tokens_list, labels, alpha=1.0):
    class_counts = {}
    token_counts = {}
    class_totals = {}
    vocab = set()

    for tokens, label in zip(tokens_list, labels):
        class_counts[label] = class_counts.get(label, 0) + 1
        if label not in token_counts:
            token_counts[label] = {}
            class_totals[label] = 0
        for token, weight in tokens.items():
            vocab.add(token)
            token_counts[label][token] = token_counts[label].get(token, 0) + weight
            class_totals[label] += weight

    total = sum(class_counts.values())
    priors = {label: count / total for label, count in class_counts.items()}

    return {
        'priors': priors,
        'token_counts': token_counts,
        'class_totals': class_totals,
        'vocab': vocab,
        'alpha': alpha
    }


def predict(model, tokens):
    best_label = None
    best_score = -math.inf
    scores = {}

    for label in model['priors']:
        score = math.log(model['priors'][label])
        vocab_size = len(model['vocab'])
        total_tokens = model['class_totals'][label]

        for token, weight in tokens.items():
            count = model['token_counts'][label].get(token, 0)
            prob = (count + model['alpha']) / (total_tokens + model['alpha'] * vocab_size)
            score += math.log(prob) * weight

        scores[label] = score
        if score > best_score:
            best_score = score
            best_label = label

    return best_label, scores


def label_movie(rating):
    return "good" if rating >= RATING_THRESHOLD else "bad"


def normalize_name(text):
    text = text.strip().lower().replace("|", " ").replace(",", " ")
    parts = text.split()
    return "_".join(parts) if parts else ""


def load_examples_from_csv(path, max_rows=None):
    df = pd.read_csv(path, encoding='utf-8', nrows=max_rows)

    df['rating'] = pd.to_numeric(df[RATING_COL], errors='coerce')
    df = df[df['rating'].notna()].copy()

    df['director_norm'] = df[DIRECTOR_COL].fillna('').astype(str).apply(normalize_name)
    df = df[df['director_norm'] != ''].copy()

    def get_token_weights(row):
        tokens = {}
        director = row['director_norm']
        if director:
            tokens[director] = DIRECTOR_WEIGHT

        for col in STAR_COLS:
            norm = normalize_name(str(row.get(col, '')))
            if norm:
                tokens[norm] = tokens.get(norm, 0) + STAR_WEIGHT
        return tokens

    df['tokens'] = df.apply(get_token_weights, axis=1)
    df = df[df['tokens'].apply(len) > 0].copy()

    df['label'] = df['rating'].apply(label_movie)
    df['title'] = df[TITLE_COL].fillna('Unknown').astype(str)

    return df[['tokens', 'label', 'title', 'rating', 'director_norm'] + STAR_COLS]


def train_test_split(df, test_ratio=0.2, seed=42):
    perm = np.random.RandomState(seed).permutation(len(df))
    split_idx = int(len(df) * (1 - test_ratio))
    return df.iloc[perm[:split_idx]], df.iloc[perm[split_idx:]]


def rebuild_tokens_with_weights(df, director_weight, star_weight):
    def get_token_weights(row):
        tokens = {}
        director = row['director_norm']
        if director:
            tokens[director] = director_weight

        for col in STAR_COLS:
            norm = normalize_name(str(row.get(col, '')))
            if norm:
                tokens[norm] = tokens.get(norm, 0) + star_weight
        return tokens

    df_copy = df.copy()
    df_copy['tokens'] = df_copy.apply(get_token_weights, axis=1)
    return df_copy


def evaluate_single_combination(args):
    train_df, val_df, dir_w, star_w, alpha = args

    train_rebuilt = rebuild_tokens_with_weights(train_df, dir_w, star_w)
    val_rebuilt = rebuild_tokens_with_weights(val_df, dir_w, star_w)

    model = fit_naive_bayes(train_rebuilt['tokens'].tolist(), train_rebuilt['label'].tolist(), alpha=alpha)

    accuracy, precision, recall, f1 = evaluate(model, val_rebuilt)

    return dir_w, star_w, alpha, accuracy, precision, recall, f1


def find_optimal_weights(train_df, val_df):
    print("\n" + "="*60)
    print("Cautare hiperparametri optimi (optimizare pe F1 score)...")
    print("Folosesc procesare paralela pe multiple core-uri...")
    print("="*60)

    director_weights = [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10]
    star_weights = [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8]
    alphas = [0.1, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]

    combinations = []
    for alpha in alphas:
        for dir_w in director_weights:
            for star_w in star_weights:
                combinations.append((train_df, val_df, dir_w, star_w, alpha))

    total_combinations = len(combinations)
    print(f"Total combinatii de testat: {total_combinations}")

    num_workers = max(1, multiprocessing.cpu_count() - 1)
    print(f"Folosesc {num_workers} procese paralele")

    best_f1 = 0.0
    best_director_weight = DIRECTOR_WEIGHT
    best_star_weight = STAR_WEIGHT
    best_alpha = 1.0

    completed = 0
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(evaluate_single_combination, combo): combo for combo in combinations}

        for future in as_completed(futures):
            completed += 1
            dir_w, star_w, alpha, accuracy, precision, recall, f1 = future.result()

            if completed % 50 == 0 or completed == total_combinations:
                print(f"  [{completed}/{total_combinations}] alpha={alpha}, dir={dir_w}, star={star_w} -> F1={f1*100:.2f}%")

            if f1 > best_f1:
                best_f1 = f1
                best_director_weight = dir_w
                best_star_weight = star_w
                best_alpha = alpha

    print("\n" + "-"*60)
    print(f"✓ Hiperparametri optimi gasiti:")
    print(f"  Director weight: {best_director_weight}")
    print(f"  Star weight: {best_star_weight}")
    print(f"  Alpha (smoothing): {best_alpha}")
    print("-"*60)

    return best_director_weight, best_star_weight, best_alpha


def evaluate(model, df):
    if len(df) == 0:
        return 0.0, 0.0, 0.0, 0.0
    tp = fp = tn = fn = 0
    for _, row in df.iterrows():
        pred, _ = predict(model, row['tokens'])
        actual = row['label']
        if pred == "good" and actual == "good":
            tp += 1
        elif pred == "good" and actual == "bad":
            fp += 1
        elif pred == "bad" and actual == "bad":
            tn += 1
        else:
            fn += 1
    total = len(df)
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return accuracy, precision, recall, f1


def interactive_predict(model):
    print("\n" + "="*50)
    print("Predictie interactiva film")
    print("="*50)

    director = input("\nIntroduceti numele regizorului: ").strip()
    if not director:
        print("Regizor invalid!")
        return

    actors = []
    for i in range(1, 5):
        actor = input(f"Introduceti actorul {i} (sau Enter pentru skip): ").strip()
        if actor:
            actors.append(actor)

    if not actors:
        print("Trebuie sa introduceti cel putin un actor!")
        return

    tokens = {}
    director_norm = normalize_name(director)
    if director_norm:
        tokens[director_norm] = DIRECTOR_WEIGHT

    for actor in actors:
        actor_norm = normalize_name(actor)
        if actor_norm:
            tokens[actor_norm] = tokens.get(actor_norm, 0) + STAR_WEIGHT

    if not tokens:
        print("Nu s-au putut normaliza numele!")
        return

    prediction, scores = predict(model, tokens)

    exp_scores = {label: math.exp(score) for label, score in scores.items()}
    total_exp = sum(exp_scores.values())
    probabilities = {label: exp_score / total_exp for label, exp_score in exp_scores.items()}

    print("\n" + "-"*50)
    print(f"Regizor: {director}")
    print(f"Actori: {', '.join(actors)}")
    print(f"\nPredictie: Filmul este {prediction.upper()}")
    print(f"\nProbabilitati:")
    print(f"  P(good) = {probabilities.get('good', 0.0)*100:.2f}%")
    print(f"  P(bad)  = {probabilities.get('bad', 0.0)*100:.2f}%")
    if prediction == "good":
        print(f"\n(Rating estimat: >= {RATING_THRESHOLD})")
    else:
        print(f"(Rating estimat: < {RATING_THRESHOLD})")
    print("-"*50)


def main():
    df = load_examples_from_csv(CSV_PATH, MAX_ROWS)

    priors = df['label'].value_counts(normalize=True)
    print(f"Priors: P(good)={float(priors.get('good', 0.0)):.3f}, P(bad)={float(priors.get('bad', 0.0)):.3f} | N={len(df)}")

    print("\n" + "="*60)
    optimize = input("Vrei sa cauti weight-urile optime? (y/n): ").strip().lower()
    print("="*60)

    train_df, test_df = train_test_split(df, test_ratio=0.2, seed=42)

    if optimize == 'y':
        optimal_dir_weight, optimal_star_weight, optimal_alpha = find_optimal_weights(train_df, test_df)

        print("\nReconstruiesc dataset-ul cu hiperparametri optimi...")
        train_df = rebuild_tokens_with_weights(train_df, optimal_dir_weight, optimal_star_weight)
        test_df = rebuild_tokens_with_weights(test_df, optimal_dir_weight, optimal_star_weight)

        model = fit_naive_bayes(train_df['tokens'].tolist(), train_df['label'].tolist(), alpha=optimal_alpha)
    else:
        model = fit_naive_bayes(train_df['tokens'].tolist(), train_df['label'].tolist())

    accuracy, precision, recall, f1 = evaluate(model, test_df)
    print(f"\n{'='*60}")
    print("Evaluare finala pe test set:")
    print(f"Accuracy={accuracy*100:.2f}% Precision={precision*100:.2f}% Recall={recall*100:.2f}% F1={f1*100:.2f}%")
    print(f"{'='*60}")

    while True:
        print("\n" + "="*50)
        choice = input("\nDoriti sa testati un film? (y/n): ").strip().lower()
        if choice != 'y':
            break
        interactive_predict(model)


if __name__ == "__main__":
    main()
