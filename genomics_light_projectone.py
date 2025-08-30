import os
import gc
import psutil  # type: ignore
import resource
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from tqdm import tqdm  # type: ignore
from multiprocessing import util

# add this import:
from lightgbm import LGBMClassifier # type: ignore

def memory_safe(func):
    """Decorator to monitor memory usage"""
    def wrapper(*args, **kwargs):
        mem = psutil.virtual_memory()
        if mem.percent > 85:
            raise MemoryError(f"Memory usage at {mem.percent}% - aborting")
        return func(*args, **kwargs)
    return wrapper

def enhance_embeddings(embeddings, window_size=2):  # Reduced window size
    """Memory-optimized embedding enhancement"""
    enhanced = {}
    for pid, emb in embeddings.items():
        position = np.linspace(0, 1, len(emb)).reshape(-1, 1)
        padded = np.pad(emb, ((window_size, window_size), (0, 0)), mode='constant')
        windows = np.lib.stride_tricks.sliding_window_view(
            padded, (2*window_size + 1, emb.shape[1]))
        enhanced[pid] = np.concatenate([
            emb,
            windows.mean(axis=2).reshape(len(emb), -1),
            position
        ], axis=1)
        if len(enhanced) % 100 == 0:
            gc.collect()
    return enhanced

@memory_safe
def load_data_in_chunks():
    """Load data with memory safeguards"""
    chunksize = 2_500  # Smaller chunks
    chunks = []
    for chunk in pd.read_csv("/Users/anika/Downloads/project_1/train.tsv", 
                           sep="\t", chunksize=chunksize):
        chunks.append(chunk)
        if len(chunks) % 10 == 0:
            gc.collect()
    train_df = pd.concat(chunks)
    
    # Process IDs
    train_df[['protein_id', 'residue', 'position']] = (
        train_df['id'].str.split('_', expand=True)
    )
    train_df['position'] = train_df['position'].astype(int) - 1
    
    # Load embeddings in batches
    embeddings = {}
    protein_ids = train_df['protein_id'].unique()[:3000]  # Limit to 3000 proteins
    with np.load("/Users/anika/Downloads/protein_embeddings.npz", allow_pickle=True) as data:
        for pid in tqdm(protein_ids, desc="Loading embeddings"):
            if pid in data:
                embeddings[pid] = data[pid]
    return train_df[train_df['protein_id'].isin(embeddings)], embeddings


def train_gbm(X_train, y_train, X_val, y_val):
    """Train a LightGBM multiclass classifier with early stopping."""
    model = LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.1,
        max_depth=12,
        num_leaves=64,
        class_weight='balanced',
        n_jobs=2,
        random_state=42,
    )
    print(f"Fitting LightGBM on {X_train.shape[0]} samples, validating on {X_val.shape[0]}…")
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        early_stopping_rounds=50,
        verbose=50
    )
    print(f"Best iteration: {model.best_iteration_}")
    return model

@memory_safe
def predict_in_batches(model, embeddings):
    """Memory-safe prediction (unchanged)."""
    test_df = pd.read_csv("/Users/anika/Downloads/project_1/test.tsv", sep="\t")
    test_df[['protein_id', 'residue', 'position']] = (
        test_df['id'].str.split('_', expand=True)
    )
    test_df['position'] = test_df['position'].astype(int) - 1
    
    predictions = []
    chunk_size = 5000  # larger chunks for speed
    
    for i in tqdm(range(0, len(test_df), chunk_size), desc="Predicting"):
        chunk = test_df.iloc[i:i+chunk_size]
        X_batch = []
        for _, row in chunk.iterrows():
            emb = embeddings.get(row['protein_id'])
            if emb is not None and 0 <= row['position'] < emb.shape[0]:
                X_batch.append(emb[row['position']])
            else:
                X_batch.append(np.zeros(next(iter(embeddings.values())).shape[1]))
        probs = model.predict_proba(np.array(X_batch))
        # same weighting logic (if you still want it):
        weighted = np.vstack([probs[:,0]*1.3, probs[:,1]*2.0, probs[:,2]*0.7]).T
        preds = model.classes_[np.argmax(weighted, axis=1)]
        predictions.extend(preds)
        del X_batch, probs, weighted
        gc.collect()
    
    test_df['predicted_label'] = predictions
    test_df[['id', 'predicted_label']].to_csv("predictions.tsv", sep="\t", index=False)
    print("Predictions saved to predictions.tsv")

if __name__ == "__main__":
    print("Starting LightGBM pipeline…")
    try:
        train_df, embeddings = load_data_in_chunks()
        print(f"Loaded {len(train_df)} samples")

        # build feature & label arrays
        X, y = [], []
        for i in tqdm(range(0, len(train_df), 50000), desc="Processing"):
            batch = train_df.iloc[i:i+50000]
            Xb, yb = [], []
            for _, row in batch.iterrows():
                emb = embeddings.get(row['protein_id'])
                if emb is not None:
                    Xb.append(emb[row['position']])
                    yb.append(row['secondary_structure'])
            X.append(np.array(Xb)); y.append(np.array(yb))
            del batch, Xb, yb; gc.collect()
        X = np.vstack(X); y = np.concatenate(y)
        print(f"Final feature matrix: {X.shape}")

        # cap size to 800k samples for speed + variance
        if X.shape[0] > 800_000:
            X, _, y, _ = train_test_split(
                X, y, train_size=800_000, stratify=y, random_state=42
            )

        # split off 20% validation
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, train_size=0.8, stratify=y, random_state=42
        )

        model = train_gbm(X_train, y_train, X_val, y_val)
        predict_in_batches(model, embeddings)

    except MemoryError as e:
        print(f"Memory Error: {e}")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        util._cleanup_tests()
        gc.collect()
