"""
Data pipeline for CERT Insider Threat Dataset r4.2.

Steps:
  1. Convert http.csv → Parquet (one-time, chunked)
  2. Load all data sources, merge, sort by (user, date)
  3. Tokenize events → EVENT_VOCAB integers
  4. Load ground truth from answers/insiders.csv
  5. Build 30-day sliding windows (seq tokens + 6 features + label)
  6. User-level stratified split 70/15/15
  7. Save .npy arrays + metadata JSON files
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATA_DIR = Path(os.path.expanduser("~/data/cert-r4.2"))
OUTPUT_DIR = Path(os.path.expanduser("~/projects/insider-threat-lstm/outputs"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WINDOW_DAYS = 30
STEP_DAYS = 1
MAX_SEQ_LEN = 200
RANDOM_SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
# TEST_RATIO = 0.15 (implicit)

EVENT_VOCAB = {
    "UNKNOWN": 0,
    "NORMAL_LOGIN": 1,
    "AFTERHOURS_LOGIN": 2,
    "WEEKEND_LOGIN": 3,
    "LOGOFF": 4,
    "USB_CONNECT": 5,
    "USB_DISCONNECT": 6,
    "FILE_OPEN": 7,
    "FILE_COPY": 8,
    "LARGE_FILE_ACTIVITY": 9,
    "HTTP_NORMAL": 10,
    "HTTP_JOBSITE": 11,
    "HTTP_CLOUD_STORAGE": 12,
    "EMAIL_NORMAL": 13,
    "EMAIL_WITH_ATTACHMENT": 14,
    "EMAIL_EXTERNAL": 15,
}

JOB_SITE_DOMAINS = {"linkedin", "indeed", "glassdoor", "monster", "careerbuilder"}
CLOUD_STORAGE_DOMAINS = {"dropbox", "drive.google", "onedrive", "box.com", "wetransfer"}
ORG_EMAIL_DOMAIN = "@dtaa.com"

CHUNK_SIZE = 500_000


# ---------------------------------------------------------------------------
# Step 1 — Convert http.csv to Parquet
# ---------------------------------------------------------------------------

def convert_http_to_parquet() -> Path:
    """Convert http.csv → http.parquet with snappy compression (chunked)."""
    parquet_path = DATA_DIR / "http.parquet"
    if parquet_path.exists():
        print(f"[Step 1] http.parquet already exists at {parquet_path}, skipping.")
        return parquet_path

    csv_path = DATA_DIR / "http.csv"
    print(f"[Step 1] Converting {csv_path} → Parquet (chunksize={CHUNK_SIZE})...")

    chunks = []
    for i, chunk in enumerate(pd.read_csv(csv_path, chunksize=CHUNK_SIZE)):
        chunks.append(chunk)
        print(f"  Chunk {i}: {len(chunk):,} rows loaded (total so far: {sum(len(c) for c in chunks):,})")

    df = pd.concat(chunks, ignore_index=True)
    df.to_parquet(parquet_path, engine="pyarrow", compression="snappy")
    print(f"  Saved {len(df):,} rows → {parquet_path} ({parquet_path.stat().st_size / 1e6:.1f} MB)")
    del df, chunks
    return parquet_path


# ---------------------------------------------------------------------------
# Step 2 — Load all data sources
# ---------------------------------------------------------------------------

def _parse_date(df: pd.DataFrame) -> pd.DataFrame:
    """Parse the 'date' column to datetime."""
    df["date"] = pd.to_datetime(df["date"])
    return df


def load_all_sources() -> pd.DataFrame:
    """Load logon, device, file, email, http; tag source; merge & sort."""
    print("[Step 2] Loading data sources...")

    # logon.csv
    logon = pd.read_csv(DATA_DIR / "logon.csv")
    logon["source"] = "logon"
    print(f"  logon.csv: {len(logon):,} rows")

    # device.csv
    device = pd.read_csv(DATA_DIR / "device.csv")
    device["source"] = "device"
    print(f"  device.csv: {len(device):,} rows")

    # file.csv
    file = pd.read_csv(DATA_DIR / "file.csv")
    file["source"] = "file"
    print(f"  file.csv: {len(file):,} rows")

    # email.csv
    email = pd.read_csv(DATA_DIR / "email.csv")
    email["source"] = "email"
    print(f"  email.csv: {len(email):,} rows")

    # http (from parquet)
    http = pd.read_parquet(DATA_DIR / "http.parquet")
    http["source"] = "http"
    print(f"  http.parquet: {len(http):,} rows")

    all_dfs = [logon, device, file, email, http]
    del logon, device, file, email, http

    # Parse dates
    for df in all_dfs:
        _parse_date(df)

    merged = pd.concat(all_dfs, ignore_index=True, sort=False)
    del all_dfs

    merged.sort_values(["user", "date"], inplace=True)
    merged.reset_index(drop=True, inplace=True)

    print(f"  Merged: {len(merged):,} rows, {merged['user'].nunique():,} users")
    print(f"  Date range: {merged['date'].min()} → {merged['date'].max()}")
    print(f"  Columns: {list(merged.columns)}")
    return merged


# ---------------------------------------------------------------------------
# Step 3 — Tokenize events
# ---------------------------------------------------------------------------

def _is_after_hours(hour: int) -> bool:
    return hour < 7 or hour > 18


def _is_weekend(dayofweek: int) -> bool:
    return dayofweek >= 5


def _url_matches_domain(url: str, domain_set: set) -> bool:
    """Check if any domain keyword appears in the URL string."""
    if not isinstance(url, str):
        return False
    url_lower = url.lower()
    return any(d in url_lower for d in domain_set)


def tokenize_events(df: pd.DataFrame) -> np.ndarray:
    """Vectorized tokenization of events → EVENT_VOCAB integers."""
    print("[Step 3] Tokenizing events...")

    n = len(df)
    tokens = np.zeros(n, dtype=np.int32)

    source = df["source"].values
    hours = df["date"].dt.hour.values
    dayofweek = df["date"].dt.dayofweek.values

    # Pre-compute boolean masks
    is_after = (hours < 7) | (hours > 18)
    is_wkend = dayofweek >= 5

    # --- Logon events ---
    logon_mask = source == "logon"
    if logon_mask.any():
        activity = df["activity"].values
        logoff_mask = logon_mask & (activity == "Logoff")
        tokens[logoff_mask] = EVENT_VOCAB["LOGOFF"]

        logon_only = logon_mask & (activity == "Logon")
        tokens[logon_only & is_wkend] = EVENT_VOCAB["WEEKEND_LOGIN"]
        tokens[logon_only & ~is_wkend & is_after] = EVENT_VOCAB["AFTERHOURS_LOGIN"]
        tokens[logon_only & ~is_wkend & ~is_after] = EVENT_VOCAB["NORMAL_LOGIN"]

    # --- Device (USB) events ---
    device_mask = source == "device"
    if device_mask.any():
        activity = df["activity"].values
        tokens[device_mask & (activity == "Connect")] = EVENT_VOCAB["USB_CONNECT"]
        tokens[device_mask & (activity == "Disconnect")] = EVENT_VOCAB["USB_DISCONNECT"]

    # --- File events ---
    file_mask = source == "file"
    if file_mask.any():
        # Check for file copy vs open via activity/content columns
        activity = df["activity"].values if "activity" in df.columns else np.full(n, "")
        # If a 'filesize' or similar column exists, check for large files
        has_filesize = "filesize" in df.columns
        if has_filesize:
            filesize = pd.to_numeric(df["filesize"], errors="coerce").fillna(0).values
            large_file = file_mask & (filesize > 1_000_000)
            tokens[large_file] = EVENT_VOCAB["LARGE_FILE_ACTIVITY"]
            copy_mask = file_mask & ~large_file & np.isin(activity, ["File Copy", "copy"])
            open_mask = file_mask & ~large_file & ~np.isin(activity, ["File Copy", "copy"])
        else:
            copy_mask = file_mask & np.isin(activity, ["File Copy", "copy"])
            open_mask = file_mask & ~np.isin(activity, ["File Copy", "copy"])

        tokens[copy_mask] = EVENT_VOCAB["FILE_COPY"]
        tokens[open_mask] = EVENT_VOCAB["FILE_OPEN"]

    # --- HTTP events (vectorized domain matching) ---
    http_mask = source == "http"
    if http_mask.any():
        url_col = None
        for col_name in ["url", "website", "content"]:
            if col_name in df.columns:
                url_col = col_name
                break

        if url_col is not None:
            urls = df[url_col].values
            http_indices = np.where(http_mask)[0]

            # Default to HTTP_NORMAL
            tokens[http_mask] = EVENT_VOCAB["HTTP_NORMAL"]

            # Check domains in batch
            for idx in http_indices:
                url_val = urls[idx]
                if not isinstance(url_val, str):
                    continue
                url_lower = url_val.lower()
                if any(d in url_lower for d in JOB_SITE_DOMAINS):
                    tokens[idx] = EVENT_VOCAB["HTTP_JOBSITE"]
                elif any(d in url_lower for d in CLOUD_STORAGE_DOMAINS):
                    tokens[idx] = EVENT_VOCAB["HTTP_CLOUD_STORAGE"]
        else:
            tokens[http_mask] = EVENT_VOCAB["HTTP_NORMAL"]

    # --- Email events ---
    email_mask = source == "email"
    if email_mask.any():
        tokens[email_mask] = EVENT_VOCAB["EMAIL_NORMAL"]

        # Check for attachments
        has_attach = "attachments" in df.columns
        if has_attach:
            attach_vals = df["attachments"].values
            # Non-null, non-zero attachments
            for idx in np.where(email_mask)[0]:
                val = attach_vals[idx]
                if isinstance(val, str) and val.strip():
                    tokens[idx] = EVENT_VOCAB["EMAIL_WITH_ATTACHMENT"]
                elif isinstance(val, (int, float)) and val > 0:
                    tokens[idx] = EVENT_VOCAB["EMAIL_WITH_ATTACHMENT"]

        # Check for external recipients
        to_col = None
        for col_name in ["to", "recipients", "cc", "bcc"]:
            if col_name in df.columns:
                to_col = col_name
                break

        if to_col is not None:
            to_vals = df[to_col].values
            for idx in np.where(email_mask)[0]:
                val = to_vals[idx]
                if isinstance(val, str) and ORG_EMAIL_DOMAIN not in val.lower():
                    tokens[idx] = EVENT_VOCAB["EMAIL_EXTERNAL"]

    token_counts = {name: int((tokens == tid).sum()) for name, tid in EVENT_VOCAB.items()}
    print(f"  Token distribution:")
    for name, count in sorted(token_counts.items(), key=lambda x: x[1], reverse=True):
        if count > 0:
            print(f"    {name}: {count:,}")

    return tokens


# ---------------------------------------------------------------------------
# Step 4 — Load ground truth
# ---------------------------------------------------------------------------

def load_ground_truth() -> dict:
    """Load answers/insiders.csv, filter dataset==4.2, return {user: (start, end)}."""
    print("[Step 4] Loading ground truth...")

    answers_path = DATA_DIR / "answers" / "insiders.csv"
    gt = pd.read_csv(answers_path)

    # The dataset column may be named 'dataset' or 'scenario'
    ds_col = None
    for col in ["dataset", "scenario"]:
        if col in gt.columns:
            ds_col = col
            break

    if ds_col is None:
        raise ValueError(f"Cannot find dataset/scenario column in {answers_path}. Columns: {list(gt.columns)}")

    # Filter to dataset 4.2 — handle both string and numeric
    mask = gt[ds_col].astype(str).str.strip() == "4.2"
    if mask.sum() == 0:
        # Try numeric comparison
        mask = pd.to_numeric(gt[ds_col], errors="coerce") == 4.2

    gt = gt[mask].copy()
    print(f"  Found {len(gt)} threat entries for dataset 4.2")

    # Parse dates — column names may vary
    start_col = next((c for c in gt.columns if "start" in c.lower()), None)
    end_col = next((c for c in gt.columns if "end" in c.lower()), None)
    user_col = next((c for c in gt.columns if "user" in c.lower()), None)

    if not all([start_col, end_col, user_col]):
        raise ValueError(
            f"Cannot identify user/start/end columns. Found: {list(gt.columns)}"
        )

    gt[start_col] = pd.to_datetime(gt[start_col])
    gt[end_col] = pd.to_datetime(gt[end_col])

    threat_users = {}
    for _, row in gt.iterrows():
        uid = row[user_col]
        threat_users[uid] = (row[start_col], row[end_col])

    print(f"  Threat users: {len(threat_users)}")
    for uid in sorted(threat_users)[:5]:
        s, e = threat_users[uid]
        print(f"    {uid}: {s.date()} → {e.date()}")
    if len(threat_users) > 5:
        print(f"    ... and {len(threat_users) - 5} more")

    return threat_users


# ---------------------------------------------------------------------------
# Step 5 — Build sliding windows
# ---------------------------------------------------------------------------

def build_windows(
    df: pd.DataFrame,
    tokens: np.ndarray,
    threat_users: dict,
) -> tuple:
    """
    Build 30-day sliding windows per user.

    Returns:
        sequences: np.ndarray (N, 200) int32
        features: np.ndarray (N, 6) float32
        labels: np.ndarray (N,) int32
        user_ids: list[str] — user ID for each window (for splitting)
    """
    print("[Step 5] Building sliding windows...")

    users = df["user"].values
    dates = df["date"].values  # datetime64[ns]
    hours = df["date"].dt.hour.values
    sources = df["source"].values

    unique_users = np.unique(users)
    print(f"  Processing {len(unique_users):,} users...")

    all_sequences = []
    all_features = []
    all_labels = []
    all_user_ids = []

    window_td = np.timedelta64(WINDOW_DAYS, "D")
    step_td = np.timedelta64(STEP_DAYS, "D")

    for user_id in tqdm(unique_users, desc="  Windowing users"):
        user_mask = users == user_id
        user_indices = np.where(user_mask)[0]

        if len(user_indices) == 0:
            continue

        u_dates = dates[user_indices]
        u_tokens = tokens[user_indices]
        u_hours = hours[user_indices]
        u_sources = sources[user_indices]

        # Determine threat period for this user (if any)
        is_threat_user = user_id in threat_users
        if is_threat_user:
            threat_start = np.datetime64(threat_users[user_id][0])
            threat_end = np.datetime64(threat_users[user_id][1])

        # Slide windows across this user's date range
        date_min = u_dates.min()
        date_max = u_dates.max()

        # Use searchsorted for efficient boundary lookup
        window_start = date_min
        while window_start + window_td <= date_max + np.timedelta64(1, "D"):
            window_end = window_start + window_td

            # Find events in [window_start, window_end)
            left = np.searchsorted(u_dates, window_start, side="left")
            right = np.searchsorted(u_dates, window_end, side="left")

            if right <= left:
                window_start += step_td
                continue

            w_tokens = u_tokens[left:right]
            w_hours = u_hours[left:right]
            w_sources = u_sources[left:right]

            # --- Sequence: pad/truncate to MAX_SEQ_LEN ---
            seq = np.zeros(MAX_SEQ_LEN, dtype=np.int32)
            length = min(len(w_tokens), MAX_SEQ_LEN)
            seq[:length] = w_tokens[:length]

            # --- 6 Numerical features ---
            n_events = len(w_hours)

            # avg_hour
            avg_hour = float(w_hours.mean()) / 24.0  # normalize to [0, 1]

            # after_hours_ratio
            after_hours_count = int(((w_hours < 7) | (w_hours > 18)).sum())
            after_hours_ratio = after_hours_count / n_events

            # weekend_ratio — need day of week for window events
            w_dates_slice = u_dates[left:right]
            # Convert datetime64 to day-of-week (0=Mon, 6=Sun)
            w_dow = ((w_dates_slice.astype("datetime64[D]") - np.datetime64("1970-01-01", "D")).astype(int) % 7)
            weekend_count = int((w_dow >= 5).sum())
            weekend_ratio = weekend_count / n_events

            # usb_count
            usb_count = float(((w_sources == "device")).sum())

            # email_external_ratio
            email_events = (w_sources == "email")
            n_email = int(email_events.sum())
            if n_email > 0:
                w_tokens_email = w_tokens[left:right] if len(w_tokens) > right else w_tokens
                # Count EMAIL_EXTERNAL tokens in this window
                email_ext_count = int((w_tokens[email_events] == EVENT_VOCAB["EMAIL_EXTERNAL"]).sum())
                email_external_ratio = email_ext_count / n_email
            else:
                email_external_ratio = 0.0

            # http_jobsite_ratio
            http_events = (w_sources == "http")
            n_http = int(http_events.sum())
            if n_http > 0:
                http_job_count = int((w_tokens[http_events] == EVENT_VOCAB["HTTP_JOBSITE"]).sum())
                http_jobsite_ratio = http_job_count / n_http
            else:
                http_jobsite_ratio = 0.0

            feat = np.array(
                [avg_hour, after_hours_ratio, weekend_ratio, usb_count, email_external_ratio, http_jobsite_ratio],
                dtype=np.float32,
            )

            # --- Label ---
            if is_threat_user:
                # Window overlaps threat period?
                label = 1 if (window_start < threat_end and window_end > threat_start) else 0
            else:
                label = 0

            all_sequences.append(seq)
            all_features.append(feat)
            all_labels.append(label)
            all_user_ids.append(user_id)

            window_start += step_td

    sequences = np.array(all_sequences, dtype=np.int32)
    features = np.array(all_features, dtype=np.float32)
    labels = np.array(all_labels, dtype=np.int32)

    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    print(f"  Total windows: {len(labels):,}")
    print(f"  Positive (threat): {n_pos:,} ({100 * n_pos / len(labels):.2f}%)")
    print(f"  Negative (benign): {n_neg:,} ({100 * n_neg / len(labels):.2f}%)")

    return sequences, features, labels, all_user_ids


# ---------------------------------------------------------------------------
# Step 6 — User-level stratified split
# ---------------------------------------------------------------------------

def user_level_split(
    user_ids: list,
    labels: np.ndarray,
    threat_users: dict,
) -> tuple:
    """
    Split users into train/val/test (70/15/15) with stratification.

    Returns:
        train_mask, val_mask, test_mask: boolean arrays over windows
        split_info: dict with user lists per split
    """
    print("[Step 6] User-level stratified split...")

    unique_users = sorted(set(user_ids))
    user_arr = np.array(user_ids)

    # Separate threat and benign users
    threat_list = [u for u in unique_users if u in threat_users]
    benign_list = [u for u in unique_users if u not in threat_users]

    rng = np.random.RandomState(RANDOM_SEED)
    rng.shuffle(threat_list)
    rng.shuffle(benign_list)

    def _split_list(lst):
        n = len(lst)
        n_train = int(n * TRAIN_RATIO)
        n_val = int(n * VAL_RATIO)
        return lst[:n_train], lst[n_train : n_train + n_val], lst[n_train + n_val :]

    threat_train, threat_val, threat_test = _split_list(threat_list)
    benign_train, benign_val, benign_test = _split_list(benign_list)

    train_users = set(threat_train + benign_train)
    val_users = set(threat_val + benign_val)
    test_users = set(threat_test + benign_test)

    train_mask = np.array([u in train_users for u in user_ids])
    val_mask = np.array([u in val_users for u in user_ids])
    test_mask = np.array([u in test_users for u in user_ids])

    split_info = {
        "train_users": sorted(train_users),
        "val_users": sorted(val_users),
        "test_users": sorted(test_users),
        "train_threat_users": sorted(threat_train),
        "val_threat_users": sorted(threat_val),
        "test_threat_users": sorted(threat_test),
    }

    for name, mask, t_users in [
        ("Train", train_mask, threat_train),
        ("Val", val_mask, threat_val),
        ("Test", test_mask, threat_test),
    ]:
        n_windows = int(mask.sum())
        n_pos = int(labels[mask].sum())
        print(
            f"  {name}: {n_windows:,} windows, "
            f"{n_pos:,} positive ({100 * n_pos / max(n_windows, 1):.2f}%), "
            f"{len(t_users)} threat users"
        )

    return train_mask, val_mask, test_mask, split_info


# ---------------------------------------------------------------------------
# Step 7 — Save outputs
# ---------------------------------------------------------------------------

def save_outputs(
    sequences: np.ndarray,
    features: np.ndarray,
    labels: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    test_mask: np.ndarray,
    split_info: dict,
    threat_users: dict,
) -> None:
    """Save .npy arrays and metadata JSON files."""
    print("[Step 7] Saving outputs...")

    # Save arrays for each split
    for name, mask in [("train", train_mask), ("val", val_mask), ("test", test_mask)]:
        np.save(OUTPUT_DIR / f"X_{name}_seq.npy", sequences[mask])
        np.save(OUTPUT_DIR / f"X_{name}_feat.npy", features[mask])
        np.save(OUTPUT_DIR / f"y_{name}.npy", labels[mask])
        print(f"  Saved {name}: seq={sequences[mask].shape}, feat={features[mask].shape}, y={labels[mask].shape}")

    # vocab.json
    vocab_path = OUTPUT_DIR / "vocab.json"
    with open(vocab_path, "w") as f:
        json.dump(EVENT_VOCAB, f, indent=2)
    print(f"  Saved {vocab_path}")

    # user_splits.json
    splits_path = OUTPUT_DIR / "user_splits.json"
    with open(splits_path, "w") as f:
        json.dump(split_info, f, indent=2)
    print(f"  Saved {splits_path}")

    # pipeline_stats.json
    stats = {
        "total_windows": int(len(labels)),
        "train_windows": int(train_mask.sum()),
        "val_windows": int(val_mask.sum()),
        "test_windows": int(test_mask.sum()),
        "total_positive": int(labels.sum()),
        "train_positive": int(labels[train_mask].sum()),
        "val_positive": int(labels[val_mask].sum()),
        "test_positive": int(labels[test_mask].sum()),
        "class_balance": float(labels.mean()),
        "num_threat_users": len(threat_users),
        "num_total_users": len(split_info["train_users"]) + len(split_info["val_users"]) + len(split_info["test_users"]),
        "window_days": WINDOW_DAYS,
        "step_days": STEP_DAYS,
        "max_seq_len": MAX_SEQ_LEN,
        "vocab_size": len(EVENT_VOCAB),
        "num_features": 6,
    }
    stats_path = OUTPUT_DIR / "pipeline_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  Saved {stats_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("CERT r4.2 Data Pipeline")
    print("=" * 60)

    # Step 1
    convert_http_to_parquet()

    # Step 2
    df = load_all_sources()

    # Step 3
    tokens = tokenize_events(df)

    # Step 4
    threat_users = load_ground_truth()

    # Step 5
    sequences, features, labels, user_ids = build_windows(df, tokens, threat_users)
    del df, tokens  # free memory

    # Step 6
    train_mask, val_mask, test_mask, split_info = user_level_split(user_ids, labels, threat_users)

    # Step 7
    save_outputs(sequences, features, labels, train_mask, val_mask, test_mask, split_info, threat_users)

    print("=" * 60)
    print("Pipeline complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
