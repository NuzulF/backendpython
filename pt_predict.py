import pandas as pd
import os
from pathlib import Path

current_dir = os.getcwd()
OUT_DIR = os.path.join(current_dir, "T6b_v3_FULL")

# ==========================================================
# LOAD DATA (sekali saja)
# ==========================================================
unseen_matrix = pd.read_csv(
    f"{OUT_DIR}/pred_unseen_T6b_v3.csv",
    index_col=0
)

df_raw = pd.read_csv(
    Path.cwd() / "data" / "data_new1_ldanan.csv",
    encoding="latin1"
)

lookup_user_name = df_raw.groupby("id_reviewer")["reviewer"].first()
lookup_dest_name = df_raw.groupby("id_dtw")["nama DTW"].first()


# ==========================================================
# FUNCTION : GET TOP N RECOMMENDATION
# ==========================================================
def get_top5_user_recommendation(user_id, top_n=6):

    if user_id not in unseen_matrix.index:
        return pd.DataFrame({
            "error": [f"user {user_id} tidak ditemukan"]
        })

    scores = unseen_matrix.loc[user_id].dropna()

    if len(scores) == 0:
        return pd.DataFrame({
            "error": ["tidak ada rekomendasi"]
        })

    topk = scores.sort_values(ascending=False).head(top_n)

    rows = []

    for item_id, pred in topk.items():

        rows.append({
            "id_reviewer": user_id,
            "nama_reviewer": lookup_user_name.get(user_id, "NA"),
            "id_dtw": item_id,
            "nama_dtw": lookup_dest_name.get(item_id, "NA"),
            "Actual_Rating": None,
            "Pred_norm": float(pred),
            "Pred_scaled_0_5": float(pred)
        })

    df_result = pd.DataFrame(rows)

    return df_result
