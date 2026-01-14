import numpy as np
import pandas as pd
from src.data_prep import load_interactions, leave_one_out_split, build_user_item_matrix
from src.model import ItemCF

def idx_maps_from_dict(d):
    inv = [None] * len(d)
    for k,v in d.items():
        inv[v] = k
    return inv

def evaluate(model: ItemCF, test_df: pd.DataFrame, user2idx: dict, item2idx: dict, K=10):
    hits = 0
    total = 0
    ndcg = 0.0
    for _, row in test_df.iterrows():
        uid = row['user_id']
        iid = row['item_id']
        if uid not in user2idx or iid not in item2idx:
            continue
        uidx = user2idx[uid]
        true_iidx = item2idx[iid]
        rec_idx, _ = model.recommend(uidx, N=K, exclude_seen=True)
        total += 1
        if true_iidx in rec_idx:
            hits += 1
            rank = int(list(rec_idx).index(true_iidx))
            ndcg += 1.0 / np.log2(rank + 2)
    precision_at_k = hits / total if total > 0 else 0.0
    mean_ndcg = ndcg / total if total > 0 else 0.0
    return {'precision@K': precision_at_k, 'mean_ndcg': mean_ndcg, 'evaluated_users': total}

def main():
    data_path = "data/sample_interactions.csv"
    df = load_interactions(data_path)
    train_df, test_df = leave_one_out_split(df)
    train_mat, user2idx_map, item2idx_map = build_user_item_matrix(train_df)
    # idx->id 列表
    uid_inv = idx_maps_from_dict(user2idx_map)
    iid_inv = idx_maps_from_dict(item2idx_map)

    model = ItemCF()
    model.fit(train_mat)

    metrics = evaluate(model, test_df, user2idx_map, item2idx_map, K=3)
    print("Evaluation:", metrics)

    # 示例推荐：对所有用户输出 top-5 推荐（若用户在训练集中）
    print("\n示例推荐（top-5）：")
    for uid in uid_inv:
        uidx = user2idx_map[uid]
        top_idx, scores = model.recommend(uidx, N=5)
        top_items = [iid_inv[i] for i in top_idx]
        print(f"{uid} -> {top_items}")

if __name__ == "__main__":
    main()
