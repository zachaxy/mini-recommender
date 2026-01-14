import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix

def load_interactions(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # 验证列
    required = {'user_id', 'item_id', 'interaction', 'timestamp'}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"CSV must contain columns: {required}")
    return df

def leave_one_out_split(df: pd.DataFrame, user_col='user_id', item_col='item_id', time_col='timestamp'):
    # 对每个用户按时间排序，保留最后一条作为 test，其余为 train
    df_sorted = df.sort_values([user_col, time_col])
    train_rows = []
    test_rows = []
    for uid, g in df_sorted.groupby(user_col):
        if len(g) == 1:
            train_rows.append(g.iloc[0].to_dict())
        else:
            test_rows.append(g.iloc[-1].to_dict())
            for _, row in g.iloc[:-1].iterrows():
                train_rows.append(row.to_dict())
    train = pd.DataFrame(train_rows)
    test = pd.DataFrame(test_rows)
    return train, test

def build_user_item_matrix(df: pd.DataFrame, user_col='user_id', item_col='item_id', interaction_col='interaction'):
    users = df[user_col].unique().tolist()
    items = df[item_col].unique().tolist()
    user2idx = {u:i for i,u in enumerate(users)}
    item2idx = {i:j for j,i in enumerate(items)}
    rows = df[user_col].map(user2idx)
    cols = df[item_col].map(item2idx)
    data = df[interaction_col].astype(float)
    mat = csr_matrix((data, (rows, cols)), shape=(len(users), len(items)))
    return mat, user2idx, item2idx
