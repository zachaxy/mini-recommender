import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix, issparse

class ItemCF:
    """
    Item-based Collaborative Filtering
    - Fit: 传入 user-item 稀疏矩阵（users x items）
    - Recommend: 给定 user_idx 返回 top-N item 索引及分数
    """
    def __init__(self):
        self.item_similarity = None  # items x items (sparse or dense)
        self.user_item_matrix = None  # users x items csr_matrix

    def fit(self, user_item_csr: csr_matrix):
        if not issparse(user_item_csr):
            raise ValueError("user_item_csr must be a scipy csr_matrix")
        self.user_item_matrix = user_item_csr.tocsr()
        # 转换为 items x users 矩阵以计算 item-item 相似度
        item_user = self.user_item_matrix.T.tocsr()
        # 计算余弦相似度
        # 注意：对于大矩阵，这里可能会消耗大量内存，需要用 TopK 剪枝或稀疏相似度实现
        self.item_similarity = cosine_similarity(item_user, dense_output=False)

    def recommend(self, user_idx: int, N: int = 10, exclude_seen: bool = True):
        """
        返回 top-N 的 item 索引（相对于 item 矩阵的列索引）
        """
        if self.user_item_matrix is None or self.item_similarity is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        if user_idx < 0 or user_idx >= self.user_item_matrix.shape[0]:
            raise IndexError("user_idx out of range")

        user_vector = self.user_item_matrix[user_idx]  # 1 x items sparse
        # scores: 1 x items = user_vector * item_similarity
        scores = user_vector.dot(self.item_similarity)  # sparse (1 x items)
        # 转为密集数组
        if hasattr(scores, "toarray"):
            scores_arr = np.asarray(scores.toarray()).ravel()
        else:
            scores_arr = np.asarray(scores).ravel()

        if exclude_seen:
            seen = user_vector.indices
            scores_arr[seen] = -np.inf

        if N <= 0:
            return np.array([], dtype=int), np.array([], dtype=float)

        # 取 top-N 索引（无序），再排序
        n_items = len(scores_arr)
        N_eff = min(N, n_items)
        top_idx_unsorted = np.argpartition(-scores_arr, range(N_eff))[:N_eff]
        top_sorted = top_idx_unsorted[np.argsort(-scores_arr[top_idx_unsorted])]
        top_scores = scores_arr[top_sorted]
        return top_sorted, top_scores
