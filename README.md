# mini-recommender (Item-based CF) - 示例仓库

这是一个从零到一的迷你推荐系统示例（Item-based Collaborative Filtering），用于学习和快速验证推荐算法流程：
数据准备 -> 候选生成（ItemCF）-> 排序/评估 -> 简单 demo。

目录结构
- data/sample_interactions.csv - 示例交互数据
- src/data_prep.py - 数据加载、划分、矩阵构建
- src/model.py - Item-based CF 实现
- src/main.py - 训练、评估与示例推荐
- requirements.txt - 依赖
- .gitignore

快速开始
1. 克隆或把文件放到一个目录下：
   ```bash
   git clone <your-repo-url> || mkdir mini-recommender && cd mini-recommender
   ```
2. 建议在虚拟环境中安装依赖：
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. 运行示例：
   ```bash
   python src/main.py
   ```

说明
- 算法：Item-based Collaborative Filtering，使用物品间余弦相似度。
- 数据格式：CSV，列名必须为 `user_id,item_id,interaction,timestamp`（interaction 为数值，隐式场景可用 1 表示交互）。
- 划分策略：leave-one-out（每个用户保留最近一次交互作为测试）。

扩展建议
- 对 item similarity 做 TopK 裁剪以节省内存（只保留每个 item 的前 K 个相似 item）。
- 用 implicit 库 的 ALS 或 BPR 做比较基线。
- 用 faiss/annoy 做 embedding 的近似最近邻召回。
- 把模型包成 API（FastAPI/Flask）并使用 Redis 缓存推荐结果。

如何推送到 GitHub（示例命令）
```bash
git init
git add .
git commit -m "Initial mini recommender"
# 创建远程仓库并替换下面 URL
git remote add origin git@github.com:<your-username>/<repo>.git
git branch -M main
git push -u origin main
```
