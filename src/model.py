"""LightGBM wrapper shared by training and inference."""
import lightgbm as lgb
import numpy as np


class LambdaMARTRanker:
    def __init__(self, params=None, n_estimators=500):
        self.params = {"objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [1, 5, 10],
                       "verbosity": -1, **(params or {})}
        self.rounds = n_estimators
        self.model = None

    def fit(self, x, y, group, X_val, y_val, group_val, early_stopping_rounds=50):
        training = lgb.Dataset(x, label=y, group=group)
        validation = lgb.Dataset(X_val, label=y_val, group=group_val, reference=training)
        callbacks = [lgb.early_stopping(early_stopping_rounds)] if early_stopping_rounds > 0 else []
        self.model = lgb.train(self.params, training, num_boost_round=self.rounds,
                               valid_sets=[validation], callbacks=callbacks)
        return self

    def save(self, path):
        self.model.save_model(str(path))

    def load(self, path):
        self.model = lgb.Booster(model_file=str(path))
        return self

    def predict(self, x):
        return self.model.predict(x)

    def rank_documents(self, x, doc_ids, top_k=10):
        if top_k < 1 or len(doc_ids) != len(x):
            raise ValueError("Expected a positive top_k and one ID per document")
        scores = self.predict(x)
        return [{"rank": rank, "doc_id": doc_ids[i], "score": float(scores[i])}
                for rank, i in enumerate(np.argsort(-scores, kind="stable")[:top_k], 1)]
