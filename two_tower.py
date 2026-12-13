import json
import pathlib
import torch
from torch import nn
import numpy as np
import pandas as pd
from sqlalchemy import text, create_engine
import config
import evaluate
from metrics import recall_at_k


class TwoTowerRetriever():
    def __init__(self, model: nn.Embedding=None,
                 movies_indx: dict=None,
                 TABLE_RATING=config.TABLE_RATING,
                 RELEVANT_RATING=evaluate.RELEVANT_RATING,
                 SPLIT_TS=evaluate.SPLIT_TS,
                 RECSYS_DB_URL=config.RECSYS_DB_URL
                 ):

        self.model = model
        self.movies_indx = movies_indx
        self.rev_movies_indx = None

        if self.movies_indx is not None:
            self.rev_movies_indx = {
                v: i for i, v in self.movies_indx.items()
            }

        self.TABLE_RATING = TABLE_RATING
        self.RELEVANT_RATING = RELEVANT_RATING
        self.SPLIT_TS = SPLIT_TS
        self.RECSYS_DB_URL = RECSYS_DB_URL
        if movies_indx is not None:
            self.count_popfilms = len(movies_indx)



    def get_recall(self, x: pd.DataFrame, topk: int=200):
        r = []

        for i in x.itertuples(index=False):
            h = torch.zeros((1, self.count_popfilms+1))
            h[0, i[0]] = 1

            u = (h @ self.model.weight) / h.sum(axis=1, keepdim=True)
            s = (u @ self.model.weight.T)
            s[0, i[0]] = float('-inf')
            s[0, 0] = float('-inf')

            tops = torch.topk(s, dim=1, k=topk).indices[0].tolist()
            r.append(recall_at_k(tops, relevant=set(i[1]), k=topk))

        return np.mean(r)


    def data_fit(self):
        engine = create_engine(url=self.RECSYS_DB_URL)

        data_likes = pd.read_sql(text(
            f'SELECT * FROM {self.TABLE_RATING} '
            f'WHERE rating >= {self.RELEVANT_RATING} and ts <= :T '
            f'ORDER BY user_id, ts'
        ), con=engine, params={'T': self.SPLIT_TS})

        data_train = data_likes.loc[data_likes['ts'] < '2007-06-03 19:17:18', :]

        mg = data_train.groupby(by='movie_id').count()
        indx_pop = mg.loc[mg['user_id'] >= 20, :].index
        self.count_popfilms = len(indx_pop)

        self.movies_indx = {
            int(indx_pop[i]): i + 1 for i in range(len(indx_pop))
        }
        self.rev_movies_indx = {
            v: i for i, v in self.movies_indx.items()
        }



        data_train = data_train[data_train['movie_id'].isin(indx_pop)]
        data_train['idx'] = data_train['movie_id'].map(self.movies_indx)

        ug = data_train.groupby(by='user_id').count()['movie_id'] >= 5
        indx_us = data_train.groupby(by='user_id').count().loc[ug].index

        data_train = data_train[data_train['user_id'].isin(indx_us)]
        q = list(data_train.groupby(by='user_id')['idx'])
        rws = []
        for uid, v in q:
            n = int(len(v) * 0.8)
            h = v[:n].values
            t = v[n:].values
            rws.append((uid, h, t))

        data_train = pd.DataFrame(columns=['user_id', 'history', 'target'], data=rws)
        data_train.set_index('user_id', inplace=True)

        # генерация валидации
        data_valid = data_likes.loc[data_likes['movie_id'].isin(indx_pop), :].copy()
        data_valid['idx'] = data_valid['movie_id'].map(self.movies_indx)

        q = list(data_valid.groupby(by='user_id')[['ts', 'idx']])
        rws = []
        for us_id, v in q:
            msk = v['ts'] < '2007-06-03 19:17:18'
            if np.sum(msk) == 0 or np.sum(msk) == len(v['ts']):
                continue
            rws.append((us_id, v.loc[msk, 'idx'].values, v.loc[~msk, 'idx'].values))

        data_valid = pd.DataFrame(columns=['user_id', 'history', 'target'], data=rws)
        data_valid.set_index('user_id', inplace=True)

        return data_train, data_valid



    def fit(self, x: pd.DataFrame,
            x_valid: pd.DataFrame,
            save_mode: bool=True,
            n_epoch: int=config.N_EPOCH,
            lr: float=config.LR_OPTIMIZER,
            verbose: bool=True,
            batch: int=config.BATCH,
            pos_weight: float=config.POS_WEIGHT,
            embedding_dim=config.EMBEDDING_DIM):

        self.model = nn.Embedding(num_embeddings=self.count_popfilms+1,
                                  embedding_dim=embedding_dim,
                                  padding_idx=0)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        iter = (len(x) + batch - 1) // batch


        for epoch in range(n_epoch):
            p = np.random.permutation(len(x))
            zz = []
            for i in range(iter):
                idx_l, idx_r = batch * i, min(batch * (i + 1), len(x))
                batch_size = idx_r - idx_l

                H = torch.zeros((batch_size, self.count_popfilms+1))
                for j, e in enumerate(p[idx_l:idx_r]):
                    H[j, x['history'].iloc[e]] = 1

                T = torch.zeros((batch_size, self.count_popfilms+1))
                for j, e in enumerate(p[idx_l:idx_r]):
                    T[j, x['target'].iloc[e]] = 1

                msk = torch.ones((batch_size, self.count_popfilms+1)) - H

                U = (H @ self.model.weight) / H.sum(dim=1, keepdim=True)
                S = U @ self.model.weight.T

                loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]), reduction='none')
                z = (loss(S, T) * msk).sum() / msk.sum()
                zz.append(z.item())
                optimizer.zero_grad()
                z.backward()
                optimizer.step()

            if verbose:
                print(f'epoch: {epoch}, logloss: {np.mean(zz)}, recall: {self.get_recall(x_valid, topk=200)}')

        if save_mode:
            torch.save(self.model.state_dict(), config.TWO_TOWER_DIR / 'model.pt')
            with open(config.TWO_TOWER_DIR / 'movies.json', 'w') as f:
                json.dump(self.movies_indx, f)

    def forward(self, save_mode: bool=True,
                n_epoch: int=config.N_EPOCH,
                lr: float=config.LR_OPTIMIZER,
                batch: int=config.BATCH,
                pos_weight: float=config.POS_WEIGHT,
                embedding_dim=config.EMBEDDING_DIM
                ):
        xt, xv = self.data_fit()
        return self.fit(xt, xv,
                        n_epoch=n_epoch,
                        lr=lr,
                        batch=batch,
                        save_mode=save_mode,
                        pos_weight=pos_weight,
                        embedding_dim=embedding_dim)

    @classmethod
    def load(cls, movies_path: pathlib.Path=config.TWO_TOWER_DIR / 'movies.json',
             model_path: pathlib.Path=config.TWO_TOWER_DIR / 'model.pt'):
        sd = torch.load(model_path, map_location='cpu')
        model = nn.Embedding(sd['weight'].shape[0], sd['weight'].shape[1], padding_idx=0)
        model.load_state_dict(sd)

        with open(movies_path, 'r') as f:
            q = json.load(f)
            movies_indx = {int(i):v for i, v in q.items()}

        return cls(model=model,
                   movies_indx=movies_indx)


    def get_top(self, x: pd.DataFrame, k: int=200):
        pass

    def recommend(self, history: list[int],
                  n: int=200, exclude: list[int]=None):

        if exclude is None:
            exclude = []

        idx_h = [self.movies_indx[i]
               for i in history if i in self.movies_indx]
        idx_exc = [self.movies_indx[i]
               for i in exclude if i in self.movies_indx]

        if len(idx_h) == 0:
            return []

        with torch.no_grad():
            h = torch.zeros((1, self.count_popfilms+1))
            h[0, idx_h] = 1


            u = (h @ self.model.weight) / h.sum(dim=1, keepdim=True)
            s = u @ self.model.weight.T
            s[0, idx_exc] = float('-inf')
            s[0, 0] = float('-inf')

        top_n = torch.topk(s, dim=1,
                           k=n).indices[0].tolist()
        return [
            self.rev_movies_indx[i] for i in top_n
        ]



