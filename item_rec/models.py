"""This module saves different models."""

from typing import Optional

import implicit
import numpy as np
from numpy.typing import NDArray
from scipy import sparse as sp
from tqdm import tqdm


class RandomModel:
    """Random model class.

    This model randomly choose new never-seen items for user.
    """

    def __init__(self, n_recs: int = 10, random_state: Optional[int] = None) -> None:
        """Initializes the instance of random model.

        Args:
            n_recs: number of items to recommend for each user
            random_state: seed for reproducible recommendations
        """
        self.n_recs = n_recs
        self.rng = np.random.default_rng(random_state)

    def fit(self, train_dataset: sp.csr_matrix) -> None:
        """Train model.

        Args:
            train_dataset: dataset wihtout test items
        """
        self.train_dataset = train_dataset.toarray()
        self.num_of_users = train_dataset.shape[0]
        self.recommends: list[NDArray] = []

        for user in tqdm(range(self.num_of_users)):
            unseen_items = np.where(self.train_dataset[user] == 0)[0]
            self.recommends.append(
                self.rng.choice(
                    unseen_items,
                    min(self.n_recs, len(unseen_items)),
                    replace=False,
                )
            )

    def predict(self) -> list[NDArray]:
        """This function gives recommendations for users.

        Returns:
            recommends: list of recommendations for users
        """
        return self.recommends


class IALS:
    """Implicit Alternating Least Squares model.

    Attributes:
        model: trained model that makes recommendations
    """

    def __init__(
        self,
        emb_size: int = 100,
        reg_coef: float = 0.1,
        n_iter: int = 15,
        n_recs: int = 10,
        random_state: Optional[int] = None,
    ) -> None:
        """Initializes the instance of IALS model.

        Args:
            emb_size: size of user and item embeddings
            reg_coef: regularization coefficient
            n_iter: number of iterations
            n_recs: number of items to recommend for each user
            random_state: seed for reproducible training
        """
        self.n_recs = n_recs
        self.model = implicit.als.AlternatingLeastSquares(
            factors=emb_size,
            regularization=reg_coef,
            iterations=n_iter,
            random_state=random_state,
        )

    def fit(
        self, train_dataset: sp.csr_matrix
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Train model.

        Args:
            train_dataset: dataset wihtout test items
        """
        self.train_dataset = train_dataset
        self.model.fit(train_dataset)

        return self.model.user_factors, self.model.item_factors

    def predict(self) -> list[NDArray[np.int_]]:
        """Predict recommendations for users.

        Returns:
            recommends: list of recommendations for users
        """
        user_ids = np.arange(self.train_dataset.shape[0])
        item_ids, _ = self.model.recommend(
            user_ids,
            self.train_dataset,
            N=self.n_recs,
            filter_already_liked_items=True,
        )

        return list(item_ids)
