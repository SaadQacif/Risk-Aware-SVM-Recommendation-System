"""Rating models. Every model has fit(train) and predict(users, items) -> expected rating
(or a ranking score for Popularity). Models that give a full predictive distribution also have
predict_dist(users, items) -> (levels, P)."""

from .knn import ItemKNN
from .mf import BiasedMF
from .ordinal import OrdinalLogit
from .simple import Biases, ItemMean, Popularity

__all__ = ["Biases", "BiasedMF", "ItemKNN", "ItemMean", "OrdinalLogit", "Popularity"]
