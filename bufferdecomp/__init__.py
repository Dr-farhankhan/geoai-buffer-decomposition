"""bufferdecomp: decompose the effect of a training-validation buffer in
spatial cross-validation into a class-composition component and a
proximity (spatial-separation) component.

Companion code for "Beyond spatial blocking: disentangling proximity and
training-composition effects in buffered validation of geospatial AI"
(Computers & Geosciences, submitted).
"""
from .geometry import rect_min_edge_km
from .splits import (kmeans_folds, eligible_after_buffer, class_fractions,
                     match_composition, build_fold_designs)
from .stats import hierarchical_bootstrap, paired_contrast, equivalence_test
from .variogram import empirical_variogram, fit_exponential

__version__ = "1.0.0"
__all__ = ["rect_min_edge_km", "kmeans_folds", "eligible_after_buffer",
           "class_fractions", "match_composition", "build_fold_designs",
           "hierarchical_bootstrap", "paired_contrast", "equivalence_test",
           "empirical_variogram", "fit_exponential"]
