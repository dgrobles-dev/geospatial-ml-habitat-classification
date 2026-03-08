# Geospatial Machine Learning Pipeline for Habitat Classification

This project implements a full pipeline for extracting spectral features
from aerial imagery and training machine learning models to classify
habitat types.

The workflow includes:

- extraction of zonal statistics from RGB orthophotos
- feature engineering using spectral indices
- supervised classification using LDA and XGBoost
- model evaluation and visualization