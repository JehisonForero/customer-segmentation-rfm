# E-commerce Customer Segmentation (RFM + K-Means, K-Prototypes, DBSCAN)

Segmenting ~50,000 customers of a fashion e-commerce platform to support targeted marketing: who are the best customers, who is about to churn, and where they live.

![Choosing K with the elbow method and silhouette score](images/kmeans_k_selection.png)

## What I did
1. **Data preparation** — joined transactions, customers and products; kept only successful payments; checked duplicates, nulls and outliers.
2. **RFM features** — *Recency* (days since last purchase), *Frequency* (number of purchases) and *Monetary* (total spent) per customer, transformed with `log1p` and scaled with `RobustScaler` to reduce the effect of extreme buyers.
3. **K-Means** — evaluated K = 2…10 with the elbow method and silhouette score, and chose **K = 5** as the best balance between cluster separation and business usefulness (distinct, actionable profiles).
4. **K-Prototypes** — enriched the segmentation with categorical and demographic variables (gender, device type, age, customer tenure, location) that K-Means cannot handle directly.
5. **DBSCAN on geolocation** — clustered customers by home location using the **Haversine distance** (≈10 km radius) to find geographic concentrations and isolated customers.
6. **Business actions** — proposed actions per segment: loyalty programmes for high-value customers, reactivation campaigns for inactive ones and onboarding offers for recent customers.

![Median recency, frequency and monetary value per cluster](images/rfm_cluster_profiles.png)

## Tech stack
Python · pandas · scikit-learn (K-Means, DBSCAN, RobustScaler, silhouette) · kmodes (K-Prototypes) · Matplotlib · Seaborn · Plotly

## How to run
```bash
pip install -r requirements.txt
# put transactions.csv, customer.csv and product.csv in data/
jupyter notebook customer_segmentation_rfm.ipynb
```
The dataset is a fashion e-commerce dataset (transactions, customers and products) provided for the course; it is not included because of its size (~280 MB).
The notebook is written in Spanish.

## Context
Unsupervised Machine Learning course — Master in Artificial Intelligence, UNIR (2026).

## Author
**Jehison Andrés Forero Martínez** — [LinkedIn](https://www.linkedin.com/in/jehison-andres-forero-martinez)
