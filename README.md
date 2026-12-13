# Shopper Spectrum: Customer Segmentation and Product Recommendations

Online retail transaction data par customer segmentation (RFM + KMeans) aur item-based collaborative filtering product recommendation, ek Streamlit web app ke saath.

**Live app:** https://shopper-spectrum-ft9s.onrender.com

> Ye app Render ke free tier par hai. 15 minute idle rehne ke baad ye sleep karti hai, to pehli baar load hone mein 30 se 60 second lag sakte hain.

## Screenshots

![Home](screenshots/home.png)
![Customer Segmentation](screenshots/segmentation.png)
![Product Recommendation](screenshots/recommendation.png)

## Features

- **Customer Segmentation:** Recency, Frequency aur Monetary input karke customer ka segment predict karo (High-Value, Regular, Occasional, At-Risk).
- **Product Recommendation:** Dropdown mein product ka naam type karke search karo, select karo, aur 5 similar products pao. Exact spelling yaad rakhne ki zaroorat nahi.
- **Analytics & Insights:** Segment share aur monthly revenue/orders ke charts.

## Dataset

Online Retail dataset (transactions, 2022-2023). Raw data mein 541,909 rows hain. Cleaning ke baad 392,692 rows, 4,338 customers, aur 18,532 invoices bache.

Dataset link: https://archive.ics.uci.edu/dataset/352/online+retail

## Project Steps

1. **Data Understanding:** Shape, data types, missing values aur duplicates check kiye.
2. **Data Cleaning:** CustomerID missing wali rows, cancelled invoices (InvoiceNo 'C' se start), zero/negative Quantity aur UnitPrice hataye. `TotalPrice` banaya.
3. **EDA:** Country-wise orders, top products, monthly revenue trend, aur spend distribution dekhe.
4. **RFM Feature Engineering:** Recency, Frequency aur Monetary har customer ke liye banaye.
5. **Clustering:** RFM ko `log1p` aur `StandardScaler` se transform karke KMeans chalaya. Elbow curve aur Silhouette score se k=4 choose kiya.
6. **Segment Labeling:** Cluster averages ke basis par High-Value, Regular, Occasional aur At-Risk labels diye.
7. **Recommendation:** Product x Customer matrix se item-item cosine similarity nikaali, aur top 5 similar products return kiye.
8. **Deployment:** Models ko `.pkl` files mein save kiya aur Streamlit app ko Render par deploy kiya.

## Results

| Segment | Customers | Avg Recency (days) | Avg Frequency | Avg Monetary |
|---|---|---|---|---|
| High-Value | 713 | 12.2 | 13.8 | 8,088 |
| Regular | 1,166 | 71.6 | 4.1 | 1,802 |
| Occasional | 837 | 17.7 | 2.2 | 557 |
| At-Risk | 1,622 | 181.5 | 1.3 | 341 |

k=4 par Silhouette score lagbhag 0.34 hai. Customer data mein natural groups saaf nahi hote, isliye score moderate hai.

## Project Structure

```
shopper-spectrum/
├── app.py                  # Streamlit app (Home, Segmentation, Recommendation, Analytics, About)
├── segment_model.pkl       # Scaler, KMeans model, label map
├── recommender.pkl         # Top 5 similar products per product
├── dashboard_stats.pkl     # Dashboard numbers (KPIs, monthly trend, segment counts)
├── requirements.txt        # Python libraries
├── .streamlit/
│   └── config.toml         # Light theme aur toolbar settings
├── screenshots/            # README ke liye app screenshots
├── notebooks/
│   └── 01_eda_cleaning.ipynb
└── README.md
```

## Local Setup

```bash
git clone https://github.com/AbhishekNimaje435/shopper-spectrum.git
cd shopper-spectrum
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
streamlit run app.py
```

Browser mein `http://localhost:8501` khulega.

Notebook chalane ke liye extra libraries chahiye:

```bash
pip install matplotlib seaborn plotly jupyterlab
```

## Notes

- Dataset (`data/`) GitHub par nahi hai, kyunki wo `.gitignore` mein hai. Notebook chalane ke liye dataset ko `data/online_retail.csv` mein rakhna hoga (encoding: `ISO-8859-1`).
- Dec 2023 ka data partial hai (9 din), isliye monthly trend ke last point ko kam nahi samajhna chahiye.
- PAPER CRAFT, LITTLE BIRDIE ek bulk-order outlier hai (80,995 units). Isko notebook mein explain kiya gaya hai.

## Tech Stack

Python, Pandas, NumPy, Scikit-learn, Streamlit, Joblib, Matplotlib, Seaborn, Plotly
