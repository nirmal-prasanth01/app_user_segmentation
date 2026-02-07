[4:32 pm, 4/2/2026] Nirmal Prasanth: # App User Behavior Segmentation (K-Means + Streamlit)

An interactive Machine Learning dashboard that segments app users into behavioral groups using *K-Means clustering*.

Users can upload a feature-engineered CSV file and instantly get:

-> Cluster predictions  
-> Engagement segment labels  
-> Data preview  
-> Segment distribution chart  
-> Download segmented results  

---

## Live Features

- Upload CSV file
- Automatic scaling
- K-Means prediction
- Engagement segmentation:
  - Low Engagement
  - Medium Engagement
  - High Engagement
- Visualization dashboard
- Download segmented CSV

---

##  Tech Stack

- Python
- Pandas
- Scikit-learn
- Streamlit
- Joblib
- Matplotlib / Seaborn

---

##  Project Structure
│
├── dashboard/
│   └── app.py              # Streamlit app
│
├── models/
│   ├── kmeans.pkl          # Trained model
│   └── scaler.pkl          # Standard scaler
│
├── data/
│   └── processed/
│       └── feature_engineered_data.csv
│
├── requirements.txt
└── README.md