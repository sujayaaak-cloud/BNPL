import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans

st.set_page_config(page_title="BNPL Risk Analysis", layout="wide")

st.title("💳 BNPL Customer Risk Analysis Dashboard")

# =========================
# LOAD DATA
# =========================
@st.cache_data
def load_data():
    df = pd.read_csv("bnpl_sample_40000.csv")
    return df

df = load_data()

st.subheader("📊 Dataset Overview")
st.write("Shape:", df.shape)
st.dataframe(df.head())

# =========================
# DEFAULT DISTRIBUTION
# =========================
st.subheader("Default Distribution")

fig, ax = plt.subplots()
df['Default'].value_counts().plot(kind='bar', ax=ax)
st.pyplot(fig)

st.write(f"Default Rate: {df['Default'].mean()*100:.2f}%")

# =========================
# HISTOGRAMS
# =========================
st.subheader("📉 Feature Distributions")

col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots()
    sns.histplot(data=df, x='CreditScore', hue='Default', kde=True, ax=ax)
    st.pyplot(fig)

with col2:
    fig, ax = plt.subplots()
    sns.histplot(data=df, x='DTIRatio', hue='Default', kde=True, ax=ax)
    st.pyplot(fig)

# =========================
# CORRELATION HEATMAP
# =========================
st.subheader("📌 Correlation Heatmap")

numeric_df = df.select_dtypes(include='number')
fig, ax = plt.subplots(figsize=(8,5))
sns.heatmap(numeric_df.corr(), annot=True, ax=ax)
st.pyplot(fig)

# =========================
# DATA PREPROCESSING
# =========================
st.subheader("⚙️ Model Processing")

df2 = df.copy()
df2.drop('LoanID', axis=1, inplace=True)

cat_cols = ['Education','EmploymentType','MaritalStatus',
            'HasMortgage','HasDependents','LoanPurpose','HasCoSigner']

le = LabelEncoder()
for col in cat_cols:
    df2[col] = le.fit_transform(df2[col])

X = df2.drop('Default', axis=1)
y = df2['Default']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =========================
# KMEANS CLUSTERING
# =========================
st.subheader("📊 Customer Segmentation (KMeans)")

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df2['Cluster'] = kmeans.fit_predict(X_scaled)

cluster_summary = df2.groupby('Cluster')[['CreditScore','DTIRatio','Income','InterestRate','Default']].mean()

st.write("Cluster Summary")
st.dataframe(cluster_summary)

# =========================
# RISK SEGMENTATION
# =========================
risk_map = cluster_summary['Default'].rank().astype(int).to_dict()
label_map = {k: ['Low Risk','Medium Risk','High Risk'][v-1] for k,v in risk_map.items()}

df2['RiskSegment'] = df2['Cluster'].map(label_map)

st.subheader("Risk Segments")
st.write(df2['RiskSegment'].value_counts())

# =========================
# USER INPUT PREDICTION
# =========================
st.subheader("🔍 Predict Customer Risk")

credit = st.slider("Credit Score", 300, 900, 600)
dti = st.slider("DTI Ratio", 0.0, 1.0, 0.3)
income = st.number_input("Income", value=50000)
interest = st.slider("Interest Rate", 0.0, 30.0, 10.0)

if st.button("Predict Risk Segment"):
    input_data = np.array([[credit, dti, income, interest] + [0]* (X.shape[1]-4)])
    input_scaled = scaler.transform(input_data)
    cluster = kmeans.predict(input_scaled)[0]
    risk = label_map[cluster]

    st.success(f"Predicted Risk: {risk}")
