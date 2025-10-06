import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier

# Load the dataset
@st.cache_data
def load_data():
    return pd.read_csv('ClassifiedData.csv', index_col=0)

# Load the trained model
@st.cache_resource
def load_model():
    with open('knn_model.pkl', 'rb') as f:
        return pickle.load(f)

# Preprocess the data
def preprocess_data(df):
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df.drop('TARGET CLASS', axis=1))
    return pd.DataFrame(scaled, columns=df.columns[:-1]), df['TARGET CLASS'], scaler

# Plot error rate
def plot_error_rate(X_train, X_test, y_train, y_test):
    error_rate = []
    for i in range(1, 40):
        knn = KNeighborsClassifier(n_neighbors=i)
        knn.fit(X_train, y_train)
        pred_i = knn.predict(X_test)
        error_rate.append(np.mean(pred_i != y_test))
    fig, ax = plt.subplots()
    ax.plot(range(1, 40), error_rate, color='blue', linestyle='dashed', marker='o',
            markerfacecolor='red', markersize=10)
    ax.set_title('Error Rate vs K Value')
    ax.set_xlabel('K')
    ax.set_ylabel('Error Rate')
    return fig

# Streamlit UI
st.title("🔍 KNN Classifier App")

df = load_data()
model = load_model()
df_feat, target, scaler = preprocess_data(df)
X_train, X_test, y_train, y_test = train_test_split(df_feat, target, test_size=0.3, random_state=42)

# Sidebar input
st.sidebar.header("Input Features")
user_input = [st.sidebar.slider(col, float(df_feat[col].min()), float(df_feat[col].max()), float(df_feat[col].mean())) for col in df_feat.columns]

if st.sidebar.button("Predict"):
    input_array = np.array(user_input).reshape(1, -1)
    prediction = model.predict(input_array)
    st.subheader("Prediction Result")
    st.write(f"🎯 Predicted Class: **{prediction[0]}**")

if st.checkbox("Show Raw Data"):
    st.write(df)

if st.checkbox("Show Model Evaluation"):
    pred = model.predict(X_test)
    st.text("Confusion Matrix")
    st.text(confusion_matrix(y_test, pred))
    st.text("Classification Report")
    st.text(classification_report(y_test, pred))

if st.checkbox("Show Error Rate Plot"):
    fig = plot_error_rate(X_train, X_test, y_train, y_test)
    st.pyplot(fig)
