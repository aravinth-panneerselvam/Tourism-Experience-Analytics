import streamlit as st
import pandas as pd
import numpy as np
import pickle
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split,RandomizedSearchCV
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from catboost import CatBoostRegressor
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMClassifier
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

st.title("🌍 Tourism Analytics App")
# =======================================
# Loading Model & Data
# =======================================

model = pickle.load(open('catboost_model_regression.pkl', 'rb'))

# Encoders
city_encoder = pickle.load(open("city_encoder.pkl","rb"))
country_encoder = pickle.load(open("country_encoder.pkl","rb"))
type_encoder = pickle.load(open("type_encoder.pkl","rb"))
attraction_encoder = pickle.load(open("attraction_encoder.pkl","rb"))
visit_encoder = pickle.load(open("visit_encoder.pkl","rb"))
scaler = pickle.load(open("scaling.pkl","rb"))

# Reading original and feature engineered data
data = pd.read_csv('final_processed_data.csv')
df = pd.read_csv("final_data_with_feature_engineering.csv")

# --- User-Specific features ---
user_stats = data.groupby("UserId")["Rating"].agg(
    Avg_user_rating="mean",
    User_visit_count="count"
).reset_index()

# --- Attraction-specific features ---
attraction_stats = data.groupby("Attraction")["Rating"].agg(
    Attraction_avg_rating="mean",
    Attraction_popularity="count"
).reset_index()

# Merge with the data
data = data.merge(user_stats, on="UserId", how="left")
data = data.merge(attraction_stats, on="Attraction", how="left")
st.header('Rating Predictor')

#===========================================================================
# Getting input from the features
#===========================================================================

# City selection (independent)
city = st.selectbox("City", sorted(data['CityName'].unique()))

# Filter data based on selected city
city_filtered_data = data[data['CityName'] == city]

# Country selection (dependent on city)
country_options = sorted(city_filtered_data['Country'].unique())
country = st.selectbox("Country", country_options)

# Filter data based on selected city and country
city_country_filtered_data = city_filtered_data[city_filtered_data['Country'] == country]

# Attraction Type selection (dependent on city and country)
attraction_type_options = sorted(city_country_filtered_data['AttractionType'].unique())
attraction_type = st.selectbox("Attraction Type", attraction_type_options)

# Filter data based on selected city, country, and attraction type
city_country_type_filtered_data = city_country_filtered_data[
    city_country_filtered_data['AttractionType'] == attraction_type
]

# Attraction selection (dependent on city, country, and attraction type)
attraction_options = sorted(city_country_type_filtered_data['Attraction'].unique())
attraction = st.selectbox("Attraction", attraction_options)

# Filter data based on all previous selections
final_filtered_data = city_country_type_filtered_data[
    city_country_type_filtered_data['Attraction'] == attraction
]

# Visit Mode selection (dependent on all previous selections)
visit_options = sorted(data['VisitMode'].unique())
visit = st.selectbox("Visit Mode", visit_options)

#=============================================================
# Prediction
#=============================================================

if st.button("🔮 Predict Rating",key="predict_button_1"):
    try:
        # Step 1: Filter dataset for user’s combination
        subset = data[
            (data['CityName'] == city) &
            (data['Country'] == country) &
            (data['AttractionType'] == attraction_type) &
            (data['Attraction'] == attraction) &
            (data['VisitMode'] == visit)
        ]
    
     # Step 2: Handle fallback (no exact match)
        if subset.empty:
            # st.warning("No exact match found. Using overall average values for engineered features.")
            Avg_user_rating = data['Avg_user_rating'].mean()
            User_visit_count = data['User_visit_count'].mean()
            Attraction_avg_rating = data['Attraction_avg_rating'].mean()
            Attraction_popularity = data['Attraction_popularity'].mean()
            
        else:
            # Step 3: Compute average engineered features for the matching records
            Avg_user_rating = subset['Avg_user_rating'].mean()
            User_visit_count = subset['User_visit_count'].mean()
            Attraction_avg_rating = subset['Attraction_avg_rating'].mean()
            Attraction_popularity = subset['Attraction_popularity'].mean()
           

        # Step 4: Encode categorical features
        input_data = {
            'city_encoded': city_encoder.transform([city])[0],
            'country_encoded': country_encoder.transform([country])[0],
            'attraction_type_encoded': type_encoder.transform([attraction_type])[0],
            'attraction_encoded': attraction_encoder.transform([attraction])[0],
            'visit_encoded': visit_encoder.transform([visit])[0],
            'Avg_user_rating': Avg_user_rating,
            'User_visit_count': User_visit_count,
            'Attraction_avg_rating': Attraction_avg_rating,
            'Attraction_popularity': Attraction_popularity
        }

        input_df = pd.DataFrame([input_data])
        scaled_input = scaler.transform(input_df)
        scaled_input_df = pd.DataFrame(scaled_input, columns=input_df.columns)

        # Step 5: Make prediction
        prediction = model.predict(scaled_input_df)
        st.success(f"⭐ Predicted Rating: {round(prediction[0], 1)}")

        # Optional: Display engineered features used
        with st.expander("See engineered features used in prediction"):
            st.write(pd.DataFrame([input_data]))

    except Exception as e:
        st.error(f"⚠️ Error during prediction: {e}")
st.divider()

#=====================================================================
# Classification
#=====================================================================
st.header('Classification')
cmodel = joblib.load('lightgbm.pkl')  
col1, col2 = st.columns(2)

#Loading the data
data1 = pd.read_csv('final_processed_data_classification.csv')

# loading the encoders
city_le = pickle.load(open('city_cl_encoder.pkl', 'rb'))
country_le = pickle.load(open('country_cl_encoder.pkl', 'rb'))
attraction_le = pickle.load(open('attraction_cl_encoder.pkl', 'rb'))
type_le = pickle.load(open('type_cl_encoder.pkl', 'rb'))
target_le = pickle.load(open('target_cl_encoder.pkl', 'rb')) # ------> Target Column

cl_scaler = pickle.load(open('scaling_classification.pkl', 'rb'))


with col1:
    attraction_options = sorted(data1['Attraction'].unique())
    input_attraction = st.selectbox("Attraction", attraction_options)

df1 = data1[data1['Attraction'] == input_attraction]

# Build input dataframe
input_data2 = pd.DataFrame({
        'UserId': df1['UserId'],
        'TransactionId': df1['TransactionId'],
        'VisitYear': df1['VisitYear'],
        'VisitMonth': df1['VisitMonth'],
        'Rating': df1['Rating'],
        'CityName': df1['CityName'],
        'Country': df1['Country'],
        'Attraction': df1['Attraction'],
        'AttractionType': df1['AttractionType'],
        'Attraction_RatingMean': df1['Attraction_RatingMean'],
        'User_VisitCount': df1['User_VisitCount'],
        'User_AvgRating': df1['User_AvgRating'],
        'Is_Peak_Season': df1['Is_Peak_Season']
})

#Fitting the data
input_data2['CityName'] = city_le.fit(input_data2['CityName'])
input_data2['Country'] = country_le.fit(input_data2['Country'])
input_data2['Attraction'] = attraction_le.fit(input_data2['Attraction'])
input_data2['AttractionType'] = type_le.fit(input_data2['AttractionType'])

if st.button("Predict",key="predict_button_2"):

    def safe_transform(encoder, series):
        """Safely transform labels, assigning unseen labels to 'unknown'."""
        series = series.astype(str)
        known_classes = set(encoder.classes_)
        
        # Add 'unknown' class if missing
        if 'unknown' not in known_classes:
            encoder.classes_ = np.append(encoder.classes_, 'unknown')
            known_classes = set(encoder.classes_)
        
        safe_labels = [label if label in known_classes else 'unknown' for label in series]
        return encoder.transform(safe_labels)

    # Apply safe transformation
    input_data2['CityName'] = safe_transform(city_le, input_data2['CityName'])
    input_data2['Country'] = safe_transform(country_le, input_data2['Country'])
    input_data2['Attraction'] = safe_transform(attraction_le, input_data2['Attraction'])
    input_data2['AttractionType'] = safe_transform(type_le, input_data2['AttractionType'])

    #Scaling the data
    input_data2 = cl_scaler.transform(input_data2)

    # Predict
    y_pred = cmodel.predict(input_data2)

    # Handle multiple predictions (if df1 has multiple rows)
    if len(y_pred) == 1:
        predicted_mode = target_le.inverse_transform(y_pred.reshape(-1, 1))[0][0]
        st.success(f"Predicted VisitMode: {predicted_mode}")
    else:
        # If multiple rows, show all predictions or aggregate
        predicted_modes = target_le.inverse_transform(y_pred.reshape(-1, 1))
        most_common = pd.Series(predicted_modes.flatten()).mode()[0]
        st.success(f"Most common predicted VisitMode: {most_common}")

st.divider()     
#=====================================================================
# Content Based Recommendation
#=====================================================================
st.header('Content Recommendation')
col1,col2 = st.columns(2)

with col1:
    attraction_options = sorted(data['Attraction'].unique())
    attr = st.selectbox("Attraction", attraction_options,key="attraction_selectbox_1")

# --- Combine content features ---
data['combined_features'] = (
    data['AttractionType'].astype(str) + " " +
    data['VisitMode'].astype(str) + " " +
    data['CityName'].astype(str) + " " +
    data['VisitMonth'].astype(str)
)

# --- Vectorize the text ---
vectorizer = TfidfVectorizer(stop_words='english', max_features=300)
feature_vectors = vectorizer.fit_transform(data['combined_features'])

if st.button('Recommend',key='content_recommend'):
    def recommend_content(attraction, top_n=5):
        # Get index for the given attraction
        index = data[data['Attraction'] == attraction].index[0]

        # Compute cosine similarity (for one item only)
        cosine_sim = cosine_similarity(feature_vectors[index], feature_vectors).flatten()

        # Get top_n similar indices
        similar_indices = cosine_sim.argsort()[::-1][1:top_n+1]

        # Return top results
        return df.iloc[similar_indices][['Attraction', 'AttractionType', 'CityName', 'VisitMode']]\
                .assign(similarity_score=cosine_sim[similar_indices])

        # return df.iloc[similar_indices][['Attraction', 'AttractionType', 'CityName']]

    st.dataframe(recommend_content(attr,5))

#==================================================================================================
# Collaborative Based Recommendation
#======================================================================================================
st.header('Collaborative Recommendation')
col1,col2 = st.columns(2)
with col1:
    attraction_options = sorted(data['Attraction'].unique())
    attr2 = st.selectbox("Attraction", attraction_options,key="attraction_selectbox_2")

@st.cache_data
def compute_item_similarity(data):
    user_item_matrix = data.pivot_table(
        index='UserId',
        columns='Attraction',
        values='Rating',
        aggfunc='mean'
    ).fillna(0)

    item_similarity = cosine_similarity(user_item_matrix.T)
    item_similarity_df = pd.DataFrame(
        item_similarity,
        index=user_item_matrix.columns,
        columns=user_item_matrix.columns
    )
    return item_similarity_df

item_similarity_df = compute_item_similarity(data)

if st.button("Recommend",key="collaborative_recommend"):
    def recommend_collaborative(attraction_name, top_n=5):
        if attraction_name not in item_similarity_df.columns:
            print("Attraction not found in dataset!")
            return []

        # Get similarity scores for given attraction
        sim_scores = item_similarity_df[attraction_name].sort_values(ascending=False)

        # Skip the first one (itself)
        top_recommendations = sim_scores.iloc[1:top_n+1].index.tolist()
        return top_recommendations
    st.dataframe(recommend_collaborative(attr2, top_n=5))

st.divider()   