import joblib
import streamlit as st
import pandas as pd

model = joblib.load("mental_health_predictor.pkl")

st.set_page_config(
    page_title="Mental Health prediction",
    layout="wide"
)

st.title("Student Social Media And Mental Health Predictor")
df = pd.read_csv("Student Social Media And Mental Health Impact.csv")
st.header("User Interface")
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []
with st.form("mental health form"):
   Name = st.text_input("Enter your name")
   st.subheader("Numarical Informantion")
   age = st.number_input("Enter your age",min_value=1,max_value=100)
   average_daily_hours = st.number_input("Average daily Hours",min_value=0.0,max_value=24.0,step=0.5)
   Daily_unlocks = st.number_input("How many times unlock your phone",min_value=0)
   study_hours = st.number_input("Total study Hours",min_value=0.0,max_value=24.0,step=0.5)
   physical_activity = st.number_input("Daily physical activity",min_value=0.0,max_value=15.0,step=0.5)
   sleep_hours = st.number_input("Daily sleep Hours",min_value=0.0,max_value=24.0,step=0.5)
   st.subheader("Categorical Information")
   gender = st.selectbox("Select your gender",df["Gender"].unique().tolist())
   country = st.selectbox("Select Country",df["Country"].unique().tolist())
   Academic_level = st.selectbox("Select Study Level",df["Academic_Level"].unique().tolist())
   used_platform = st.selectbox("Select most used platform",df["Most_Used_Platform"].unique().tolist())
   Purpose_Of_Use = st.selectbox("`Purpose of use",df["Purpose_Of_Use"].unique().tolist())
   Stress_Level = st.selectbox("Stress level",df["Stress_Level"].unique().tolist())
   submit = st.form_submit_button("Submit Information")

   if submit:
      st.success("Information submitted successfully!")
      data = {
         'Age' : age,
         'Gender' : gender,
         'Country' : country,
         'Academic_Level' : Academic_level,
         'Most_Used_Platform' : used_platform,
         'Purpose_Of_Use' : Purpose_Of_Use,
         'Avg_Daily_Usage_Hours' : average_daily_hours,
         'Daily_Unlocks' : Daily_unlocks,
         'Study_Hours' : study_hours,
         'Physical_Activity_Hours' : physical_activity,
         'Sleep_Hours_Per_Night' : sleep_hours,
         'Stress_Level' : Stress_Level,
        }
      person_data = pd.DataFrame([data])
      st.subheader(" Your data ")
      st.dataframe(person_data)
      predict_data = model.predict(person_data)
      predicted_score = float(predict_data[0])
      st.subheader("Prediction Result")
      st.metric(
    "Predicted Mental Health Score",
    round(predicted_score, 2)
    )
      st.session_state.prediction_history.append({
    "Name": Name,
    "Predicted_Score": predicted_score
       })
      person_data["Predicted_Mental_Health_Score"] = predicted_score
      csv_data = person_data.to_csv(index=False)
      
if submit:
    st.download_button(
        label="Download Prediction Report",
        data=csv_data,
        file_name="mental_health_prediction.csv",
        mime="text/csv"
    )
      
st.sidebar.header("DATA INFO")
with st.sidebar.expander("Prediction history"):
 history_df = pd.DataFrame(st.session_state.prediction_history)
 st.subheader("Prediction History")
 st.dataframe(history_df)