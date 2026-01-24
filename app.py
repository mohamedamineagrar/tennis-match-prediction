import streamlit as st
import pandas as pd
import joblib


model = joblib.load("lgb_model.pkl")


surface_map = {
    "Hard (1)": 1,
    "Clay (2)": 2,
    "Grass (3)": 3,
    "Carpet (4)": 4
}

level_map = {
    "Grand Slam (G)": 4,
    "Masters 1000 (M)": 3,
    "ATP 500 / 250 (A)": 2,
    "Futures / Challenger (F)": 1
}

st.set_page_config(page_title="Tennis Match Predictor", layout="centered")

st.title("🎾 Tennis Match Winner Prediction")
st.write("Predict the winner based on rankings, age, surface, and tournament level.")

st.divider()


st.subheader("Player 1")

p1_rank = st.number_input("Player 1 Rank", min_value=1, value=50)
p1_rank_points = st.number_input("Player 1 Rank Points", min_value=0, value=1500)
p1_age = st.number_input("Player 1 Age", min_value=15.0, value=25.0)
p1_days = st.number_input("Days since Player 1 last match", min_value=0, value=7)


st.subheader("Player 2")

p2_rank = st.number_input("Player 2 Rank", min_value=1, value=80)
p2_rank_points = st.number_input("Player 2 Rank Points", min_value=0, value=1000)
p2_age = st.number_input("Player 2 Age", min_value=15.0, value=27.0)
p2_days = st.number_input("Days since Player 2 last match", min_value=0, value=7)


st.subheader("Match Information")

surface_label = st.selectbox("Surface", list(surface_map.keys()))
level_label = st.selectbox("Tournament Level", list(level_map.keys()))

surface_num = surface_map[surface_label]
tourney_level_num = level_map[level_label]

month = st.selectbox("Month", list(range(1, 13)))
day = st.selectbox("Day", list(range(1, 32)))




if st.button("🔮 Predict Winner"):
    input_df = pd.DataFrame([{
        "p1_rank": p1_rank,
        "p1_rank_points": p1_rank_points,
        "p1_age": p1_age,
        "p1_days_since_last": p1_days,
        "p2_rank": p2_rank,
        "p2_rank_points": p2_rank_points,
        "p2_age": p2_age,
        "p2_days_since_last": p2_days,
        "tourney_level_num": tourney_level_num,
        "surface_num": surface_num,
        "month": month,
        "day": day
    }])

    proba = model.predict_proba(input_df)[0]

    p1_win = proba[1]
    p2_win = 1 - p1_win

  
    st.divider()

    if p1_win > p2_win:
        st.success(f"🏆 **Predicted Winner: Player 1**")
        st.metric("Confidence", f"{p1_win:.2%}")
    else:
        st.success(f"🏆 **Predicted Winner: Player 2**")
        st.metric("Confidence", f"{p2_win:.2%}")
