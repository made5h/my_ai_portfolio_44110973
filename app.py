
import streamlit as st
import pandas as pd
import json
import re
from groq import Groq

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Food Delivery Rating Analyzer",
    page_icon="🍔",
    layout="wide"
)

st.title("🍔 Food Delivery Rating Analyzer")
st.caption("Understand customer feedback. Improve restaurant performance.")

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "openai/gpt-oss-20b"

REQUIRED_COLUMNS = [
    "order_id",
    "restaurant",
    "cuisine",
    "delivery_minutes",
    "food_rating",
    "delivery_rating",
    "comment"
]

ROOT_CAUSE_LABELS = [
    "Food",
    "Delivery",
    "Packaging",
    "Price",
    "Other"
]

# --------------------------------------------------
# API CONNECTION
# --------------------------------------------------

def get_groq_client():
    api_key = st.secrets.get("GROQ_API_KEY")

    if not api_key:
        raise ValueError("Groq API key is missing.")

    return Groq(api_key=api_key)


# --------------------------------------------------
# DATA VALIDATION
# --------------------------------------------------

def validate_dataset(df):

    if df.empty:
        return False, "The uploaded dataset is empty."

    missing = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:
        return False, f"Missing columns: {', '.join(missing)}"

    if df["order_id"].isna().any():
        return False, "Order IDs cannot be empty."

    if df["restaurant"].isna().any():
        return False, "Restaurant names cannot be empty."

    if not df["food_rating"].between(1, 5).all():
        return False, "Food ratings must be between 1 and 5."

    if not df["delivery_rating"].between(1, 5).all():
        return False, "Delivery ratings must be between 1 and 5."

    if (df["delivery_minutes"] < 0).any():
        return False, "Delivery minutes cannot be negative."

    return True, "Dataset validation passed!"


# --------------------------------------------------
# AI RESPONSE PARSING
# --------------------------------------------------

def extract_json(response_text):

    try:
        return json.loads(response_text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", response_text, re.DOTALL)

    if match:
        return json.loads(match.group())

    raise ValueError("AI returned invalid JSON.")


# --------------------------------------------------
# LOW-RATING ROOT CAUSE ANALYSIS
# --------------------------------------------------

def classify_feedback(client, low_rated_df):

    results = []

    for _, row in low_rated_df.iterrows():

        prompt = f"""
        Classify this food delivery feedback.

        Choose exactly one category:
        Food, Delivery, Packaging, Price, Other.

        Use the customer comment and both ratings.
        If the comment is empty or there is insufficient evidence,
        choose Other.

        Food rating: {row['food_rating']}
        Delivery rating: {row['delivery_rating']}
        Comment: {row['comment']}

        Return only valid JSON:
        {{"category": "Food"}}
        """

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": "You are a careful customer feedback analyst. Return valid JSON only."
                },
                {"role": "user", "content": prompt}
            ],
            temperature=0
        )

        data = extract_json(response.choices[0].message.content)

        category = data.get("category")

        if category not in ROOT_CAUSE_LABELS:
            raise ValueError("AI returned an invalid category.")

        results.append(category)

    output = low_rated_df.copy()
    output["root_cause"] = results

    return output


# --------------------------------------------------
# RESTAURANT IMPROVEMENT SUGGESTIONS
# --------------------------------------------------

def generate_improvement_note(client, restaurant, feedback):

    prompt = f"""
    You are a restaurant improvement consultant.

    Restaurant: {restaurant}

    Customer feedback:
    {feedback}

    Write a short constructive improvement note.

    Include exactly 3 practical actions.
    Base recommendations only on the supplied feedback.
    Do not blame individual delivery workers.

    Return plain text.
    """

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "You provide practical restaurant improvement advice."
            },
            {"role": "user", "content": prompt}
        ],
        temperature=0.4
    )

    return response.choices[0].message.content


# --------------------------------------------------
# CUSTOMER REPLIES
# --------------------------------------------------

def generate_customer_replies(client, negative_comments):

    replies = []

    for _, row in negative_comments.iterrows():

        prompt = f"""
        Write a short, polite and professional response
        from the restaurant to this customer.

        Customer comment: {row['comment']}
        Food rating: {row['food_rating']}
        Delivery rating: {row['delivery_rating']}

        Rules:
        - Apologize sincerely when appropriate.
        - Be empathetic.
        - Do not blame delivery partners by name.
        - Do not invent refunds or promises.
        - Keep it under 60 words.
        """

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": "You write professional customer service replies."
                },
                {"role": "user", "content": prompt}
            ],
            temperature=0.4
        )

        replies.append(response.choices[0].message.content)

    return replies


# --------------------------------------------------
# FILE UPLOAD
# --------------------------------------------------

st.sidebar.header("📂 Upload Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload delivery_ratings.csv",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        valid, message = validate_dataset(df)

        if not valid:
            st.error(message)
            st.stop()

        st.success(message)

    except Exception as error:
        st.error(f"Unable to read CSV: {error}")
        st.stop()

else:

    try:
        df = pd.read_csv("data/delivery_ratings.csv")

        valid, message = validate_dataset(df)

        if not valid:
            st.error(message)
            st.stop()

        st.info("Using the sample dataset.")

    except FileNotFoundError:
        st.warning("Upload a CSV file to begin.")
        st.stop()

    except Exception as error:
        st.error(f"Dataset error: {error}")
        st.stop()


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

st.header("📊 Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Orders", len(df))

col2.metric(
    "Restaurants",
    df["restaurant"].nunique()
)

col3.metric(
    "Average Food Rating",
    f"{df['food_rating'].mean():.2f}/5"
)

col4.metric(
    "Average Delivery Rating",
    f"{df['delivery_rating'].mean():.2f}/5"
)

# --------------------------------------------------
# RESTAURANT SCORECARDS
# --------------------------------------------------

st.header("🏪 Restaurant Scorecards")

scores = df.groupby("restaurant").agg(
    average_food_rating=("food_rating", "mean"),
    average_delivery_rating=("delivery_rating", "mean"),
    total_orders=("order_id", "count")
).reset_index()

scores["average_food_rating"] = scores[
    "average_food_rating"
].round(2)

scores["average_delivery_rating"] = scores[
    "average_delivery_rating"
].round(2)

st.dataframe(scores, use_container_width=True)

# --------------------------------------------------
# LOW RATING FILTER
# --------------------------------------------------

st.header("⚠️ Low-Rated Orders")

low_rated_df = df[
    (df["food_rating"] <= 2) |
    (df["delivery_rating"] <= 2)
].copy()

low_rated_df["negative_score"] = low_rated_df[
    ["food_rating", "delivery_rating"]
].min(axis=1)

st.metric("Low-Rated Orders", len(low_rated_df))

st.dataframe(
    low_rated_df.drop(columns=["negative_score"]),
    use_container_width=True
)

# --------------------------------------------------
# DELIVERY TIME ANALYSIS
# --------------------------------------------------

st.header("🚚 Delivery Time vs Rating")

delivery_analysis = df.groupby(
    "delivery_minutes"
)["delivery_rating"].mean().reset_index()

st.line_chart(
    delivery_analysis.set_index("delivery_minutes")
)

correlation = df[
    ["delivery_minutes", "delivery_rating"]
].corr().iloc[0, 1]

st.write(
    f"Correlation between delivery time and delivery rating: "
    f"{correlation:.2f}"
)

# --------------------------------------------------
# ROOT CAUSE CHART
# --------------------------------------------------

st.header("🔍 AI Root Cause Analysis")

if st.button("Analyze Low-Rated Feedback"):

    if low_rated_df.empty:
        st.info("No low-rated orders found.")

    else:

        try:

            client = get_groq_client()

            # Only necessary fields are sent to AI.
            analysis_input = low_rated_df[
                [
                    "order_id",
                    "restaurant",
                    "cuisine",
                    "food_rating",
                    "delivery_rating",
                    "comment"
                ]
            ].copy()

            with st.spinner("Analyzing customer feedback..."):

                classified_df = classify_feedback(
                    client,
                    analysis_input
                )

            st.session_state["classified_df"] = classified_df

            st.success("Root cause analysis completed!")

        except Exception as error:
            st.error(f"AI analysis failed: {error}")


if "classified_df" in st.session_state:

    classified_df = st.session_state["classified_df"]

    cause_counts = classified_df[
        "root_cause"
    ].value_counts()

    st.subheader("Root Cause Distribution")

    st.bar_chart(cause_counts)

    st.subheader("Classified Feedback")

    st.dataframe(
        classified_df,
        use_container_width=True
    )

    # --------------------------------------------------
    # IMPROVEMENT NOTES
    # --------------------------------------------------

    st.header("💡 Restaurant Improvement Notes")

    if st.button("Generate Improvement Notes"):

        try:

            client = get_groq_client()

            notes = {}

            with st.spinner("Generating restaurant suggestions..."):

                for restaurant in classified_df[
                    "restaurant"
                ].unique():

                    restaurant_feedback = classified_df[
                        classified_df["restaurant"] == restaurant
                    ]

                    feedback = restaurant_feedback[
                        [
                            "root_cause",
                            "food_rating",
                            "delivery_rating",
                            "comment"
                        ]
                    ].to_dict(orient="records")

                    notes[restaurant] = generate_improvement_note(
                        client,
                        restaurant,
                        feedback
                    )

            st.session_state["improvement_notes"] = notes

        except Exception as error:
            st.error(f"Improvement generation failed: {error}")

    if "improvement_notes" in st.session_state:

        notes = st.session_state["improvement_notes"]

        for restaurant, note in notes.items():

            with st.expander(restaurant):
                st.write(note)

        notes_text = "\n\n".join(
            f"{restaurant}\n{note}"
            for restaurant, note in notes.items()
        )

        st.download_button(
            "Download Improvement Notes",
            notes_text,
            file_name="restaurant_improvement_notes.txt"
        )

    # --------------------------------------------------
    # CUSTOMER REPLIES
    # --------------------------------------------------

    st.header("💬 Customer Reply Generator")

    top_negative = classified_df.sort_values(
        by=["negative_score", "food_rating", "delivery_rating"],
        ascending=True
    ).head(5)

    if st.button("Generate Replies"):

        try:

            client = get_groq_client()

            with st.spinner("Writing customer replies..."):

                replies = generate_customer_replies(
                    client,
                    top_negative
                )

            reply_df = top_negative[
                [
                    "order_id",
                    "restaurant",
                    "comment"
                ]
            ].copy()

            reply_df["suggested_reply"] = replies

            st.session_state["reply_df"] = reply_df

        except Exception as error:
            st.error(f"Reply generation failed: {error}")

    if "reply_df" in st.session_state:

        reply_df = st.session_state["reply_df"]

        st.dataframe(
            reply_df,
            use_container_width=True
        )

        st.download_button(
            "Download Customer Replies",
            reply_df.to_csv(index=False),
            file_name="customer_replies.csv",
            mime="text/csv"
        )

# --------------------------------------------------
# DATASET DOWNLOAD
# --------------------------------------------------

st.header("📥 Download Dataset")

st.download_button(
    "Download Current Dataset",
    df.to_csv(index=False),
    file_name="delivery_ratings.csv",
    mime="text/csv"
)

st.caption("Food Delivery Rating Analyzer | Powered by Python, Pandas, Streamlit and Groq AI")
