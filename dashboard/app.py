"""
Streamlit dashboard for transaction categorization.
"""
import streamlit as st
import pandas as pd
import requests
import json
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys
sys.path.append('.')

from api.predictor import HybridPredictor


# Page config
st.set_page_config(
    page_title="Transaction Categorization Dashboard",
    page_icon="💳",
    layout="wide"
)

# Initialize session state
if 'predictor' not in st.session_state:
    st.session_state.predictor = None
if 'predictions' not in st.session_state:
    st.session_state.predictions = None


@st.cache_resource
def load_predictor():
    """Load predictor (cached)."""
    return HybridPredictor()


def main():
    st.title("💳 Hybrid AI Transaction Categorization")
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("Navigation")
        page = st.radio(
            "Select Page",
            ["Single Prediction", "Bulk Prediction", "Feedback", "Metrics", "Taxonomy"]
        )
        
        st.markdown("---")
        st.markdown("### About")
        st.markdown("""
        This system uses a hybrid approach:
        - **Layer 1**: Rule-based matching
        - **Layer 2**: Sentence embeddings
        - **Layer 3**: ML classifier
        """)
    
    # Load predictor
    if st.session_state.predictor is None:
        with st.spinner("Loading model..."):
            st.session_state.predictor = load_predictor()
    
    predictor = st.session_state.predictor
    
    # Route to pages
    if page == "Single Prediction":
        single_prediction_page(predictor)
    elif page == "Bulk Prediction":
        bulk_prediction_page(predictor)
    elif page == "Feedback":
        feedback_page()
    elif page == "Metrics":
        metrics_page()
    elif page == "Taxonomy":
        taxonomy_page()


def single_prediction_page(predictor):
    """Single transaction prediction page."""
    st.header("Single Transaction Prediction")
    
    # Input
    col1, col2 = st.columns([2, 1])
    
    with col1:
        raw_text = st.text_input(
            "Enter transaction string:",
            value="UPI-PAYTM-FOODPANDA 12-11-24 340 INR",
            help="Enter a raw transaction string"
        )
    
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        predict_btn = st.button("Predict", type="primary", use_container_width=True)
    
    # Sample transactions
    with st.expander("📝 Sample Transactions"):
        samples = [
            "UPI-PAYTM-FOODPANDA 12-11-24 340 INR",
            "AMAZON SHOPPING 15-11-2024 RS.2499",
            "UBER RIDE 18NOV24 250",
            "BIGBASKET GROCERY ORDER 20-11 1200 INR",
            "HP PETROL PUMP FUEL 22/11/24 3500",
            "NETFLIX SUBSCRIPTION 01-11-2024 649"
        ]
        for sample in samples:
            if st.button(sample, key=sample):
                raw_text = sample
                predict_btn = True
    
    if predict_btn and raw_text:
        with st.spinner("Predicting..."):
            result = predictor.predict(raw_text)
        
        # Display results
        st.markdown("---")
        st.subheader("Prediction Results")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Category", result['category'])
        
        with col2:
            confidence = result['confidence']
            st.metric("Confidence", f"{confidence:.2%}")
        
        with col3:
            color = "🟢" if confidence > 0.8 else "🟡" if confidence > 0.6 else "🔴"
            st.metric("Status", f"{color} {'High' if confidence > 0.8 else 'Medium' if confidence > 0.6 else 'Low'}")
        
        # Explainability
        st.markdown("---")
        st.subheader("🔍 Explainability")
        
        exp = result['explainability']
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Layer Contributions:**")
            
            # Create gauge chart
            fig = go.Figure(go.Bar(
                x=[exp['rule_confidence'], exp['classifier_confidence'], exp['similarity_score']],
                y=['Rule Match', 'ML Classifier', 'Embedding Similarity'],
                orientation='h',
                marker=dict(color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
            ))
            fig.update_layout(
                title="Confidence by Layer",
                xaxis_title="Confidence Score",
                height=250,
                margin=dict(l=0, r=0, t=40, b=0)
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("**Details:**")
            if exp['rule_match']:
                st.success(f"✓ Rule matched: **{exp['rule_match']}**")
            else:
                st.info("No rule match")
            
            if exp['top_tokens']:
                st.markdown(f"**Key tokens:** {', '.join(exp['top_tokens'])}")
            
            st.markdown(f"**Summary:** {exp['shap_summary']}")
        
        # Similar examples
        if result['similar_examples']:
            st.markdown("---")
            st.subheader("📊 Similar Examples")
            
            for i, example in enumerate(result['similar_examples'][:3]):
                with st.expander(f"Example {i+1} (Similarity: {example['similarity']:.2%})"):
                    st.code(example['raw_text'])
                    st.caption(f"Category: {example['category']}")


def bulk_prediction_page(predictor):
    """Bulk prediction page."""
    st.header("Bulk Transaction Prediction")
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=['csv'],
        help="CSV must contain a 'raw_text' column"
    )
    
    # Sample CSV download
    col1, col2 = st.columns([1, 3])
    with col1:
        sample_df = pd.DataFrame({
            'raw_text': [
                "UPI-PAYTM-FOODPANDA 12-11-24 340 INR",
                "AMAZON SHOPPING 15-11-2024 RS.2499",
                "UBER RIDE 18NOV24 250"
            ]
        })
        st.download_button(
            "Download Sample CSV",
            sample_df.to_csv(index=False),
            "sample_transactions.csv",
            "text/csv"
        )
    
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        
        if 'raw_text' not in df.columns:
            st.error("CSV must contain 'raw_text' column")
            return
        
        st.success(f"Loaded {len(df)} transactions")
        
        # Preview
        with st.expander("Preview data"):
            st.dataframe(df.head(10))
        
        # Predict button
        if st.button("Predict All", type="primary"):
            with st.spinner(f"Predicting {len(df)} transactions..."):
                results = predictor.predict_batch(df['raw_text'].tolist())
            
            # Build results dataframe
            results_df = df.copy()
            results_df['predicted_category'] = [r['category'] for r in results]
            results_df['confidence'] = [r['confidence'] for r in results]
            
            st.session_state.predictions = results_df
            
            # Summary
            st.markdown("---")
            st.subheader("📊 Summary")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total", len(results_df))
            
            with col2:
                avg_conf = results_df['confidence'].mean()
                st.metric("Avg Confidence", f"{avg_conf:.2%}")
            
            with col3:
                low_conf = (results_df['confidence'] < 0.7).sum()
                st.metric("Low Confidence", low_conf)
            
            with col4:
                unique_cats = results_df['predicted_category'].nunique()
                st.metric("Categories", unique_cats)
            
            # Category distribution
            st.markdown("---")
            st.subheader("Category Distribution")
            
            cat_counts = results_df['predicted_category'].value_counts()
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig = px.pie(
                    values=cat_counts.values,
                    names=cat_counts.index,
                    title="Transactions by Category"
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                fig = px.bar(
                    x=cat_counts.index,
                    y=cat_counts.values,
                    title="Category Counts",
                    labels={'x': 'Category', 'y': 'Count'}
                )
                fig.update_xaxes(tickangle=45)
                st.plotly_chart(fig, use_container_width=True)
            
            # Results table
            st.markdown("---")
            st.subheader("Detailed Results")
            st.dataframe(
                results_df,
                use_container_width=True,
                height=400
            )
            
            # Download
            csv = results_df.to_csv(index=False)
            st.download_button(
                "Download Results",
                csv,
                "predictions.csv",
                "text/csv",
                type="primary"
            )


def feedback_page():
    """Feedback submission page."""
    st.header("Submit Feedback")
    
    st.markdown("""
    Help improve the model by correcting mispredictions.
    Your feedback will be used in the next retraining cycle.
    """)
    
    with st.form("feedback_form"):
        transaction_id = st.text_input("Transaction ID (optional)")
        raw_text = st.text_area("Transaction Text")
        
        col1, col2 = st.columns(2)
        with col1:
            predicted_category = st.text_input("Predicted Category")
        with col2:
            correct_category = st.text_input("Correct Category")
        
        reason = st.text_area("Reason for correction (optional)")
        
        submit = st.form_submit_button("Submit Feedback", type="primary")
        
        if submit:
            if not raw_text or not correct_category:
                st.error("Please fill in required fields")
            else:
                # Save feedback
                feedback = {
                    "transaction_id": transaction_id or "manual",
                    "raw_text": raw_text,
                    "predicted_category": predicted_category,
                    "correct_category": correct_category,
                    "reason": reason
                }
                
                feedback_file = Path("data/feedback.json")
                if feedback_file.exists():
                    with open(feedback_file, "r") as f:
                        all_feedback = json.load(f)
                else:
                    all_feedback = []
                
                all_feedback.append(feedback)
                
                with open(feedback_file, "w") as f:
                    json.dump(all_feedback, f, indent=2)
                
                st.success("✓ Feedback submitted successfully!")
    
    # Show recent feedback
    st.markdown("---")
    st.subheader("Recent Feedback")
    
    feedback_file = Path("data/feedback.json")
    if feedback_file.exists():
        with open(feedback_file, "r") as f:
            all_feedback = json.load(f)
        
        if all_feedback:
            feedback_df = pd.DataFrame(all_feedback)
            st.dataframe(feedback_df.tail(10), use_container_width=True)
            st.caption(f"Total feedback entries: {len(all_feedback)}")
        else:
            st.info("No feedback submitted yet")
    else:
        st.info("No feedback submitted yet")


def metrics_page():
    """Model metrics page."""
    st.header("Model Performance Metrics")
    
    # Load metrics
    metrics_file = Path("model/metrics.json")
    if not metrics_file.exists():
        st.warning("No metrics available. Train the model first.")
        return
    
    with open(metrics_file, "r") as f:
        metrics = json.load(f)
    
    # Overall metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Macro F1", f"{metrics['macro_f1']:.4f}")
    
    with col2:
        st.metric("Weighted F1", f"{metrics['weighted_f1']:.4f}")
    
    with col3:
        st.metric("Train Samples", metrics['train_samples'])
    
    with col4:
        st.metric("Test Samples", metrics['test_samples'])
    
    # Detailed metrics
    detailed_file = Path("evaluation/detailed_metrics.json")
    if detailed_file.exists():
        with open(detailed_file, "r") as f:
            detailed = json.load(f)
        
        st.markdown("---")
        st.subheader("Per-Category Performance")
        
        per_cat = detailed['per_category']
        per_cat_df = pd.DataFrame(per_cat).T
        
        st.dataframe(per_cat_df, use_container_width=True)
        
        # Visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            if Path("evaluation/confusion_matrix.png").exists():
                st.image("evaluation/confusion_matrix.png", caption="Confusion Matrix")
        
        with col2:
            if Path("evaluation/per_class_f1.png").exists():
                st.image("evaluation/per_class_f1.png", caption="Per-Class F1 Scores")


def taxonomy_page():
    """Taxonomy configuration page."""
    st.header("Taxonomy Configuration")
    
    # Load taxonomy
    with open("configs/taxonomy.yaml", "r") as f:
        import yaml
        taxonomy = yaml.safe_load(f)
    
    st.markdown("### Categories")
    
    for i, category in enumerate(taxonomy['categories']):
        with st.expander(f"{category['name']} (Weight: {category['weight']})"):
            st.markdown(f"**Keywords:** {', '.join(category['keywords'])}")
            st.caption(f"{len(category['keywords'])} keywords")
    
    st.markdown("---")
    st.markdown("### Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.json(taxonomy.get('rule_config', {}))
    
    with col2:
        st.json(taxonomy.get('fusion_weights', {}))
    
    st.info("💡 To modify taxonomy, edit `configs/taxonomy.yaml` and retrain the model")


if __name__ == "__main__":
    main()
