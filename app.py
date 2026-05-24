import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, mean_squared_error, mean_absolute_error, r2_score

# ==========================================
# 1. PAGE SETUP & STYLING
# ==========================================
st.set_page_config(
    page_title="Intelligence ML Dashboard",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium dark-themed dashboard
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .stApp {
        background: linear-gradient(135deg, #0e1117 0%, #161a25 100%);
        color: #ffffff;
    }
    
    /* Header Gradient styling */
    .title-gradient {
        background: linear-gradient(90deg, #4f46e5 0%, #06b6d4 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 2.8rem;
        margin-bottom: 0.2rem;
    }
    .subtitle-text {
        color: #9ca3af;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    /* Premium Glassmorphic Cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 24px;
        backdrop-filter: blur(10px);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
        margin-bottom: 20px;
        transition: transform 0.2s, box-shadow 0.2s, border 0.2s;
    }
    .glass-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 40px 0 rgba(79, 70, 229, 0.15);
        border: 1px solid rgba(79, 70, 229, 0.2);
    }
    
    .card-title {
        font-size: 1.25rem;
        font-weight: 600;
        color: #06b6d4;
        margin-bottom: 12px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        padding-bottom: 8px;
    }
    
    /* Status indicators */
    .status-benign {
        background-color: rgba(16, 185, 129, 0.1);
        border: 1px solid rgba(16, 185, 129, 0.3);
        color: #10b981;
        padding: 12px 18px;
        border-radius: 8px;
        font-weight: 700;
        font-size: 1.2rem;
        display: inline-block;
    }
    .status-malignant {
        background-color: rgba(239, 68, 68, 0.1);
        border: 1px solid rgba(239, 68, 68, 0.3);
        color: #ef4444;
        padding: 12px 18px;
        border-radius: 8px;
        font-weight: 700;
        font-size: 1.2rem;
        display: inline-block;
    }
    
    /* Metric styling */
    .metric-container {
        display: flex;
        flex-direction: column;
        align-items: center;
        text-align: center;
        padding: 12px;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    .metric-container:last-child {
        border-right: none;
    }
    .metric-val {
        font-size: 2rem;
        font-weight: 700;
        color: #818cf8;
    }
    .metric-lbl {
        font-size: 0.8rem;
        color: #9ca3af;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 4px;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. HELPER FUNCTIONS & DATA LOADING
# ==========================================
@st.cache_resource
def load_models():
    clf = joblib.load('models/clf_pipeline.joblib')
    reg = joblib.load('models/reg_pipeline.joblib')
    return clf, reg

@st.cache_data
def load_datasets():
    clf_data = load_breast_cancer(as_frame=True)
    reg_data = load_diabetes(as_frame=True)
    return clf_data, reg_data

# Load models and data
try:
    clf_pipeline, reg_pipeline = load_models()
    clf_data, reg_data = load_datasets()
except Exception as e:
    st.error(f"Error loading models or datasets: {e}. Please ensure you ran 'train_and_generate.py' first.")
    st.stop()

# ==========================================
# 3. SIDEBAR NAVIGATION
# ==========================================
with st.sidebar:
    st.markdown("<h2 style='color:#06b6d4; font-weight:700;'>Navigation</h2>", unsafe_allow_html=True)
    page = st.radio(
        "Select Dashboard Page:",
        ["Analytics Dashboard", "Breast Cancer Classifier", "Diabetes Predictor"]
    )
    
    st.markdown("---")
    st.markdown("<h3 style='color:#818cf8;'>Model Status</h3>", unsafe_allow_html=True)
    st.success("Classifier: Loaded Successfully")
    st.success("Regressor: Loaded Successfully")
    
    st.markdown("---")
    st.markdown("<div style='font-size:0.8rem; color:#9ca3af;'>Developed with scikit-learn & Streamlit.</div>", unsafe_allow_html=True)

# ==========================================
# 4. PAGE 1: ANALYTICS DASHBOARD
# ==========================================
if page == "Analytics Dashboard":
    st.markdown("<div class='title-gradient'>Intelligence Machine Learning Dashboard</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle-text'>Model diagnostics, metrics evaluation, and model insights.</div>", unsafe_allow_html=True)
    
    tab1, tab2, tab3 = st.tabs(["📊 Diagnostic Visualizations", "📝 Insights Report", "📂 Dataset Explorations"])
    
    # --- Tab 1: Diagnostic Visualizations ---
    with tab1:
        st.markdown("### Model Diagnostics & Diagnostics Plots")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("<div class='glass-card'><div class='card-title'>Part 1: Classification Metrics</div>", unsafe_allow_html=True)
            
            # Predict and evaluate Classification
            df_clf = clf_data.frame
            np.random.seed(42)
            df_clf_demo = df_clf.copy()
            df_clf_demo['region'] = np.random.choice(['North', 'South', 'East', 'West'], size=len(df_clf_demo))
            X_clf = df_clf_demo[clf_data.feature_names.tolist() + ['region']]
            y_clf = df_clf_demo['target']
            
            # Get split to match notebook evaluation
            from sklearn.model_selection import train_test_split
            _, X_test_clf, _, y_test_clf = train_test_split(
                X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf
            )
            
            y_pred_clf = clf_pipeline.predict(X_test_clf)
            
            acc = accuracy_score(y_test_clf, y_pred_clf)
            prec = precision_score(y_test_clf, y_pred_clf)
            rec = recall_score(y_test_clf, y_pred_clf)
            f1 = f1_score(y_test_clf, y_pred_clf)
            
            # Metrics cards grid
            sub_col1, sub_col2, sub_col3, sub_col4 = st.columns(4)
            with sub_col1:
                st.markdown(f"<div class='metric-container'><div class='metric-val'>{acc:.1%}</div><div class='metric-lbl'>Accuracy</div></div>", unsafe_allow_html=True)
            with sub_col2:
                st.markdown(f"<div class='metric-container'><div class='metric-val'>{prec:.1%}</div><div class='metric-lbl'>Precision</div></div>", unsafe_allow_html=True)
            with sub_col3:
                st.markdown(f"<div class='metric-container'><div class='metric-val'>{rec:.1%}</div><div class='metric-lbl'>Recall</div></div>", unsafe_allow_html=True)
            with sub_col4:
                st.markdown(f"<div class='metric-container'><div class='metric-val'>{f1:.1%}</div><div class='metric-lbl'>F1-Score</div></div>", unsafe_allow_html=True)
            
            # Confusion Matrix Plot
            st.markdown("---")
            fig, ax = plt.subplots(figsize=(5, 4))
            fig.patch.set_facecolor('#161a25')
            ax.set_facecolor('#161a25')
            
            cm = confusion_matrix(y_test_clf, y_pred_clf)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                        xticklabels=clf_data.target_names, yticklabels=clf_data.target_names,
                        cbar=False, annot_kws={"size": 12, "weight": "bold"})
            ax.set_title('Confusion Matrix', color='#ffffff', pad=15)
            ax.set_xlabel('Predicted Label', color='#ffffff')
            ax.set_ylabel('True Label', color='#ffffff')
            ax.tick_params(colors='#ffffff')
            plt.tight_layout()
            st.pyplot(fig)
            st.markdown("</div>", unsafe_allow_html=True)
            
        with col2:
            st.markdown("<div class='glass-card'><div class='card-title'>Part 2: Regression Metrics</div>", unsafe_allow_html=True)
            
            # Predict and evaluate Regression
            df_reg = reg_data.frame
            X_reg = df_reg.drop(columns=['target'])
            y_reg = df_reg['target']
            
            _, X_test_reg, _, y_test_reg = train_test_split(
                X_reg, y_reg, test_size=0.2, random_state=42
            )
            
            y_pred_reg = reg_pipeline.predict(X_test_reg)
            
            rmse = np.sqrt(mean_squared_error(y_test_reg, y_pred_reg))
            mae = mean_absolute_error(y_test_reg, y_pred_reg)
            r2 = r2_score(y_test_reg, y_pred_reg)
            
            sub_col1, sub_col2, sub_col3 = st.columns(3)
            with sub_col1:
                st.markdown(f"<div class='metric-container'><div class='metric-val'>{rmse:.2f}</div><div class='metric-lbl'>RMSE</div></div>", unsafe_allow_html=True)
            with sub_col2:
                st.markdown(f"<div class='metric-container'><div class='metric-val'>{mae:.2f}</div><div class='metric-lbl'>MAE</div></div>", unsafe_allow_html=True)
            with sub_col3:
                st.markdown(f"<div class='metric-container'><div class='metric-val'>{r2:.3f}</div><div class='metric-lbl'>R² Score</div></div>", unsafe_allow_html=True)
            
            # Residuals Plot
            st.markdown("---")
            fig, ax = plt.subplots(figsize=(6, 4))
            fig.patch.set_facecolor('#161a25')
            ax.set_facecolor('#161a25')
            
            residuals = y_test_reg - y_pred_reg
            ax.scatter(y_pred_reg, residuals, alpha=0.6, color='#a78bfa', edgecolor='#161a25', s=40)
            ax.axhline(y=0, color='#f87171', linestyle='--', linewidth=1.5)
            ax.set_title('Residuals Plot', color='#ffffff', pad=15)
            ax.set_xlabel('Predicted Progression Values', color='#ffffff')
            ax.set_ylabel('Residuals', color='#ffffff')
            ax.tick_params(colors='#ffffff')
            ax.grid(True, color='#2d3748', linestyle=':', alpha=0.5)
            plt.tight_layout()
            st.pyplot(fig)
            st.markdown("</div>", unsafe_allow_html=True)

        # Feature Importance Row
        st.markdown("### Feature Importance Weights")
        col3, col4 = st.columns(2)
        
        with col3:
            st.markdown("<div class='glass-card'><div class='card-title'>Breast Cancer Features (Logistic Regression)</div>", unsafe_allow_html=True)
            numeric_features = clf_data.feature_names.tolist()
            ohe_cols = clf_pipeline.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(['region'])
            all_clf_features = numeric_features + list(ohe_cols)
            clf_coefs = clf_pipeline.named_steps['classifier'].coef_[0]
            
            df_coef = pd.DataFrame({'Feature': all_clf_features, 'Coefficient': clf_coefs})
            df_coef['Abs_Coef'] = df_coef['Coefficient'].abs()
            df_coef = df_coef.sort_values(by='Abs_Coef', ascending=False).reset_index(drop=True).head(10)
            
            fig, ax = plt.subplots(figsize=(6, 4.5))
            fig.patch.set_facecolor('#161a25')
            ax.set_facecolor('#161a25')
            sns.barplot(x='Coefficient', y='Feature', data=df_coef, palette='vlag', ax=ax)
            ax.set_title('Top 10 Coefficients (Negative -> Malignant, Positive -> Benign)', color='#ffffff', pad=15)
            ax.tick_params(colors='#ffffff')
            ax.set_xlabel('Coefficient Value', color='#ffffff')
            ax.set_ylabel('', color='#ffffff')
            ax.grid(True, color='#2d3748', linestyle=':', alpha=0.5)
            plt.tight_layout()
            st.pyplot(fig)
            st.markdown("</div>", unsafe_allow_html=True)
            
        with col4:
            st.markdown("<div class='glass-card'><div class='card-title'>Diabetes Features (Linear Regression)</div>", unsafe_allow_html=True)
            reg_features = X_reg.columns.tolist()
            reg_coefs = reg_pipeline.named_steps['regressor'].coef_
            
            df_reg_coef = pd.DataFrame({'Feature': reg_features, 'Coefficient': reg_coefs})
            df_reg_coef['Abs_Coef'] = df_reg_coef['Coefficient'].abs()
            df_reg_coef = df_reg_coef.sort_values(by='Abs_Coef', ascending=False).reset_index(drop=True)
            
            fig, ax = plt.subplots(figsize=(6, 4.5))
            fig.patch.set_facecolor('#161a25')
            ax.set_facecolor('#161a25')
            sns.barplot(x='Coefficient', y='Feature', data=df_reg_coef, palette='coolwarm', ax=ax)
            ax.set_title('Linear Regression Coefficients', color='#ffffff', pad=15)
            ax.tick_params(colors='#ffffff')
            ax.set_xlabel('Coefficient Value', color='#ffffff')
            ax.set_ylabel('', color='#ffffff')
            ax.grid(True, color='#2d3748', linestyle=':', alpha=0.5)
            plt.tight_layout()
            st.pyplot(fig)
            st.markdown("</div>", unsafe_allow_html=True)

    # --- Tab 2: Insights Report ---
    with tab2:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("## Analytical Insights & Technical Summary Report")
        st.markdown("""
        ### Executive Summary
        This dashboard presents baseline machine learning pipeline models utilizing scikit-learn classifiers and regressors. We implemented strict feature pipeline design systems to perform imputation, scaling, and categorical encoding without risk of data leakage.

        ### 1. Binary Classification: Breast Cancer Detection
        * **Performance Analysis**: The baseline `LogisticRegression` model with standardized scaling achieved a holdout set accuracy of **97.37%** (Precision: 95.95%, Recall: 100%, F1-Score: 97.93%). A recall of 100% is exceptionally desirable in medical triage since it ensures there are zero false negatives (malignant cases missed by the model).
        * **Predictive Drivers**: Feature coefficient magnitude analysis identifies standard error metrics and worst extreme metrics as major predictors. Specifically:
          - **worst area**, **worst texture**, and **worst radius** exhibit negative coefficients. This indicates that larger extreme values heavily push the odds ratio toward the **Malignant** class.
          - Conversely, **worst smoothness** and positive scaling metrics shift predictions towards **Benign**.
          - The synthetic **region** variable shows near-zero coefficient magnitudes, verifying that the regularization handles uninformative categorical indicators efficiently.

        ### 2. Continuous Regression: Diabetes Progression Prediction
        * **Performance Analysis**: The Ordinary Least Squares (OLS) baseline `LinearRegression` model achieves an $R^2$ of **0.4727**. This indicates that approximately 47.3% of the variance in diabetes progression one year after baseline can be explained by linear relationships with the 10 features.
        * **Predictive Drivers**: 
          - **body mass index (bmi)** and **s5 (blood serum measure)** represent the strongest positive contributors to disease progression. An increase of one standard deviation in BMI leads to a significant increase in the predicted progression metric.
          - **s1** and **sex** act as negative coefficients in the linear model.
        * **Diagnostic Residual Check**: The residuals plot displays a largely random, uniform scatter centered around $y=0$. This indicates homoscedasticity and that OLS linear assumptions are not severely violated. However, the presence of substantial scatter highlights the need to explore non-linear relationships (e.g., Random Forests, Gradient Boosting) to capture remaining variance.

        ### 3. Pipeline Architecture Discussion
        By utilizing scikit-learn's `ColumnTransformer` and `Pipeline` abstractions, we ensure that scaling parameters (mean, standard deviation) and categorical mappings (one-hot keys) are fit strictly on training splits. These fitted state parameters are then seamlessly applied during online inference, preventing features from carrying data leakage or causing compile-time format mismatches.
        """)
        st.markdown("</div>", unsafe_allow_html=True)

    # --- Tab 3: Dataset Explorations ---
    with tab3:
        st.markdown("### Interactive Dataset Explorations")
        col_exp1, col_exp2 = st.columns(2)
        
        with col_exp1:
            st.markdown("<div class='glass-card'><div class='card-title'>Breast Cancer Dataset (Sample)</div>", unsafe_allow_html=True)
            st.write(clf_data.frame.head(20))
            st.markdown("</div>", unsafe_allow_html=True)
            
        with col_exp2:
            st.markdown("<div class='glass-card'><div class='card-title'>Diabetes Dataset (Sample)</div>", unsafe_allow_html=True)
            st.write(reg_data.frame.head(20))
            st.markdown("</div>", unsafe_allow_html=True)

# ==========================================
# 5. PAGE 2: BREAST CANCER CLASSIFIER
# ==========================================
elif page == "Breast Cancer Classifier":
    st.markdown("<div class='title-gradient'>Breast Cancer Detector</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle-text'>Input clinical measurements to run real-time classification.</div>", unsafe_allow_html=True)
    
    # Load dataset features to get statistics
    df_clf = clf_data.frame
    
    # Set preset profiles
    st.markdown("<h4 style='color:#818cf8;'>1. Select Patient Profile Preset</h4>", unsafe_allow_html=True)
    preset = st.radio(
        "Choose a template configuration or customize features below:",
        ["Malignant Patient Profile (Preset)", "Benign Patient Profile (Preset)", "Custom Patient Input"],
        horizontal=True
    )
    
    # Define default presets based on actual class means
    malignant_means = df_clf[df_clf['target'] == 0].mean(numeric_only=True)
    benign_means = df_clf[df_clf['target'] == 1].mean(numeric_only=True)
    
    input_values = {}
    
    st.markdown("---")
    st.markdown("<h4 style='color:#818cf8;'>2. Adjust Patient Measurements</h4>", unsafe_allow_html=True)
    
    # Group inputs into columns and expanders to prevent UI clutter
    exp_mean = st.expander("🩺 Group A: Mean Cell Attributes", expanded=True)
    exp_se = st.expander("📐 Group B: Standard Error Attributes", expanded=False)
    exp_worst = st.expander("🔬 Group C: Worst / Extreme Attributes", expanded=False)
    
    # Categorical variable selector
    with exp_mean:
        cat_col1, cat_col2 = st.columns(2)
        with cat_col1:
            region_input = st.selectbox("Patient Care Region", ["North", "South", "East", "West"], index=0)
            
    # Iterate through features and assign values based on selected preset
    for feature in clf_data.feature_names:
        # Determine baseline value based on preset
        if preset == "Malignant Patient Profile (Preset)":
            val = float(malignant_means[feature])
        elif preset == "Benign Patient Profile (Preset)":
            val = float(benign_means[feature])
        else:
            val = float(df_clf[feature].mean(numeric_only=True))
            
        # Determine bounds
        f_min = float(df_clf[feature].min())
        f_max = float(df_clf[feature].max())
        
        # Decide which expander the feature belongs to
        if "error" in feature:
            parent_expander = exp_se
        elif "worst" in feature:
            parent_expander = exp_worst
        else:
            parent_expander = exp_mean
            
        with parent_expander:
            # We display 2 inputs per row in the expanders
            input_values[feature] = st.slider(
                label=feature.replace("_", " ").title(),
                min_value=f_min,
                max_value=f_max,
                value=val,
                step=(f_max - f_min) / 100.0
            )
            
    # ==========================================
    # Run Classification Prediction
    # ==========================================
    # Prepare input DataFrame matching column names
    input_df = pd.DataFrame([input_values])
    input_df['region'] = region_input
    
    # Predict
    pred_class = clf_pipeline.predict(input_df)[0]
    pred_prob = clf_pipeline.predict_proba(input_df)[0]
    
    # Render Prediction result card
    st.markdown("---")
    st.markdown("### Diagnosis Result")
    
    pred_label = "Benign" if pred_class == 1 else "Malignant"
    prob_percentage = pred_prob[pred_class]
    
    col_res1, col_res2 = st.columns([2, 3])
    
    with col_res1:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        if pred_class == 1:
            st.markdown("<span class='status-benign'>🟢 BENIGN PROFILE DETECTED</span>", unsafe_allow_html=True)
            st.markdown(f"<p style='margin-top:15px;'>The model predicts a benign status with <strong>{prob_percentage:.2%}</strong> confidence.</p>", unsafe_allow_html=True)
        else:
            st.markdown("<span class='status-malignant'>🔴 MALIGNANT PROFILE DETECTED</span>", unsafe_allow_html=True)
            st.markdown(f"<p style='margin-top:15px;'>The model predicts a malignant status with <strong>{prob_percentage:.2%}</strong> confidence.</p>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col_res2:
        st.markdown("<div class='glass-card'><div class='card-title'>Confidence Metrics</div>", unsafe_allow_html=True)
        # Display progress bars
        st.write("Probability Benign:")
        st.progress(float(pred_prob[1]))
        st.write("Probability Malignant:")
        st.progress(float(pred_prob[0]))
        st.markdown("</div>", unsafe_allow_html=True)

# ==========================================
# 6. PAGE 3: DIABETES PREDICTOR
# ==========================================
elif page == "Diabetes Predictor":
    st.markdown("<div class='title-gradient'>Diabetes progression Predictor</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle-text'>Input standardized patient metrics to predict quantitative progression.</div>", unsafe_allow_html=True)
    
    df_reg = reg_data.frame
    X_reg = df_reg.drop(columns=['target'])
    
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("⚠️ **Note on inputs**: The scikit-learn diabetes features are already mean-centered and standardized. Sliders below show the standardized bounds. A value of **0.00** represents the average patient measurement in the cohort.")
    st.markdown("</div>", unsafe_allow_html=True)
    
    # Group inputs into a 2-column grid
    col_input1, col_input2 = st.columns(2)
    reg_inputs = {}
    
    # Custom display labels
    feature_labels = {
        'age': 'Age (Standardized)',
        'sex': 'Gender (Standardized)',
        'bmi': 'Body Mass Index (BMI)',
        'bp': 'Average Blood Pressure (BP)',
        's1': 's1 - Total Serum Cholesterol',
        's2': 's2 - Low-density Lipoproteins (LDL)',
        's3': 's3 - High-density Lipoproteins (HDL)',
        's4': 's4 - Total Cholesterol / HDL Ratio',
        's5': 's5 - Log of Serum Triglycerides level',
        's6': 's6 - Blood Sugar Level'
    }
    
    for idx, feature in enumerate(X_reg.columns):
        f_min = float(X_reg[feature].min())
        f_max = float(X_reg[feature].max())
        f_mean = float(X_reg[feature].mean())
        
        # Decide column placement
        target_column = col_input1 if idx % 2 == 0 else col_input2
        
        with target_column:
            if feature == 'sex':
                # Convert male/female mapping
                gender_select = st.radio("Gender Profile", ["Average Profile", "Female cohort Group (-0.044)", "Male cohort Group (+0.051)"], index=0)
                if gender_select == "Average Profile":
                    reg_inputs[feature] = 0.0
                elif "Female" in gender_select:
                    reg_inputs[feature] = -0.044642
                else:
                    reg_inputs[feature] = 0.050680
            else:
                reg_inputs[feature] = st.slider(
                    label=feature_labels.get(feature, feature),
                    min_value=f_min,
                    max_value=f_max,
                    value=0.00, # Start at cohort average
                    step=(f_max - f_min) / 100.0,
                    help=f"Mean: {f_mean:.4f}, Min: {f_min:.4f}, Max: {f_max:.4f}"
                )
                
    # ==========================================
    # Run Regression Prediction
    # ==========================================
    input_df = pd.DataFrame([reg_inputs])
    pred_val = reg_pipeline.predict(input_df)[0]
    
    st.markdown("---")
    st.markdown("### Prediction Result")
    
    col_out1, col_out2 = st.columns([2, 3])
    
    with col_out1:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("#### Disease Progression score")
        st.markdown(f"<div style='font-size:3rem; font-weight:700; color:#818cf8; margin: 10px 0;'>{pred_val:.1f}</div>", unsafe_allow_html=True)
        st.markdown("<p style='color:#9ca3af;'>Predicted index of disease progression one year post-baseline (Ranges 25 to 346).</p>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col_out2:
        st.markdown("<div class='glass-card'><div class='card-title'>Relative Cohort Standing</div>", unsafe_allow_html=True)
        cohort_mean = float(df_reg['target'].mean())
        diff_pct = ((pred_val - cohort_mean) / cohort_mean)
        
        # Display comparison text
        st.write(f"Cohort Mean Progression Score: **{cohort_mean:.1f}**")
        if pred_val > cohort_mean:
            st.markdown(f"<p style='color:#ef4444;'>⚠️ Patient is predicted to have progression <strong>{diff_pct:.1%} higher</strong> than the cohort average.</p>", unsafe_allow_html=True)
        else:
            st.markdown(f"<p style='color:#10b981;'>✓ Patient is predicted to have progression <strong>{-diff_pct:.1%} lower</strong> than the cohort average.</p>", unsafe_allow_html=True)
            
        # Draw relative bar indicator
        progress_val = max(0.0, min(1.0, (pred_val - 25.0) / (346.0 - 25.0)))
        st.write("Progress Indicator (Percent of Max Cohort Severity):")
        st.progress(progress_val)
        st.markdown("</div>", unsafe_allow_html=True)
