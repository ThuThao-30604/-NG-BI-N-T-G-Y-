import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

# Page Configuration for Premium Aesthetic
st.set_page_config(
    page_title="Software Engineering - AI Collaboration Breakdown",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (Dark Glassmorphism UI)
st.markdown("""
<style>
    /* Global Background and Typography */
    .stApp {
        background-color: #0d1117;
        font-family: 'Outfit', 'Inter', -apple-system, sans-serif;
    }
    
    /* Tăng độ sáng và độ tương phản cho các thẻ văn bản trên nền tối (không ép div để tránh mất chữ trong selectbox/input) */
    .stApp, .stApp p, .stApp span, .stApp label, .stApp li {
        color: #f0f6fc;
    }
    
    /* Làm nổi bật nhãn của các widget (Slider, Selectbox, Radio, v.v.) */
    .stWidgetLabel, label[data-testid="stWidgetLabel"] p, .stWidgetLabel p {
        color: #ffffff !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
    }
    
    /* Text chú thích màu xám sáng dễ đọc */
    .sub-title {
        color: #c9d1d9 !important;
        font-size: 1.05rem;
        margin-bottom: 2rem;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }
    section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] span, section[data-testid="stSidebar"] label {
        color: #e6edf3 !important;
    }
    
    /* Premium Visual Cards */
    .visual-card {
        background: rgba(22, 27, 34, 0.7);
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 24px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15);
        backdrop-filter: blur(12px);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }
    .visual-card:hover {
        border-color: #58a6ff;
        transform: translateY(-2px);
        box-shadow: 0 6px 24px rgba(88, 166, 255, 0.1);
    }
    
    /* Text Gradients */
    .main-title {
        background: linear-gradient(135deg, #58a6ff 0%, #bc8cff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.3rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
    }
    .sub-title {
        color: #8b949e;
        font-size: 1.05rem;
        margin-bottom: 2rem;
    }
    
    /* Recommendation Zone Styling */
    .recommendation-box {
        padding: 20px;
        border-radius: 10px;
        margin-top: 15px;
        font-weight: 700;
        font-size: 1.1rem;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    }
    .rec-autonomous {
        background: rgba(46, 160, 67, 0.1);
        border: 2px solid #2ea043;
        color: #3fb950;
    }
    .rec-copilot {
        background: rgba(210, 153, 34, 0.1);
        border: 2px solid #d29922;
        color: #e3b341;
    }
    .rec-human {
        background: rgba(248, 81, 73, 0.1);
        border: 2px solid #f85149;
        color: #ff7b72;
    }
</style>
""", unsafe_allow_html=True)

# File Paths setup
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
desires_path = os.path.join(DATA_DIR, "domain_worker_desires.csv")
expert_path = os.path.join(DATA_DIR, "expert_rated_technological_capability.csv")

# Constants for Software Engineering Occupations
SE_OCCUPATIONS = ["Software Developers", "Computer Programmers"]

# Caching Data Pipeline (SE Only)
@st.cache_data
def load_and_process_data():
    if not (os.path.exists(desires_path) and os.path.exists(expert_path)):
        return None, "Error: Required CSV files are missing in workspace."
        
    df_desires = pd.read_csv(desires_path)
    df_expert = pd.read_csv(expert_path)
    
    # Filter strictly for Software Engineers/Developers
    df_desires_se = df_desires[df_desires['Occupation (O*NET-SOC Title)'].isin(SE_OCCUPATIONS)].copy()
    df_expert_se = df_expert[df_expert['Occupation (O*NET-SOC Title)'].isin(SE_OCCUPATIONS)].copy()
    
    if df_desires_se.empty or df_expert_se.empty:
        return None, "Error: No matching Software Engineering records found in datasets."
        
    # Aggregate Expert Technical Capability ratings by Task ID
    expert_agg = df_expert_se.groupby('Task ID').agg({
        'Automation Capacity Rating': 'mean',
        'Human Agency Scale Rating': 'mean'
    }).rename(columns={
        'Automation Capacity Rating': 'Expert_Capacity',
        'Human Agency Scale Rating': 'Expert_HAS'
    }).reset_index()
    
    # Merge datasets
    df_merged = pd.merge(df_desires_se, expert_agg, on='Task ID', how='inner')
    
    # Label Engineering: Collaboration Breakdown (Y)
    # 1. Adoption Resistance: AI is capable (C >= 4) but human resists (Desire <= 2 or HAS_W >= 4)
    # 2. Failure Prone: AI is weak (C <= 2) but human wants automation (Desire >= 4 or HAS_W <= 2)
    # 3. Agency Gap: Large gap between worker and expert agency expectations (|HAS_W - HAS_E| >= 2)
    df_merged['Adoption_Resistance'] = (df_merged['Expert_Capacity'] >= 4) & ((df_merged['Automation Desire Rating'] <= 2) | (df_merged['Human Agency Scale Rating'] >= 4))
    df_merged['Failure_Prone'] = (df_merged['Expert_Capacity'] <= 2) & ((df_merged['Automation Desire Rating'] >= 4) | (df_merged['Human Agency Scale Rating'] <= 2))
    df_merged['Agency_Mismatch'] = (df_merged['Human Agency Scale Rating'] - df_merged['Expert_HAS']).abs() >= 2
    
    df_merged['Collaboration_Breakdown'] = (
        df_merged['Adoption_Resistance'] | 
        df_merged['Failure_Prone'] | 
        df_merged['Agency_Mismatch']
    ).astype(int)
    
    return df_merged, None

df_se, error_msg = load_and_process_data()

# Check for loading errors
if error_msg:
    st.error(error_msg)
    st.stop()

# Caching ML Pipeline (SE Only)
@st.cache_resource
def train_se_models(data):
    features = [
        'Physical Action Requirement', 
        'Involved Uncertainty', 
        'Domain Expertise Requirement', 
        'Interpersonal Communication Requirement',
        'Expert_Capacity'
    ]
    target = 'Collaboration_Breakdown'
    
    X = data[features].dropna()
    y = data.loc[X.index, target]
    
    # Splitting data (Stratified)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Random Forest Classifier
    rf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42, class_weight='balanced')
    rf.fit(X_train, y_train)
    rf_auc = roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1])
    rf_report = classification_report(y_test, rf.predict(X_test), output_dict=True)
    
    # Logistic Regression Classifier
    lr = LogisticRegression(class_weight='balanced', random_state=42)
    lr.fit(X_train, y_train)
    lr_auc = roc_auc_score(y_test, lr.predict_proba(X_test)[:, 1])
    lr_report = classification_report(y_test, lr.predict(X_test), output_dict=True)
    
    return rf, lr, {
        'rf_auc': rf_auc, 'rf_report': rf_report,
        'lr_auc': lr_auc, 'lr_report': lr_report,
        'features': features,
        'X_train': X_train, 'y_train': y_train,
        'X_test': X_test, 'y_test': y_test
    }

rf_model, lr_model, ml_metrics = train_se_models(df_se)

# Save metrics to text file for documentation (runs on every reload)
try:
    with open(os.path.join(DATA_DIR, "se_metrics.txt"), "w") as f:
        f.write(f"RF_AUC: {ml_metrics['rf_auc']:.4f}\n")
        f.write(f"RF_Report: {ml_metrics['rf_report']}\n")
        f.write(f"LR_AUC: {ml_metrics['lr_auc']:.4f}\n")
        f.write(f"LR_Report: {ml_metrics['lr_report']}\n")
        f.write(f"RF_Feature_Importances: {list(rf_model.feature_importances_)}\n")
        f.write(f"Features: {ml_metrics['features']}\n")
except Exception as e:
    pass

# Matplotlib global theme setup for dark mode
plt.style.use('dark_background')
plt.rcParams.update({
    'figure.facecolor': '#0d1117',
    'axes.facecolor': '#161b22',
    'text.color': '#c9d1d9',
    'axes.labelcolor': '#8b949e',
    'xtick.color': '#8b949e',
    'ytick.color': '#8b949e',
    'grid.color': '#30363d'
})

# Sidebar Navigation (Focus on Visualizations and Recommendations)
st.sidebar.markdown("<h2 style='text-align: center; color: #58a6ff; font-weight: 800;'>SOFTWARE AGENT</h2>", unsafe_allow_html=True)
page = st.sidebar.radio("Chọn bảng trực quan hóa:", [
    "📈 Trực Quan Hóa Mô Hình & Đường Biên",
    "🎯 Công Cụ Tương Tác Khuyến Nghị"
])

st.sidebar.markdown("---")
st.sidebar.markdown(f"""
<div style='background-color: rgba(88, 166, 255, 0.03); padding: 15px; border-radius: 8px; border: 1px solid rgba(88, 166, 255, 0.1);'>
    <h4 style='margin-top:0; color:#58a6ff;'>Thông số dữ liệu</h4>
    <p style='font-size:0.85rem; margin-bottom:5px;'><b>Đối tượng:</b> Software Engineer</p>
    <p style='font-size:0.85rem; margin-bottom:5px;'><b>Tổng số mẫu:</b> {df_se.shape[0]}</p>
    <p style='font-size:0.85rem; margin-bottom:5px;'><b>Tỷ lệ đứt gãy:</b> {(df_se['Collaboration_Breakdown'].mean()*100):.1f}%</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown(f"""
<div style='background-color: rgba(163, 113, 247, 0.05); padding: 15px; border-radius: 8px; border: 1px solid rgba(163, 113, 247, 0.25); margin-top: 45px;'>
    <h4 style='margin-top:0; color:#d2a8ff; font-weight: 700;'>🎓 Thông tin sinh viên</h4>
    <p style='font-size:0.85rem; margin-bottom:5px; color: #e6edf3;'><b>Sinh viên:</b> Võ Thị Thu Thảo</p>
    <p style='font-size:0.85rem; margin-bottom:5px; color: #e6edf3;'><b>Chuyên ngành:</b> Khoa học dữ liệu trong kinh doanh</p>
    <p style='font-size:0.85rem; margin-bottom:5px; color: #e6edf3;'><b>Môn học:</b> Trực quan hóa dữ liệu</p>
</div>
""", unsafe_allow_html=True)

# ----------------- PAGE 1: VISUALIZATIONS & DECISION BOUNDARIES -----------------
if page == "📈 Trực Quan Hóa Mô Hình & Đường Biên":
    st.markdown("<div class='main-title'>Trực Quan Hóa Mô Hình & Đường Biên Đứt Gãy</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Định lượng ranh giới hợp tác hiệu quả giữa lập trình viên và AI Agent</div>", unsafe_allow_html=True)
    
    # 2x2 layout of model visualisations
    col1, col2 = st.columns(2)
    
    with col1:
        card1 = st.container(border=True)
        card1.markdown("### 📊 So sánh hiệu năng phân loại (Classification Metrics)")
        
        # Plot Precision, Recall, F1 metrics
        metrics_to_plot = ['precision', 'recall', 'f1-score']
        rf_metrics = [ml_metrics['rf_report']['1'][m] for m in metrics_to_plot]
        lr_metrics = [ml_metrics['lr_report']['1'][m] for m in metrics_to_plot]
        
        fig, ax = plt.subplots(figsize=(6, 4))
        x = np.arange(len(metrics_to_plot))
        width = 0.35
        
        ax.bar(x - width/2, rf_metrics, width, label='Random Forest', color='#58a6ff')
        ax.bar(x + width/2, lr_metrics, width, label='Logistic Regression', color='#bc8cff')
        
        ax.set_ylabel('Scores')
        ax.set_title('Model Comparison for Breakdown Class (Y=1)')
        ax.set_xticks(x)
        ax.set_xticklabels(['Precision', 'Recall', 'F1-Score'])
        ax.set_ylim(0, 1.1)
        ax.legend()
        card1.pyplot(fig)

        
    with col2:
        card2 = st.container(border=True)
        card2.markdown("### 🔍 Độ quan trọng của các thuộc tính vi mô (Feature Importance)")
        
        importances = rf_model.feature_importances_
        indices = np.argsort(importances)
        sorted_features = [ml_metrics['features'][i] for i in indices]
        sorted_importances = importances[indices]
        
        fig_feat, ax_feat = plt.subplots(figsize=(6, 4))
        colors = ['#2ea043' if 'Capacity' in f else '#58a6ff' for f in sorted_features]
        ax_feat.barh(sorted_features, sorted_importances, color=colors)
        ax_feat.set_xlabel('Gini Importance')
        ax_feat.set_title('Feature Importance (Random Forest)')
        card2.pyplot(fig_feat)

        
    col3, col4 = st.columns(2)
    
    with col3:
        card3 = st.container(border=True)
        card3.markdown("### 🗺️ Bản đồ Đường biên Quyết định (Decision Boundary Map)")
        card3.markdown("<p style='font-size:0.85rem; color:#8b949e;'>Vẽ ranh giới đứt gãy (Đỏ) dựa trên hai thuộc tính quan trọng nhất: Năng lực AI thực tế (Expert Capacity) và Yêu cầu chuyên môn nghiệp vụ (Domain Expertise).</p>", unsafe_allow_html=True)
        
        # Compute Decision Boundary on Expert Capacity vs Domain Expertise grid
        # Set other features to their medians
        median_phys = df_se['Physical Action Requirement'].median()
        median_unc = df_se['Involved Uncertainty'].median()
        median_int = df_se['Interpersonal Communication Requirement'].median()
        
        x_grid = np.linspace(0.8, 5.2, 100)
        y_grid = np.linspace(0.8, 5.2, 100)
        xx, yy = np.meshgrid(x_grid, y_grid)
        grid_data = pd.DataFrame({
            'Physical Action Requirement': [median_phys] * len(xx.ravel()),
            'Involved Uncertainty': [median_unc] * len(xx.ravel()),
            'Domain Expertise Requirement': yy.ravel(),
            'Interpersonal Communication Requirement': [median_int] * len(xx.ravel()),
            'Expert_Capacity': xx.ravel()
        })
        
        # Predict probability
        zz = rf_model.predict_proba(grid_data)[:, 1]
        zz = zz.reshape(xx.shape)
        
        # Text wrapping function for clean hover tooltips
        def wrap_html_text(text, width=50):
            if not isinstance(text, str):
                return ""
            words = text.split()
            lines = []
            current_line = []
            current_length = 0
            for word in words:
                if current_length + len(word) + 1 > width:
                    lines.append(" ".join(current_line))
                    current_line = [word]
                    current_length = len(word)
                else:
                    current_line.append(word)
                    current_length += len(word) + 1
            if current_line:
                lines.append(" ".join(current_line))
            return "<br>".join(lines)
            
        df_se_temp = df_se.copy()
        df_se_temp['Task_Wrapped'] = df_se_temp['Task'].apply(lambda x: wrap_html_text(x, 50))
        
        # Create Plotly figure
        fig_bound = go.Figure()
        
        # 1. Background Contour Plot
        fig_bound.add_trace(go.Contour(
            x=x_grid,
            y=y_grid,
            z=zz,
            colorscale='RdYlGn_r',
            line=dict(width=0.8, color='rgba(255, 255, 255, 0.25)'),
            showscale=True,
            colorbar=dict(
                title=dict(text='Breakdown Probability', side='right', font=dict(color='#8b949e', size=11)),
                thickness=15,
                len=0.9,
                tickfont=dict(color='#8b949e', size=10)
            ),
            hoverinfo='skip', # Disable hover on contour grid cells
            contours=dict(coloring='fill', showlines=True),
            opacity=0.85
        ))
        
        # 2. Scatter points for Cooperate (0)
        df_coop = df_se_temp[df_se_temp['Collaboration_Breakdown'] == 0]
        fig_bound.add_trace(go.Scatter(
            x=df_coop['Expert_Capacity'],
            y=df_coop['Domain Expertise Requirement'],
            mode='markers',
            name='Cooperate (0)',
            marker=dict(
                color='#56d364',
                size=10,
                line=dict(color='#ffffff', width=1.2)
            ),
            text=df_coop['Task_Wrapped'],
            hovertemplate='<b>Tác vụ:</b><br>%{text}<br><br><b>Năng lực AI:</b> %{x:.2f}<br><b>Chuyên môn:</b> %{y:.2f}<extra></extra>'
        ))
        
        # 3. Scatter points for Breakdown (1)
        df_break = df_se_temp[df_se_temp['Collaboration_Breakdown'] == 1]
        fig_bound.add_trace(go.Scatter(
            x=df_break['Expert_Capacity'],
            y=df_break['Domain Expertise Requirement'],
            mode='markers',
            name='Breakdown (1)',
            marker=dict(
                color='#f85149',
                size=10,
                line=dict(color='#ffffff', width=1.2)
            ),
            text=df_break['Task_Wrapped'],
            hovertemplate='<b>Tác vụ:</b><br>%{text}<br><br><b>Năng lực AI:</b> %{x:.2f}<br><b>Chuyên môn:</b> %{y:.2f}<extra></extra>'
        ))
        
        # Layout config for Premium Dark Mode theme
        fig_bound.update_layout(
            paper_bgcolor='#0d1117',
            plot_bgcolor='rgba(0,0,0,0)', # Transparent to show contour
            height=460, # Tăng chiều cao để lấp đầy khung dọc card container
            margin=dict(l=75, r=75, t=30, b=55), # Điều chỉnh margin để tối ưu hóa diện tích vẽ đồ thị
            xaxis=dict(
                title=dict(
                    text='Expert Capacity (Năng lực AI thực tế)',
                    font=dict(color='#8b949e', size=12)
                ),
                tickfont=dict(color='#8b949e', size=11),
                gridcolor='#30363d',
                zeroline=False,
                range=[0.8, 5.2],
                showline=True,
                linecolor='#8b949e',
                linewidth=2, # Make the border lines of the frame thicker
                mirror=True,
                ticks='outside',
                tickvals=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
                ticktext=['1', '1.5', '2', '2.5', '3', '3.5', '4', '4.5', '5']
            ),
            yaxis=dict(
                title=dict(
                    text='Domain Expertise Requirement (Chuyên môn nghiệp vụ)',
                    font=dict(color='#8b949e', size=12)
                ),
                tickfont=dict(color='#8b949e', size=11),
                gridcolor='#30363d',
                zeroline=False,
                range=[0.8, 5.2],
                showline=True,
                linecolor='#8b949e',
                linewidth=2, # Make the border lines of the frame thicker
                mirror=True,
                ticks='outside',
                tickvals=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
                ticktext=['1', '1.5', '2', '2.5', '3', '3.5', '4', '4.5', '5']
            ),
            legend=dict(
                font=dict(color='#c9d1d9', size=11),
                orientation='h',
                yanchor='bottom',
                y=1.02,
                xanchor='right',
                x=1,
                bgcolor='rgba(22, 27, 34, 0.7)',
                bordercolor='#30363d',
                borderwidth=1
            ),
            hoverlabel=dict(
                bgcolor='#161b22',
                bordercolor='#30363d',
                font=dict(color='#c9d1d9', size=11)
            )
        )
        
        card3.plotly_chart(fig_bound, use_container_width=True)

        
    with col4:
        card4 = st.container(border=True)
        card4.markdown("### 🛡️ Ma trận nhầm lẫn (Confusion Matrix Heatmap)")
        
        # Compute confusion matrix on test data
        X_test, y_test = ml_metrics['X_test'], ml_metrics['y_test']
        y_pred = rf_model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Cooperate (0)', 'Breakdown (1)'], yticklabels=['Cooperate (0)', 'Breakdown (1)'], ax=ax_cm, cbar=False)
        ax_cm.set_ylabel('Thực tế (Actual)')
        ax_cm.set_xlabel('Dự đoán (Predicted)')
        ax_cm.set_title('Confusion Matrix Heatmap (Random Forest)')
        card4.pyplot(fig_cm)


# ----------------- PAGE 2: INTERACTIVE RECOMMENDATION TOOL -----------------
else:
    st.markdown("<div class='main-title'>🎯 Công Cụ Khuyến Nghị AI Agent</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Điều chỉnh thuộc tính để tìm Điểm đứt gãy và nhận cấu trúc AI Agent tối ưu</div>", unsafe_allow_html=True)
    
    col_in, col_out = st.columns([1, 1])
    
    with col_in:
        card_in = st.container(border=True)
        card_in.markdown("### 🛠️ Thiết lập đặc tính Tác vụ Software Engineering")
        
        # User selection preset
        preset = card_in.selectbox("Chọn tác vụ mẫu (hoặc tự điều chỉnh phía dưới):", [
            "Tự định cấu hình (Manual)",
            "Tác vụ 1: Sinh code Boilerplate (CRUD/API)",
            "Tác vụ 2: Viết Unit Test tự động",
            "Tác vụ 3: Tối ưu thuật toán xử lý dữ liệu phức tạp",
            "Tác vụ 4: Hướng dẫn kỹ thuật (Mentoring Junior Dev)",
            "Tác vụ 5: Họp chốt yêu cầu nghiệp vụ với khách hàng"
        ])
        
        # Presets values
        if preset == "Tác vụ 1: Sinh code Boilerplate (CRUD/API)":
            p, u, e, i, c = 1, 1, 2, 1, 5
        elif preset == "Tác vụ 2: Viết Unit Test tự động":
            p, u, e, i, c = 1, 2, 2, 1, 4
        elif preset == "Tác vụ 3: Tối ưu thuật toán xử lý dữ liệu phức tạp":
            p, u, e, i, c = 1, 3, 4, 2, 4
        elif preset == "Tác vụ 4: Hướng dẫn kỹ thuật (Mentoring Junior Dev)":
            p, u, e, i, c = 1, 4, 4, 4, 2
        elif preset == "Tác vụ 5: Họp chốt yêu cầu nghiệp vụ với khách hàng":
            p, u, e, i, c = 1, 5, 3, 5, 1
        else:
            p, u, e, i, c = 1, 3, 3, 3, 3
            
        slider_phys = card_in.slider("Hành động vật lý (Physical Action Requirement):", 1, 5, p)
        slider_unc = card_in.slider("Độ bất định của logic (Involved Uncertainty):", 1, 5, u)
        slider_exp = card_in.slider("Chuyên môn kỹ thuật (Domain Expertise Requirement):", 1, 5, e)
        slider_int = card_in.slider("Yêu cầu tương tác (Interpersonal Communication):", 1, 5, i)
        slider_cap = card_in.slider("Năng lực AI thực tế (Expert AI Capacity):", 1, 5, c)
        
    with col_out:
        card_out = st.container(border=True)
        card_out.markdown("### 🔮 Dự báo trạng thái Hợp tác")
        
        # Prep DataFrame for model prediction
        input_data = pd.DataFrame([{
            'Physical Action Requirement': slider_phys,
            'Involved Uncertainty': slider_unc,
            'Domain Expertise Requirement': slider_exp,
            'Interpersonal Communication Requirement': slider_int,
            'Expert_Capacity': slider_cap
        }])
        
        prob = rf_model.predict_proba(input_data)[0][1]
        
        card_out.write(f"#### Xác suất xảy ra Đứt gãy Hợp tác: `{prob*100:.1f}%`")
        card_out.progress(float(prob))
        
        # Display recommended structural pattern
        if prob < 0.30:
            card_out.markdown("""
            <div class='recommendation-box rec-autonomous'>
                🟢 KHUYẾN NGHỊ: AUTONOMOUS AI AGENT
            </div>
            """, unsafe_allow_html=True)
            card_out.markdown("""
            *   **Mô hình thiết kế:** AI Agent tự trị hoàn toàn (HAS H1/H2).
            *   **Cơ chế vận hành:** Tự thực thi qua CLI hoặc Cron Job. Người chỉ kiểm duyệt thụ động.
            *   **Lớp Agent tiêu biểu:** Code linter (Ruff), Auto-test generator.
            """)
        elif prob <= 0.70:
            card_out.markdown("""
            <div class='recommendation-box rec-copilot'>
                🟡 KHUYẾN NGHỊ: INTERACTIVE CO-PILOT
            </div>
            """, unsafe_allow_html=True)
            card_out.markdown("""
            *   **Mô hình thiết kế:** Trợ lý AI tương tác trực tiếp (HAS H3/H4).
            *   **Cơ chế vận hành:** Cặp đôi lập trình (Pair Programming). AI Agent đề xuất giải pháp, con người dẫn dắt và điều hướng.
            *   **Lớp Agent tiêu biểu:** GitHub Copilot, Cursor Composer, Claude Engineer.
            """)
        else:
            card_out.markdown("""
            <div class='recommendation-box rec-human'>
                🔴 KHUYẾN NGHỊ: HUMAN-ONLY DESIGN
            </div>
            """, unsafe_allow_html=True)
            card_out.markdown("""
            *   **Mô hình thiết kế:** Giữ con người làm trung tâm (HAS H5). Hạn chế dùng Agent.
            *   **Cơ chế vận hành:** Con người quản lý và xử lý 100%. AI Agent không được phép tự đưa ra quyết định mà chỉ đóng vai trò tra cứu tri thức tĩnh.
            *   **Lớp Agent tiêu biểu:** Không áp dụng.
            """)

