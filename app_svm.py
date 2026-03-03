import streamlit as st
import joblib
import pandas as pd
import plotly.graph_objects as go

# ==========================================
# 1. 变量映射配置 (仅保留前 6 个分类变量)
# ==========================================
VAR_CONFIG = {
    "BMI": {
        "<18.5 (Code: 0)": 0,
        "18.5-23.9 (Code: 1)": 1,
        "≥24 (Code: 2)": 2
    },
    "Duration_of_anesthesia": {
        "≤70 min (Code: 0)": 0,
        r"\>70 min (Code: 1)": 1
    },
    "Age": {
        "<60 (Code: 0)": 0,
        "≥60 (Code: 1)": 1
    },
    "Endoscopic_technique": {
        "ESD (Code: 0)": 0,
        "EFTR (Code: 1)": 1
    },
    "Duration_of_operation": {
        "≤60 min (Code: 0)": 0,
        r"\>60 min (Code: 1)": 1
    },
    "Sex": {
        "Female (Code: 0)": 0,
        "Male (Code: 1)": 1
    }
}

# ==========================================
# 2. 页面配置与 UI 样式
# ==========================================
st.set_page_config(page_title="Hypothermia Prediction Tool", layout="wide")

st.markdown("""
<style>
    .block-container {padding-top: 2rem !important;}
    .main-header {
        text-align: center; color: #333; margin-bottom: 20px; 
        font-weight: 700; font-size: 28px;
    }
    .custom-label {
        font-size: 16px !important; font-weight: 600; 
        color: #444; margin-top: 15px; margin-bottom: 5px;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #f8f9fa; border: 1px solid #ddd; border-radius: 8px; padding: 15px;
    }
    div.stButton > button {
        background-color: #1f77b4; color: white; font-size: 18px; 
        height: 3em; border-radius: 8px; width: 100%; font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. 加载模型与标准化器
# ==========================================
@st.cache_resource
def load_model():
    try:
        model = joblib.load("svm_model_deploy.pkl")
        features = joblib.load("feature_names_svm.pkl")
        scaler = joblib.load("scaler_deploy.pkl")
        return model, features, scaler
    except Exception as e:
        st.error(f"加载文件失败: {e}")
        return None, [], None


model, feature_names, scaler = load_model()

# ==========================================
# 4. 界面逻辑
# ==========================================
st.markdown("<div class='main-header'>Inadvertent Intraoperative Hypothermia (IIH) Risk Prediction Based On SVM Model</div>",
            unsafe_allow_html=True)

user_input_values = {}

if not model or not scaler:
    st.error("⚠️ 未找到模型文件、特征文件或标准化器，请确认 3 个 .pkl 文件都在同一目录下。")
else:
    col_input, col_result = st.columns([2, 1], gap="large")

    # --- 左侧：输入控件 ---
    with col_input:
        with st.container(border=True):
            st.markdown("### Patient Parameters")
            cols = st.columns(2)

            # 动态生成表单 (正好 6 个变量，分成 2 列，每列 3 个)
            for idx, feature in enumerate(feature_names):
                current_col = cols[idx % 2]
                with current_col:
                    st.markdown(f"<div class='custom-label'>{feature.replace('_', ' ')}</div>", unsafe_allow_html=True)

                    if feature in VAR_CONFIG:
                        options_map = VAR_CONFIG[feature]
                        options_labels = list(options_map.keys())

                        selected_label = st.radio(
                            label=f"radio_{feature}",
                            options=options_labels,
                            key=feature,
                            label_visibility="collapsed",
                            horizontal=True
                        )
                        user_input_values[feature] = options_map[selected_label]

    # --- 右侧：预测结果 ---
    with col_result:
        st.markdown("<div style='height: 20px'></div>", unsafe_allow_html=True)

        with st.container(border=True):
            st.markdown("### Prediction Result")

            chart_ph = st.empty()
            res_ph = st.empty()

            if st.button("🚀 Calculate Risk"):
                try:
                    # 1. 构造输入数据
                    input_df = pd.DataFrame([user_input_values], columns=feature_names)

                    # 2. 标准化转换
                    input_scaled = scaler.transform(input_df)

                    # 3. 预测概率
                    pred_prob = model.predict_proba(input_scaled)[0][1]
                    risk_percent = pred_prob * 100

                    # 绘制仪表盘
                    fig = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=risk_percent,
                        number={'suffix': "%", 'font': {'size': 40, 'color': "#333"}},
                        gauge={
                            'axis': {'range': [0, 100]},
                            'bar': {'color': "#1f77b4" if risk_percent < 50 else "#d62728"},
                            'bgcolor': "white",
                            'steps': [{'range': [0, 100], 'color': '#f0f2f6'}],
                            'threshold': {
                                'line': {'color': "black", 'width': 3},
                                'thickness': 0.75,
                                'value': risk_percent
                            }
                        }
                    ))

                    fig.update_layout(
                        height=220,
                        margin=dict(l=20, r=20, t=60, b=10),
                        title={
                            'text': "Probability",
                            'y': 0.9,
                            'x': 0.5,
                            'xanchor': 'center',
                            'yanchor': 'top',
                            'font': {'size': 20}
                        }
                    )
                    chart_ph.plotly_chart(fig, use_container_width=True)

                    # 文字提示
                    if risk_percent < 30:
                        res_ph.success(f"**Low Risk**: The probability of IIH is {risk_percent:.1f}%")
                    elif risk_percent < 70:
                        res_ph.warning(f"**Medium Risk**: The probability of IIH is {risk_percent:.1f}%")
                    else:
                        res_ph.error(f"**High Risk**: The probability of IIH is {risk_percent:.1f}%")

                except Exception as e:
                    st.error(f"Prediction Error: {str(e)}")
            else:
                chart_ph.info("Click 'Calculate Risk' to see the result.")