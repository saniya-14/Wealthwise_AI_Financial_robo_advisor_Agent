import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from datetime import datetime, timedelta

# ==========================================
# 1. CONFIGURATION & STYLING
# ==========================================
st.set_page_config(
    page_title="WealthWise - AI Financial Robo-Advisor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 12px;
        font-weight: bold;
    }
    .question-card {
        background-color: white;
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin-bottom: 15px;
    }
    .recommendation-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 25px;
        border-radius: 15px;
        margin-bottom: 20px;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .reasoning-box {
        background-color: #e8f4f8;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #667eea;
        margin: 10px 0;
    }
    .sip-card {
        background-color: #fff3cd;
        padding: 20px;
        border-radius: 10px;
        border-left: 4px solid #ffc107;
    }
    .mutual-fund-card {
        background-color: #d4edda;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #28a745;
        margin: 5px 0;
    }
    h1, h2, h3 {
        color: #2c3e50;
    }
    .highlight {
        background-color: #fff3cd;
        padding: 2px 8px;
        border-radius: 4px;
    }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# 2. DATA LOADING & PROCESSING
# ==========================================
@st.cache_data
def load_nifty50_data():
    """
    Load NIFTY 50 data from Kaggle dataset
    Download from: https://www.kaggle.com/datasets/rohanrao/nifty-50-stock-market-data
    """
    try:
        # Try loading specific stock data (you can change this to any NIFTY 50 stock)
        df = pd.read_csv('RELIANCE.csv')
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date')
        return df
    except FileNotFoundError:
        # Generate synthetic data if file not found
        st.warning("⚠️ NIFTY 50 dataset not found. Using synthetic data for demonstration.")
        np.random.seed(42)
        dates = pd.date_range(start='2018-01-01', periods=1500, freq='D')
        returns = np.random.normal(loc=0.0004, scale=0.015, size=1500)
        price = 100 * (1 + returns).cumprod()
        
        df = pd.DataFrame({
            'Date': dates,
            'Close': price,
            'Open': price * (1 + np.random.normal(0, 0.01, 1500)),
            'High': price * (1 + np.random.uniform(0, 0.02, 1500)),
            'Low': price * (1 - np.random.uniform(0, 0.02, 1500)),
            'Volume': np.random.randint(1000000, 10000000, size=1500)
        })
        return df

def calculate_technical_indicators(df):
    """Calculate RSI, MACD, SMA for market analysis"""
    # Simple Moving Averages
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    df['SMA_200'] = df['Close'].rolling(window=200).mean()
    
    # RSI
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # MACD
    exp1 = df['Close'].ewm(span=12, adjust=False).mean()
    exp2 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp1 - exp2
    df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
    
    # Bollinger Bands
    df['BB_Middle'] = df['Close'].rolling(window=20).mean()
    df['BB_Std'] = df['Close'].rolling(window=20).std()
    df['BB_Upper'] = df['BB_Middle'] + (df['BB_Std'] * 2)
    df['BB_Lower'] = df['BB_Middle'] - (df['BB_Std'] * 2)
    
    return df

def train_market_prediction_model(df):
    """Train ML model to predict market direction"""
    
    # Copy to avoid SettingWithCopyWarning
    df_model = df.dropna().copy()

    # Target: price goes up in next 5 days
    df_model.loc[:, 'Future_Close'] = df_model['Close'].shift(-5)
    df_model.loc[:, 'Target'] = (df_model['Future_Close'] > df_model['Close']).astype(int)

    # Drop NaN created by shift
    df_model = df_model.dropna()

    features = ['RSI', 'MACD', 'Signal_Line', 'SMA_20', 'SMA_50', 'BB_Upper', 'BB_Lower']
    
    X = df_model[features]
    y = df_model['Target']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42
    )

    model.fit(X_train, y_train)

    accuracy = accuracy_score(y_test, model.predict(X_test))

    return model, accuracy
# ==========================================
# 3. RISK PROFILING ENGINE
# ==========================================
def calculate_risk_score(answers):
    """Calculate user's risk score based on questionnaire"""
    score = 0
    max_score = 100
    
    # Age factor (0-20 points)
    age = answers['age']
    if age < 25:
        score += 20
    elif age < 30:
        score += 15
    elif age < 35:
        score += 10
    else:
        score += 5
    
    # Income factor (0-20 points)
    income = answers['monthly_income']
    if income < 25000:
        score += 5
    elif income < 50000:
        score += 10
    elif income < 100000:
        score += 15
    else:
        score += 20
    
    # Investment knowledge (0-20 points)
    knowledge_scores = {
        "Beginner": 5,
        "Intermediate": 12,
        "Advanced": 20
    }
    score += knowledge_scores.get(answers['investment_knowledge'], 5)
    
    # Risk tolerance (0-20 points)
    tolerance_scores = {
        "Very Conservative": 3,
        "Conservative": 7,
        "Moderate": 12,
        "Aggressive": 17,
        "Very Aggressive": 20
    }
    score += tolerance_scores.get(answers['risk_tolerance'], 7)
    
    # Investment horizon (0-20 points)
    horizon_scores = {
        "Short-term (< 1 year)": 5,
        "Medium-term (1-3 years)": 10,
        "Long-term (3-5 years)": 15,
        "Very Long-term (5+ years)": 20
    }
    score += horizon_scores.get(answers['investment_horizon'], 10)
    
    return score

def get_risk_profile(score):
    """Get risk profile category"""
    if score <= 30:
        return "Conservative", "Your primary goal is capital preservation with minimal risk."
    elif score <= 50:
        return "Moderately Conservative", "You want steady growth with some protection against losses."
    elif score <= 70:
        return "Moderate", "You're comfortable with balanced risk and reward."
    elif score <= 85:
        return "Growth", "You seek higher returns and can tolerate market volatility."
    else:
        return "Aggressive", "You want maximum growth and can handle significant market swings."

# ==========================================
# 4. INVESTMENT RECOMMENDATION ENGINE
# ==========================================
def generate_investment_allocation(risk_profile, market_signal, investment_amount):
    """Generate personalized investment allocation"""
    profile, _ = risk_profile
    
    allocations = {
        "Conservative": {
            "Equity (Stocks)": 20,
            "Debt (Bonds/FD)": 50,
            "Gold": 10,
            "Savings Account": 20
        },
        "Moderately Conservative": {
            "Equity (Stocks)": 35,
            "Debt (Bonds/FD)": 40,
            "Gold": 10,
            "Savings Account": 15
        },
        "Moderate": {
            "Equity (Stocks)": 50,
            "Debt (Bonds/FD)": 30,
            "Gold": 10,
            "Savings Account": 10
        },
        "Growth": {
            "Equity (Stocks)": 65,
            "Debt (Bonds/FD)": 20,
            "Gold": 10,
            "Savings Account": 5
        },
        "Aggressive": {
            "Equity (Stocks)": 80,
            "Debt (Bonds/FD)": 10,
            "Gold": 5,
            "Savings Account": 5
        }
    }
    
    allocation = allocations.get(profile, allocations["Moderate"])
    
    # Adjust based on market signal
    if market_signal == "Bullish":
        allocation["Equity (Stocks)"] += 5
        allocation["Savings Account"] -= 5
    elif market_signal == "Bearish":
        allocation["Equity (Stocks)"] -= 5
        allocation["Debt (Bonds/FD)"] += 5
    
    return allocation

def generate_recommendation_reasons(risk_profile, allocation, answers, market_data):
    """Generate detailed reasoning for recommendations"""
    profile, description = risk_profile
    reasons = []
    
    # Age-based reasoning
    if answers['age'] < 25:
        reasons.append(f"🎂 **Youth Advantage**: At {answers['age']} years, you have time on your side. Long investment horizons allow you to recover from market downturns and benefit from compound growth.")
    elif answers['age'] < 35:
        reasons.append(f"💪 **Prime Earning Years**: At {answers['age']} years, you're likely in your peak earning phase. This is the ideal time to maximize investments before family responsibilities increase.")
    
    # Income-based reasoning
    monthly_savings = answers.get('monthly_sip', 0)
    if monthly_savings > 0:
        reasons.append(f"💰 **SIP Discipline**: Committing ₹{monthly_savings:,}/month to SIP builds financial discipline and rupee-cost averaging benefits.")
    
    # Risk profile reasoning
    risk_reasons = {
        "Conservative": "Your conservative profile prioritizes capital safety. The allocation includes 50% in debt instruments like Fixed Deposits and Bonds which provide stable returns.",
        "Moderately Conservative": "Your profile balances safety and growth. The 35% equity allocation provides growth potential while 40% debt allocation ensures stability.",
        "Moderate": "Your moderate profile seeks balanced growth. 50% equity allocation offers growth potential while 30% debt allocation provides stability.",
        "Growth": "Your growth profile accepts volatility for higher returns. 65% equity allocation maximizes growth potential aligned with your long-term horizon.",
        "Aggressive": "Your aggressive profile seeks maximum returns. 80% equity allocation captures maximum market growth potential."
    }
    reasons.append(risk_reasons.get(profile, ""))
    
    # Market condition reasoning
    latest_rsi = market_data['RSI'].iloc[-1] if 'RSI' in market_data.columns else 50
    if latest_rsi > 70:
        reasons.append("📊 **Market Alert**: Current RSI indicates overbought conditions. Consider staggered investment to reduce timing risk.")
    elif latest_rsi < 30:
        reasons.append("📊 **Market Opportunity**: Current RSI indicates oversold conditions. This may be a good time to increase equity exposure.")
    
    # Goal-based reasoning
    if answers['primary_goal'] == "Wealth Creation":
        reasons.append("🎯 **Goal Alignment**: Your wealth creation goal aligns perfectly with equity-heavy allocation for long-term compounding.")
    elif answers['primary_goal'] == "Retirement Planning":
        reasons.append("🎯 **Retirement Focus**: Starting early for retirement maximizes the power of compound interest over your investment horizon.")
    elif answers['primary_goal'] == "Emergency Fund":
        reasons.append("🎯 **Safety First**: Maintaining 15-20% in savings ensures liquidity for emergencies while other investments grow.")
    
    return reasons

# ==========================================
# 5. SIP & MUTUAL FUND PLANNER
# ==========================================
def calculate_sip_returns(monthly_investment, annual_return, years, inflation_rate=6):
    """Calculate SIP returns with inflation adjustment"""
    monthly_rate = annual_return / 12 / 100
    months = years * 12
    
    # Future Value Formula
    future_value = monthly_investment * ((1 + monthly_rate)**months - 1) / monthly_rate * (1 + monthly_rate)
    
    # Inflation-adjusted value
    real_rate = (1 + annual_return/100) / (1 + inflation_rate/100) - 1
    real_value = monthly_investment * ((1 + real_rate)**months - 1) / real_rate * (1 + real_rate) if real_rate > 0 else monthly_investment * months
    
    total_invested = monthly_investment * months
    wealth_gained = future_value - total_invested
    
    return {
        "monthly_investment": monthly_investment,
        "total_invested": total_invested,
        "future_value": future_value,
        "wealth_gained": wealth_gained,
        "real_value": real_value
    }

def get_mutual_fund_recommendations(risk_profile, investment_horizon):
    """Get personalized mutual fund recommendations for Indian market"""
    profile, _ = risk_profile
    
    funds = {
        "Conservative": [
            {"name": "SBI Bluechip Fund", "type": "Large Cap", "risk": "Low", "expense_ratio": "0.65%", "min_sip": "500"},
            {"name": "HDFC Corporate Bond Fund", "type": "Debt", "risk": "Very Low", "expense_ratio": "0.45%", "min_sip": "500"},
            {"name": "Kotak Savings Fund", "type": "Money Market", "risk": "Very Low", "expense_ratio": "0.35%", "min_sip": "1000"}
        ],
        "Moderately Conservative": [
            {"name": "Mirae Asset Large Cap Fund", "type": "Large Cap", "risk": "Moderate", "expense_ratio": "0.55%", "min_sip": "500"},
            {"name": "ICICI Prudential Bond Fund", "type": "Debt", "risk": "Low", "expense_ratio": "0.50%", "min_sip": "500"},
            {"name": "SBI Gold Fund", "type": "Gold", "risk": "Moderate", "expense_ratio": "0.60%", "min_sip": "500"}
        ],
        "Moderate": [
            {"name": "Axis Bluechip Fund", "type": "Large Cap", "risk": "Moderate", "expense_ratio": "0.65%", "min_sip": "500"},
            {"name": "DSP Midcap Fund", "type": "Mid Cap", "risk": "High", "expense_ratio": "0.80%", "min_sip": "500"},
            {"name": "Kotak Dynamic Bond Fund", "type": "Debt", "risk": "Low", "expense_ratio": "0.55%", "min_sip": "500"}
        ],
        "Growth": [
            {"name": "Nippon India Growth Fund", "type": "Mid/Small Cap", "risk": "Very High", "expense_ratio": "0.85%", "min_sip": "1000"},
            {"name": "SBI Small Cap Fund", "type": "Small Cap", "risk": "Very High", "expense_ratio": "0.90%", "min_sip": "500"},
            {"name": "ICICI Prudential All Seasons Bond Fund", "type": "Debt", "risk": "Low", "expense_ratio": "0.50%", "min_sip": "500"}
        ],
        "Aggressive": [
            {"name": "Kotak Small Cap Fund", "type": "Small Cap", "risk": "Very High", "expense_ratio": "0.85%", "min_sip": "500"},
            {"name": "Nippon India Small Cap Fund", "type": "Small Cap", "risk": "Very High", "expense_ratio": "0.90%", "min_sip": "500"},
            {"name": "Axis Small Cap Fund", "type": "Small Cap", "risk": "Very High", "expense_ratio": "0.85%", "min_sip": "500"}
        ]
    }
    
    # Filter by investment horizon
    recommended = funds.get(profile, funds["Moderate"])
    
    if investment_horizon in ["Short-term (< 1 year)", "Medium-term (1-3 years)"]:
        # Filter out high-risk funds for short term
        recommended = [f for f in recommended if f['risk'] in ["Very Low", "Low"]]
    
    return recommended

# ==========================================
# 6. UI COMPONENTS
# ==========================================
def show_questionnaire():
    """Display comprehensive client questionnaire"""
    st.header("📋 Personal Financial Assessment")
    st.markdown("Please answer the following questions to help us understand your financial goals and risk tolerance.")
    
    with st.container():
        st.markdown('<div class="question-card">', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("👤 Personal Information")
            name = st.text_input("Full Name", placeholder="Enter your name")
            age = st.number_input("Age (Years)", min_value=18, max_value=60, value=24)
            occupation = st.selectbox("Occupation", ["Student", "Working Professional", "Self-Employed", "Business Owner", "Other"])
            city = st.text_input("City of Residence", placeholder="e.g., Mumbai, Bangalore")
            
        with col2:
            st.subheader("💵 Income & Savings")
            monthly_income = st.number_input("Monthly Income (₹)", min_value=0, value=35000, step=1000)
            monthly_expenses = st.number_input("Monthly Expenses (₹)", min_value=0, value=15000, step=1000)
            current_savings = st.number_input("Current Savings (₹)", min_value=0, value=50000, step=5000)
            existing_investments = st.number_input("Existing Investments (₹)", min_value=0, value=0, step=5000)
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="question-card">', unsafe_allow_html=True)
        st.subheader("🎯 Investment Goals & Preferences")
        
        col3, col4 = st.columns(2)
        
        with col3:
            primary_goal = st.selectbox(
                "Primary Investment Goal",
                ["Wealth Creation", "Retirement Planning", "Buying a House", "Emergency Fund", "Child's Education", "Marriage Fund", "Travel/Fun"]
            )
            
            investment_horizon = st.selectbox(
                "Investment Time Horizon",
                ["Short-term (< 1 year)", "Medium-term (1-3 years)", "Long-term (3-5 years)", "Very Long-term (5+ years)"]
            )
            
        with col4:
            risk_tolerance = st.select_slider(
                "Risk Tolerance Level",
                options=["Very Conservative", "Conservative", "Moderate", "Aggressive", "Very Aggressive"],
                value="Moderate"
            )
            
            investment_knowledge = st.selectbox(
                "Investment Knowledge Level",
                ["Beginner", "Intermediate", "Advanced"]
            )
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="question-card">', unsafe_allow_html=True)
        st.subheader("💰 SIP & Monthly Investment Plan")
        
        col5, col6 = st.columns(2)
        
        with col5:
            monthly_sip = st.number_input(
                "Monthly SIP Amount (₹)", 
                min_value=0, 
                value=min(5000, monthly_income - monthly_expenses), 
                step=500,
                help="SIP (Systematic Investment Plan) is a monthly investment in mutual funds"
            )
            
            sip_frequency = st.selectbox("SIP Frequency", ["Monthly", "Weekly", "Quarterly"])
            
        with col6:
            preferred_investment_type = st.multiselect(
                "Preferred Investment Types",
                ["Mutual Funds (SIP)", "Direct Stocks", "Fixed Deposits", "Gold", "PPF", "NPS", "Cryptocurrency"],
                default=["Mutual Funds (SIP)"]
            )
            
            investment_experience = st.text_area(
                "Previous Investment Experience (Optional)",
                placeholder="Tell us about your previous investments..."
            )
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="question-card">', unsafe_allow_html=True)
        st.subheader("📊 Market Knowledge Assessment")
        
        col7, col8 = st.columns(2)
        
        with col7:
            market_question1 = st.radio(
                "What is your understanding of market volatility?",
                ["I prefer stable returns, even if lower", "I can handle some fluctuations", "I'm comfortable with high volatility for higher returns"]
            )
            
            market_question2 = st.radio(
                "How do you react to a 20% market drop?",
                ["Sell everything to prevent further loss", "Hold and wait for recovery", "Buy more at lower prices"]
            )
            
        with col8:
            market_question3 = st.radio(
                "What is your preferred investment duration?",
                ["Less than 1 year", "1-3 years", "3-5 years", "More than 5 years"]
            )
            
            market_question4 = st.radio(
                "Do you understand financial ratios like P/E, EPS?",
                ["No understanding", "Basic understanding", "Good understanding", "Expert level"]
            )
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    answers = {
        "name": name,
        "age": age,
        "occupation": occupation,
        "city": city,
        "monthly_income": monthly_income,
        "monthly_expenses": monthly_expenses,
        "current_savings": current_savings,
        "existing_investments": existing_investments,
        "primary_goal": primary_goal,
        "investment_horizon": investment_horizon,
        "risk_tolerance": risk_tolerance,
        "investment_knowledge": investment_knowledge,
        "monthly_sip": monthly_sip,
        "sip_frequency": sip_frequency,
        "preferred_investment_type": preferred_investment_type,
        "investment_experience": investment_experience
    }
    
    return answers

def show_recommendations(answers, df, model, accuracy, risk_score, risk_profile):
    """Display personalized recommendations"""
    
    # Get market signal
    latest_data = df.iloc[-1]
    current_price = latest_data['Close']
    current_rsi = latest_data.get('RSI', 50)
    current_signal = "Bullish" if latest_data.get('SMA_20', 0) > latest_data.get('SMA_50', 0) else "Bearish"
    
    # Calculate investment amount
    investment_amount = answers['current_savings'] + answers['existing_investments']
    monthly_investment = answers['monthly_sip']
    
    # Generate allocations
    allocation = generate_investment_allocation(risk_profile, current_signal, investment_amount)
    
    # Get mutual fund recommendations
    mutual_funds = get_mutual_fund_recommendations(risk_profile, answers['investment_horizon'])
    
    # Calculate SIP returns
    years = 1 if answers['investment_horizon'].startswith("Short") else 3 if answers['investment_horizon'].startswith("Meidum") else 5 if answers['investment_horizon'].startswith("Long-term") else 10
    sip_returns=calculate_sip_returns(monthly_investment, 12, years)

    
    
    # ==========================================
    # DISPLAY RESULTS
    # ==========================================
    st.markdown("---")
    st.header("📊 Your Personalized Investment Plan")
    
    # Client Summary
    st.markdown(f"""
    <div class="recommendation-card">
        <h2 style="color: white; margin-bottom: 10px;">👋 Hello, {answers['name'] if answers['name'] else 'Investor'}!</h2>
        <p style="font-size: 18px;">Based on your profile, we've created a customized investment strategy tailored to your goals.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Risk Profile Display
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="color: #667eea;">Risk Profile</h3>
            <h2 style="color: #2c3e50;">{risk_profile[0]}</h2>
            <p style="font-size: 12px; color: #666;">Score: {risk_score}/100</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="color: #667eea;">Market Status</h3>
            <h2 style="color: #28a745;">{current_signal}</h2>
            <p style="font-size: 12px; color: #666;">RSI: {current_rsi:.1f}</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="color: #667eea;">AI Accuracy</h3>
            <h2 style="color: #2c3e50;">{accuracy*100:.1f}%</h2>
            <p style="font-size: 12px; color: #666;">Model Confidence</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <h3 style="color: #667eea;">Investment Horizon</h3>
            <h2 style="color: #2c3e50;">{years} Years</h2>
            <p style="font-size: 12px; color: #666;">{answers['primary_goal']}</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Investment Allocation Pie Chart
    st.subheader("📈 Recommended Asset Allocation")
    
    col_chart1, col_chart2 = st.columns([1, 1])
    
    with col_chart1:
        # Pie Chart
        fig_pie = go.Figure(data=[go.Pie(
            labels=list(allocation.keys()),
            values=list(allocation.values()),
            hole=0.4,
            marker=dict(colors=['#667eea', '#764ba2', '#f6d365', '#fda085']),
            textinfo='label+percent',
            textfont=dict(size=12)
        )])
        fig_pie.update_layout(
            title_text="Asset Distribution",
            annotations=[dict(text='Portfolio', x=0.5, y=0.5, font_size=14, showarrow=False)]
        )
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with col_chart2:
        # Bar Chart with amounts
        amounts = {k: (v/100) * investment_amount for k, v in allocation.items()}
        fig_bar = go.Figure(data=[go.Bar(
            x=list(allocation.keys()),
            y=list(amounts.values()),
            marker=dict(color=['#667eea', '#764ba2', '#f6d365', '#fda085'])
        )])
        fig_bar.update_layout(
            title_text=f"Investment Amount Distribution (₹{investment_amount:,})",
            yaxis_title="Amount (₹)",
            xaxis_title="Asset Class"
        )
        st.plotly_chart(fig_bar, use_container_width=True)
    
    # Detailed Allocation Table
    st.subheader("💼 Detailed Allocation Breakdown")
    
    allocation_data = []
    for asset_class, percentage in allocation.items():
        amount = (percentage / 100) * investment_amount
        allocation_data.append({
            "Asset Class": asset_class,
            "Allocation (%)": f"{percentage}%",
            "Amount (₹)": f"₹{amount:,.0f}",
            "Recommended Vehicles": get_recommended_vehicles(asset_class, risk_profile[0])
        })
    
    allocation_df = pd.DataFrame(allocation_data)
    st.table(allocation_df)
    
    # ==========================================
    # REASONING SECTION
    # ==========================================
    st.markdown("---")
    st.header("📝 Why This Recommendation?")
    
    reasons = generate_recommendation_reasons(risk_profile, allocation, answers, df)
    
    for i, reason in enumerate(reasons, 1):
        st.markdown(f"""
        <div class="reasoning-box">
            <strong>{reason}</strong>
        </div>
        """, unsafe_allow_html=True)
    
    # ==========================================
    # SIP PLANNER SECTION
    # ==========================================
    st.markdown("---")
    st.header("💰 SIP Investment Planner")
    
    col_sip1, col_sip2 = st.columns([1, 1])
    
    with col_sip1:
        st.markdown(f"""
        <div class="sip-card">
            <h3 style="color: #856404;">📅 Monthly SIP: ₹{monthly_investment:,}</h3>
            <p style="font-size: 14px;">Duration: {years} years | Expected Return: 12% p.a.</p>
            <hr>
            <p><strong>Total Invested:</strong> ₹{sip_returns['total_invested']:,.0f}</p>
            <p><strong>Estimated Returns:</strong> ₹{sip_returns['wealth_gained']:,.0f}</p>
            <p><strong>Future Value:</strong> ₹{sip_returns['future_value']:,.0f}</p>
            <p><strong>Inflation-Adjusted Value:</strong> ₹{sip_returns['real_value']:,.0f}</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col_sip2:
        # SIP Growth Chart
        years_range = range(1, years + 1)
        invested_data = [monthly_investment * 12 * year for year in years_range]
        value_data = [calculate_sip_returns(monthly_investment, 12, year)['future_value'] for year in years_range]
        
        fig_sip = go.Figure()
        fig_sip.add_trace(go.Scatter(x=list(years_range), y=invested_data, name='Invested Amount', fill='tozeroy', line=dict(color='red')))
        fig_sip.add_trace(go.Scatter(x=list(years_range), y=value_data, name='Portfolio Value', fill='tonexty', line=dict(color='green')))
        fig_sip.update_layout(
            title="SIP Growth Over Time",
            xaxis_title="Years",
            yaxis_title="Amount (₹)",
            legend=dict(x=0, y=1.1, orientation='h')
        )
        st.plotly_chart(fig_sip, use_container_width=True)
    
    # ==========================================
    # MUTUAL FUND RECOMMENDATIONS
    # ==========================================
    st.markdown("---")
    st.header("🏆 Recommended Mutual Funds")
    st.markdown(f"<p style='color: #666;'>Based on your {risk_profile[0]} risk profile and {answers['investment_horizon']} horizon</p>", unsafe_allow_html=True)
    
    for fund in mutual_funds:
        st.markdown(f"""
        <div class="mutual-fund-card">
            <h4 style="color: #155724; margin-bottom: 5px;">{fund['name']}</h4>
            <p><strong>Type:</strong> {fund['type']} | <strong>Risk:</strong> {fund['risk']}</p>
            <p><strong>Expense Ratio:</strong> {fund['expense_ratio']} | <strong>Min SIP:</strong> ₹{fund['min_sip']}</p>
        </div>
        """, unsafe_allow_html=True)
    
    # ==========================================
    # ACTION PLAN
    # ==========================================
    st.markdown("---")
    st.header("✅ Your Action Plan")
    
    action_steps = [
        f"1. Open a <strong>Demat Account</strong> with a trusted broker (Zerodha, Upstox, or Groww)",
        f"2. Start <strong>SIP of ₹{monthly_investment:,}/month</strong> in the recommended mutual funds",
        f"3. Allocate <strong>₹{(allocation.get('Equity (Stocks)', 0)/100)*investment_amount:,.0f}</strong> from your savings to equity investments",
        f"4. Set up an <strong>Emergency Fund</strong> with 3-6 months of expenses (₹{answers['monthly_expenses']*6:,})",
        f"5. Review your portfolio <strong>every 6 months</strong> and rebalance if needed",
        f"6. Increase SIP amount by <strong>10% annually</strong> with salary increments"
    ]
    
    for step in action_steps:
        st.markdown(f"<p style='font-size: 16px; margin: 10px 0;'>{step}</p>", unsafe_allow_html=True)
    
    # Disclaimer
    st.markdown("---")
    st.markdown("""
    <div style="background-color: #f8f9fa; padding: 15px; border-radius: 10px; font-size: 12px; color: #666;">
        <strong>⚠️ Disclaimer:</strong> This AI-generated recommendation is for educational purposes only and should not be considered as financial advice. 
        Please consult with a certified financial advisor before making any investment decisions. Past performance does not guarantee future results.
        Market investments involve risk, and you may lose money.
    </div>
    """, unsafe_allow_html=True)

def get_recommended_vehicles(asset_class, risk_profile):
    """Get recommended investment vehicles for each asset class"""
    vehicles = {
        "Equity (Stocks)": "Direct Stocks, Index Funds, ETFs, Large/Mid/Small Cap Mutual Funds",
        "Debt (Bonds/FD)": "Fixed Deposits, Corporate Bonds, Government Bonds, Debt Mutual Funds",
        "Gold": "Gold ETFs, Sovereign Gold Bonds, Physical Gold, Gold Mutual Funds",
        "Savings Account": "High-Yield Savings Accounts, Liquid Funds"
    }
    return vehicles.get(asset_class, "Various Options")

# ==========================================
# 7. MAIN APPLICATION
# ==========================================
def main():
    # Header
    st.markdown("""
    <div style="text-align: center; padding: 20px; background: linear-gradient(90deg, #667eea 0%, #764ba2 100%); border-radius: 15px; margin-bottom: 30px;">
        <h1 style="color: white; margin: 0;">🤖 WealthWise</h1>
        <h3 style="color: white; margin: 10px 0 0 0; font-weight: normal;">AI-Powered Financial Robo-Advisor for Students & Young Professionals</h3>
    </div>
    """, unsafe_allow_html=True)
    
    # Introduction
    with st.expander("ℹ️ About WealthWise", expanded=True):
        st.markdown("""
        **WealthWise** is an intelligent financial advisor designed specifically for Indian students and young professionals. 
        Our AI agent analyzes your financial profile and provides personalized investment recommendations using:
        
        - 📊 **Technical Analysis**: RSI, MACD, Moving Averages
        - 🤖 **Machine Learning**: Random Forest predictions
        - 📈 **Portfolio Theory**: Modern asset allocation strategies
        - 💰 **SIP Planning**: Systematic Investment Plan calculator
        
        **How to use:**
        1. Fill out the personal assessment form below
        2. Our AI will analyze your risk tolerance
        3. Get personalized investment recommendations
        4. View SIP calculations and mutual fund suggestions
        """)
    
    # Load data
    df = load_nifty50_data()
    df = calculate_technical_indicators(df)
    model, accuracy = train_market_prediction_model(df)
    
    # Show questionnaire
    answers = show_questionnaire()
    
    # Generate recommendations on button click
    if st.button("🚀 Generate My Investment Plan"):
        if not answers['name']:
            st.error("Please enter your name to continue.")
        elif answers['monthly_income'] <= 0:
            st.error("Please enter a valid monthly income.")
        else:
            # Calculate risk score
            risk_score = calculate_risk_score(answers)
            risk_profile = get_risk_profile(risk_score)
            
            # Show recommendations
            show_recommendations(answers, df, model, accuracy, risk_score, risk_profile)

if __name__ == "__main__":
    main()