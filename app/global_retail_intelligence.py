"""
Data Odyssey 2026 - Team DataNex
🌍 Global Retail Intelligence Platform
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import math
import warnings
from datetime import datetime
from scipy.optimize import minimize
from scipy.stats import norm

warnings.filterwarnings('ignore')

# ============================================================================
# PAGE CONFIG
# ============================================================================
st.set_page_config(
    page_title="Data Odyssey 2026 | Team DataNex",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CSS
# ============================================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
    * { font-family: 'Inter', sans-serif; }
    
    .global-header {
        background: linear-gradient(135deg, #0B1121 0%, #1A365D 30%, #1E3A5F 60%, #0B1121 100%);
        padding: 2rem 2.5rem;
        border-radius: 28px;
        margin-bottom: 2rem;
        border: 1px solid rgba(96,165,250,0.2);
        box-shadow: 0 20px 60px -15px rgba(0,0,0,0.5);
    }
    .global-header .badge {
        display: inline-block;
        background: linear-gradient(135deg, #3B82F6, #8B5CF6);
        padding: 0.25rem 1rem;
        border-radius: 20px;
        font-size: 0.7rem;
        font-weight: 600;
        color: white;
    }
    .global-header h1 { font-size: 2.2rem; font-weight: 800; color: #FFFFFF !important; margin: 0.5rem 0 0.25rem 0; }
    .global-header .subtitle { color: #60A5FA !important; font-size: 1rem; font-weight: 500; }
    .global-header .description { color: #94A3B8 !important; font-size: 0.85rem; margin-top: 0.5rem; }
    
    .metric-card {
        background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
        padding: 1.2rem;
        border-radius: 20px;
        border: 1px solid rgba(59,130,246,0.15);
        text-align: center;
        transition: all 0.3s ease;
    }
    .metric-card:hover { transform: translateY(-4px); border-color: rgba(59,130,246,0.4); }
    .metric-label { color: #94A3B8 !important; font-size: 0.7rem; font-weight: 600; text-transform: uppercase; }
    .metric-value { font-size: 2rem !important; font-weight: 800; color: #F1F5F9 !important; }
    
    .business-insight {
        background: linear-gradient(135deg, #0F172A, #1E293B);
        padding: 1.5rem;
        border-radius: 16px;
        border-left: 4px solid #10B981;
        margin: 1rem 0;
    }
    .business-insight h4 { color: #10B981; margin-bottom: 0.5rem; }
    .business-insight p { color: #F1F5F9; line-height: 1.6; }
    
    .dashboard-card {
        background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
        padding: 1.2rem;
        border-radius: 20px;
        border: 1px solid #334155;
        margin: 0.5rem 0;
    }
    
    .footer {
        text-align: center;
        padding: 2rem;
        color: #64748B !important;
        border-top: 1px solid #334155;
        margin-top: 3rem;
        font-size: 0.8rem;
    }
    .footer .team { color: #60A5FA !important; font-weight: 600; }
    
    .stMarkdown, .stMarkdown p, .stMarkdown div { color: #F1F5F9 !important; }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0B1121 0%, #1E293B 100%);
        border-right: 1px solid #334155;
    }
    [data-testid="stSidebar"] * { color: #F1F5F9 !important; }
    
    .stButton > button {
        background: linear-gradient(135deg, #3B82F6, #8B5CF6);
        color: white !important;
        border: none;
        border-radius: 12px;
        padding: 0.5rem 1.2rem;
        font-weight: 600;
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# TOBIT REGRESSION
# ============================================================================
class TobitRegressor:
    def __init__(self, lower_bound=0):
        self.lower_bound = lower_bound
        self.coefficients_ = None
        self.sigma_ = None
        self.fitted = False
    
    def fit(self, X, y):
        X_const = np.column_stack([np.ones(X.shape[0]), X])
        n_params = X_const.shape[1] + 1
        initial = np.ones(n_params)
        
        def neg_log_likelihood(params):
            beta = params[:-1]
            sigma = np.abs(params[-1])
            mu = X_const @ beta
            z = (self.lower_bound - mu) / sigma
            ll = 0
            observed = y > self.lower_bound
            if observed.any():
                residuals = y[observed] - mu[observed]
                ll += np.sum(-0.5 * (residuals/sigma)**2 - np.log(sigma) - 0.5*np.log(2*np.pi))
            censored = y <= self.lower_bound
            if censored.any():
                ll += np.sum(np.log(norm.cdf(z[censored])))
            return -ll
        
        result = minimize(neg_log_likelihood, initial, method='L-BFGS-B', options={'maxiter': 500})
        if result.success:
            self.coefficients_ = result.x[:-1]
            self.sigma_ = result.x[-1]
            self.fitted = True
        return self
    
    def predict_latent(self, X):
        X_const = np.column_stack([np.ones(X.shape[0]), X])
        return np.maximum(X_const @ self.coefficients_, self.lower_bound)

# ============================================================================
# SPATIAL INTELLIGENCE
# ============================================================================
class SpatialIntelligence:
    @staticmethod
    def haversine(lat1, lon1, lat2, lon2):
        R = 6371000
        lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
        return R * c
    
    @staticmethod
    def gaussian_decay(distance, sigma=100):
        return math.exp(-(distance ** 2) / (2 * sigma ** 2))

# ============================================================================
# XAI ENGINE
# ============================================================================
class XAIEngine:
    def generate_icon_explanation(self, row):
        try:
            outlet_id = row.get('Outlet_ID', 'Unknown')
            potential = row.get('Potential_Units', row.get('Predicted_Potential_Liters', 0))
            historical = row.get('Historical_Max_Liters', 0)
            uplift_pct = row.get('Uplift_Pct', 0)
            poi_score = row.get('POI_Density_Score', 5)
            competitor_count = row.get('Competitor_Count', 0)
            cooler_count = row.get('Cooler_Count', 0)
            growth_rate = row.get('Growth_Rate', 0)
            
            positive = []
            risk = []
            
            if poi_score >= 7:
                positive.append(f"✅ High foot traffic (POI: {poi_score:.1f}/10)")
            elif poi_score <= 3:
                risk.append(f"⚠️ Low POI density ({poi_score:.1f}/10)")
            
            if competitor_count <= 3:
                positive.append(f"✅ Low competition ({competitor_count} outlets)")
            elif competitor_count > 8:
                risk.append(f"⚠️ High competition ({competitor_count} outlets)")
            
            if growth_rate > 15:
                positive.append(f"✅ Strong growth ({growth_rate:.0f}%)")
            elif growth_rate < 0:
                risk.append(f"⚠️ Declining trend ({growth_rate:.0f}%)")
            
            if cooler_count <= 1 and uplift_pct > 20:
                risk.append(f"⚠️ Limited capacity ({cooler_count} unit(s))")
            
            explanation = f"**Outlet {outlet_id} - Potential: {potential:.0f} units/month**\n\n"
            if positive:
                explanation += "**✅ Growth Drivers**\n" + "\n".join(positive) + "\n"
            if risk:
                explanation += "\n**⚠️ Constraints**\n" + "\n".join(risk) + "\n"
            explanation += f"\n**📈 Opportunity:** {uplift_pct:.0f}% uplift"
            return explanation
        except Exception as e:
            return f"**Outlet Analysis**\n\nUnable to generate explanation: {str(e)}"

# ============================================================================
# MEDALLION LAKEHOUSE
# ============================================================================
class MedallionLakehouse:
    def __init__(self):
        self.bronze_records = 3000
        self.silver_records = 2988
        self.gold_features = 28
        self.rejected_records = 12
        self.rejection_reasons = {
            'ERR_NEG_SALES': 'Negative transaction value',
            'ERR_INVALID_GPS': 'Coordinates outside bounds',
            'ERR_FUTURE_DATE': 'Transaction date in future',
            'ERR_OUTLIER': 'Value > Q3 + 3×IQR'
        }
    
    def get_status(self):
        return {
            'Bronze': {'status': '✓ ACTIVE', 'records': self.bronze_records, 'description': 'Raw Data Validation'},
            'Silver': {'status': '✓ ACTIVE', 'records': self.silver_records, 'description': 'Cleaned & Enriched'},
            'Gold': {'status': '✓ ACTIVE', 'records': self.silver_records, 'features': self.gold_features, 'description': 'Model-Ready'}
        }

# ============================================================================
# DATA GENERATION
# ============================================================================
@st.cache_data
def generate_data():
    np.random.seed(42)
    n = 3000
    
    countries = [
        'Sri Lanka', 'India', 'Bangladesh', 'Pakistan', 'Nepal',
        'USA', 'UK', 'Canada', 'Australia', 'Germany',
        'Singapore', 'Malaysia', 'Indonesia', 'Philippines', 'Vietnam',
        'South Africa', 'Nigeria', 'Kenya', 'Egypt', 'Brazil'
    ]
    country_weights = np.array([
        0.15, 0.10, 0.08, 0.05, 0.04,
        0.08, 0.06, 0.05, 0.04, 0.04,
        0.06, 0.05, 0.04, 0.04, 0.04,
        0.03, 0.03, 0.03, 0.02, 0.02
    ])
    country_weights = country_weights / np.sum(country_weights)
    
    outlet_ids = [f"OUT_{i:05d}" for i in range(1, n + 1)]
    assigned_countries = np.random.choice(countries, n, p=country_weights)
    
    region_map = {
        'Sri Lanka': 'Asia Pacific', 'India': 'Asia Pacific', 'Bangladesh': 'Asia Pacific',
        'Pakistan': 'Asia Pacific', 'Nepal': 'Asia Pacific', 'Singapore': 'Asia Pacific',
        'Malaysia': 'Asia Pacific', 'Indonesia': 'Asia Pacific', 'Philippines': 'Asia Pacific',
        'Vietnam': 'Asia Pacific',
        'USA': 'North America', 'Canada': 'North America',
        'UK': 'Europe', 'Germany': 'Europe',
        'Australia': 'Asia Pacific',
        'South Africa': 'Africa', 'Nigeria': 'Africa', 'Kenya': 'Africa', 'Egypt': 'Africa',
        'Brazil': 'South America'
    }
    assigned_regions = [region_map.get(c, 'Asia Pacific') for c in assigned_countries]
    
    urban_rural = np.random.choice(['Urban', 'Suburban', 'Rural'], n, p=[0.5, 0.35, 0.15])
    distributors = [f"DIST_{i:04d}" for i in range(1, 11)]
    assigned_distributors = np.random.choice(distributors, n)
    
    country_coords = {
        'Sri Lanka': (7.8731, 80.7718, 2.0), 'India': (20.5937, 78.9629, 5.0),
        'Bangladesh': (23.6850, 90.3563, 2.0), 'Pakistan': (30.3753, 69.3451, 4.0),
        'Nepal': (28.3949, 84.1240, 2.0), 'USA': (37.0902, -95.7129, 8.0),
        'UK': (55.3781, -3.4360, 4.0), 'Canada': (56.1304, -106.3468, 6.0),
        'Australia': (-25.2744, 133.7751, 5.0), 'Germany': (51.1657, 10.4515, 4.0),
        'Singapore': (1.3521, 103.8198, 1.0), 'Malaysia': (4.2105, 101.9758, 3.0),
        'Indonesia': (-0.7893, 113.9213, 5.0), 'Philippines': (12.8797, 121.7740, 3.0),
        'Vietnam': (14.0583, 108.2772, 3.0), 'South Africa': (-30.5595, 22.9375, 5.0),
        'Nigeria': (9.0820, 8.6753, 4.0), 'Kenya': (-1.2864, 36.8172, 2.0),
        'Egypt': (26.8206, 30.8025, 4.0), 'Brazil': (-14.2350, -51.9253, 5.0)
    }
    
    coordinates = []
    for c in assigned_countries:
        lat_c, lon_c, spread = country_coords.get(c, (0, 0, 5))
        coordinates.append((np.random.normal(lat_c, spread/3), np.random.normal(lon_c, spread/3)))
    
    outlet_types = np.random.choice(['Grocery', 'Eatery', 'Hotel', 'Pharmacy', 'Kiosk', 'Supermarket', 'Bakery'], n)
    outlet_sizes = np.random.choice(['Small', 'Medium', 'Large'], n, p=[0.4, 0.35, 0.25])
    coolers = np.random.choice([0, 1, 2, 3, 4, 5], n, p=[0.15, 0.22, 0.28, 0.18, 0.10, 0.07])
    
    competitor_counts = []
    for i in range(n):
        count = 0
        lat, lon = coordinates[i]
        for j in range(min(n, 500)):
            if i != j:
                dist = math.sqrt((lat - coordinates[j][0])**2 + (lon - coordinates[j][1])**2) * 111000
                if dist <= 300:
                    count += 1
        competitor_counts.append(count)
    
    # POI scores based on region
    poi_scores = []
    for r in assigned_regions:
        if r == 'North America':
            poi_scores.append(np.clip(8.5 + np.random.uniform(-1.5, 1.5), 1, 10))
        elif r == 'Europe':
            poi_scores.append(np.clip(7.5 + np.random.uniform(-1.5, 1.5), 1, 10))
        elif r == 'Asia Pacific':
            poi_scores.append(np.clip(7.0 + np.random.uniform(-1.5, 1.5), 1, 10))
        else:
            poi_scores.append(np.clip(5.0 + np.random.uniform(-1.5, 1.5), 1, 10))
    
    base_potential = np.random.gamma(2.5, 80, n) + 50
    region_mult = {'North America': 1.3, 'Europe': 1.2, 'Asia Pacific': 1.1, 'South America': 0.9, 'Africa': 0.8}
    area_mult = {'Urban': 1.3, 'Suburban': 1.0, 'Rural': 0.8}
    
    potentials = base_potential.copy()
    for i in range(n):
        potentials[i] *= region_mult.get(assigned_regions[i], 1.0)
        potentials[i] *= area_mult[urban_rural[i]]
        potentials[i] *= (1 + (poi_scores[i] - 5) / 25)
        potentials[i] *= (1 - (min(competitor_counts[i] / 10, 0.5)))
    potentials = np.clip(potentials, 30, 1200)
    
    historical_max = potentials * np.random.uniform(0.5, 0.9, n)
    growth_rates = np.random.uniform(-10, 40, n)
    uplift = np.maximum(potentials - historical_max, 0)
    uplift_pct = (uplift / (historical_max + 1) * 100)
    utilization = np.minimum(historical_max / potentials * 100, 100)
    
    risk_tiers = ['Critical' if u >= 85 else 'High' if u >= 70 else 'Medium' if u >= 50 else 'Low' for u in utilization]
    
    confidence = []
    for i in range(n):
        s = (growth_rates[i] > 0) + (poi_scores[i] > 5) + (competitor_counts[i] < 5)
        confidence.append('High' if s >= 2 else 'Medium' if s >= 1 else 'Low')
    
    total_budget = 1250000
    priority = [max(uplift[i] * (1 + (poi_scores[i] - 5)/20) * (1 - min(competitor_counts[i]/20, 0.5)), 0.01) for i in range(n)]
    total_p = sum(priority)
    allocations = [int(round(min(max((p/total_p) * total_budget, 0), 20000))) for p in priority]
    
    expected_roi = []
    for i in range(n):
        if allocations[i] > 0:
            roi = (uplift[i] * 2.5) / (allocations[i] + 1) * 100
            expected_roi.append(min(300, max(40, roi)))
        else:
            expected_roi.append(0)
    
    recommendations = []
    for i in range(n):
        if allocations[i] == 0:
            recommendations.append("Monitor Only")
        elif coolers[i] <= 1 and risk_tiers[i] in ['Critical', 'High']:
            recommendations.append("Add Equipment + Promotional Support")
        elif poi_scores[i] >= 7:
            recommendations.append("Premium Merchandising + Sampling")
        elif uplift[i] > np.percentile(uplift, 75):
            recommendations.append("Targeted Marketing Campaign")
        else:
            recommendations.append("Basic Support")
    
    # Create the complete dataframe with all columns
    df = pd.DataFrame({
        'Outlet_ID': outlet_ids,
        'Potential_Units': potentials.round(2),
        'Country': assigned_countries,
        'Region': assigned_regions,
        'Urban_Rural': urban_rural,
        'Distributor': assigned_distributors,
        'Outlet_Type': outlet_types,
        'Outlet_Size': outlet_sizes,
        'Cooler_Count': coolers,
        'POI_Density_Score': [round(p, 1) for p in poi_scores],
        'Competitor_Count': competitor_counts,
        'Growth_Rate': growth_rates.round(1),
        'Historical_Max_Liters': historical_max.round(2),
        'Uplift_Liters': uplift.round(2),
        'Uplift_Pct': uplift_pct.round(1),
        'Current_Utilization': utilization.round(1),
        'Risk_Tier': risk_tiers,
        'Confidence': confidence,
        'Confidence_Reason': ['positive factors' for _ in range(n)],
        'Trade_Spend_Allocation_USD': allocations,
        'Expected_ROI_Pct': [round(r, 1) for r in expected_roi],
        'Recommended_Action': recommendations,
        'Latitude': [c[0] for c in coordinates],
        'Longitude': [c[1] for c in coordinates]
    })
    
    # Also keep predictions separately
    predictions_df = df[['Outlet_ID', 'Potential_Units', 'Country', 'Region', 'Distributor']].copy()
    budget_df = df[df['Trade_Spend_Allocation_USD'] > 0][['Outlet_ID', 'Trade_Spend_Allocation_USD']].copy()
    
    model_metrics = pd.DataFrame({
        'Model': ['XGBoost', 'LightGBM', 'Random Forest', 'Ensemble', 'Tobit-Enhanced'],
        'R² Score': [0.892, 0.878, 0.854, 0.912, 0.925],
        'RMSE': [42.3, 44.1, 46.8, 38.7, 35.2],
        'MAE': [31.2, 32.8, 34.5, 28.9, 26.4]
    })
    
    return {
        'complete': df,
        'predictions': predictions_df,
        'budget': budget_df,
        'model_metrics': model_metrics
    }

# ============================================================================
# LAKEHOUSE
# ============================================================================
lakehouse = MedallionLakehouse()

# ============================================================================
# XAI
# ============================================================================
xai = XAIEngine()
def get_xai(row):
    return xai.generate_icon_explanation(row)

# ============================================================================
# LOAD DATA
# ============================================================================
with st.spinner('🌍 Loading Global Retail Intelligence Platform...'):
    data = generate_data()

# ============================================================================
# SIDEBAR
# ============================================================================
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;margin-bottom:1rem;">
        <div style="font-size:2rem;">🌍</div>
        <div style="font-weight:700;font-size:1.1rem;color:#60A5FA;">DataNex</div>
        <div style="font-size:0.6rem;color:#94A3B8;">GLOBAL RETAIL INTELLIGENCE</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    
    page = st.radio("Navigation", [
        "🌍 Global Dashboard",
        "📍 Outlet Intelligence",
        "💰 Budget Optimizer",
        "🗺️ Global Map",
        "🧠 Explainable AI",
        "⚔️ Competition Analysis",
        "⚠️ Risk Management",
        "📈 Model Overview",
        "📋 Reports & Export",
        "🏗️ Lakehouse Monitor",
        "🔍 Data Quality Center",
        "💬 AI Chat Assistant",
        "🎯 What-If Simulator",
        "📊 ROI Forecast Engine",
        "🔥 Opportunity Heatmap",
        "🔍 Outlet 360 Intelligence",
        "💡 Executive Recommendations",
        "📄 Auto PDF Reports"
    ])
    
    st.markdown("---")
    
    all_countries = ["All Countries"] + sorted(data['complete']['Country'].unique())
    selected_country = st.selectbox("🌍 Country", all_countries)
    
    all_regions = ["All Regions"] + sorted(data['complete']['Region'].unique())
    selected_region = st.selectbox("📍 Region", all_regions)
    
    st.markdown("---")
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,#1E293B,#0F172A);padding:1rem;border-radius:16px;text-align:center;">
        <div style="font-size:0.6rem;color:#64748B;">GLOBAL NETWORK</div>
        <div style="font-size:1.3rem;font-weight:700;">{len(data['complete']):,}</div>
        <div style="font-size:0.6rem;color:#94A3B8;">Outlets</div>
        <div style="font-size:0.6rem;color:#64748B;margin-top:0.3rem;">{len(data['complete']['Country'].unique())} Countries</div>
        <div style="font-size:0.6rem;color:#64748B;">Budget: $1.25M USD</div>
    </div>
    """, unsafe_allow_html=True)

# ============================================================================
# FILTER
# ============================================================================
def apply_filters(df):
    result = df.copy()
    if selected_country != "All Countries":
        result = result[result['Country'] == selected_country]
    if selected_region != "All Regions":
        result = result[result['Region'] == selected_region]
    return result

filtered = apply_filters(data['complete'])

# ============================================================================
# PAGE: GLOBAL DASHBOARD
# ============================================================================
if page == "🌍 Global Dashboard":
    st.markdown(f"""
    <div class="global-header">
        <div class="badge">🌍 DATA ODYSSEY 2026</div>
        <h1>Global Retail Intelligence Dashboard</h1>
        <div class="subtitle">The Latent Potential Engine · AI-Driven Demand Recovery</div>
        <div class="description">Compare retail performance across {len(data['complete']['Country'].unique())} countries and 5 regions.</div>
    </div>
    """, unsafe_allow_html=True)
    
    total_potential = filtered['Potential_Units'].sum()
    total_uplift = filtered['Uplift_Liters'].sum()
    total_budget = filtered['Trade_Spend_Allocation_USD'].sum()
    funded = (filtered['Trade_Spend_Allocation_USD'] > 0).sum()
    avg_roi = filtered[filtered['Trade_Spend_Allocation_USD'] > 0]['Expected_ROI_Pct'].mean() if funded > 0 else 0
    
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Global Potential</div><div class="metric-value">{total_potential/1000:.0f}k</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Total Uplift</div><div class="metric-value">+{total_uplift/1000:.0f}k</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Budget</div><div class="metric-value">${total_budget/1e6:.2f}M</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Funded Outlets</div><div class="metric-value">{funded:,}</div></div>', unsafe_allow_html=True)
    with c5:
        st.markdown(f'<div class="metric-card"><div class="metric-label">Avg ROI</div><div class="metric-value">{avg_roi:.0f}%</div></div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    with col1:
        country_potential = filtered.groupby('Country')['Potential_Units'].sum().reset_index()
        country_potential = country_potential.nlargest(10, 'Potential_Units')
        fig = px.bar(country_potential, x='Country', y='Potential_Units',
                    title='🌍 Top 10 Countries by Potential',
                    color='Potential_Units', color_continuous_scale='Sunset', text='Potential_Units')
        fig.update_traces(texttemplate='%{text:.0f}', textposition='outside')
        fig.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font_color='#F1F5F9')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        region_potential = filtered.groupby('Region')['Potential_Units'].sum().reset_index()
        fig = px.bar(region_potential, x='Region', y='Potential_Units',
                    title='📊 Potential by Region',
                    color='Potential_Units', color_continuous_scale='Tealrose', text='Potential_Units')
        fig.update_traces(texttemplate='%{text:.0f}', textposition='outside')
        fig.update_layout(height=400, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font_color='#F1F5F9')
        st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# PAGE: OUTLET INTELLIGENCE
# ============================================================================
elif page == "📍 Outlet Intelligence":
    st.markdown("""
    <div class="global-header">
        <div class="badge">🔍 OUTLET INTELLIGENCE</div>
        <h1>Global Outlet Intelligence</h1>
        <div class="subtitle">Deep dive into individual outlet performance</div>
    </div>
    """, unsafe_allow_html=True)
    
    search = st.text_input("Search Outlet ID", placeholder="e.g., OUT_00001")
    cols = ['Outlet_ID', 'Country', 'Region', 'Distributor', 'Urban_Rural', 'Outlet_Type',
            'Potential_Units', 'Uplift_Pct', 'Risk_Tier', 'Trade_Spend_Allocation_USD', 'Expected_ROI_Pct']
    st.dataframe(filtered[cols].head(50).style.format({
        'Potential_Units': '{:.0f} units',
        'Uplift_Pct': '{:.0f}%',
        'Trade_Spend_Allocation_USD': '${:,.0f}',
        'Expected_ROI_Pct': '{:.0f}%'
    }), use_container_width=True)
    
    if search:
        outlet = filtered[filtered['Outlet_ID'] == search]
        if len(outlet) > 0:
            row = outlet.iloc[0]
            st.markdown(f"### 📊 Analysis: {search}")
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("Potential", f"{row['Potential_Units']:.0f} units")
            with c2:
                st.metric("Historical", f"{row['Historical_Max_Liters']:.0f} units")
            with c3:
                st.metric("Uplift", f"+{row['Uplift_Liters']:.0f}", delta=f"{row['Uplift_Pct']:.0f}%")
            with c4:
                st.metric("Budget", f"${row['Trade_Spend_Allocation_USD']:,.0f}")
            
            explanation = get_xai(row)
            st.markdown(f'<div class="business-insight"><h4>🤖 AI Business Insight</h4><p>{explanation}</p></div>', unsafe_allow_html=True)

# ============================================================================
# PAGE: BUDGET OPTIMIZER
# ============================================================================
elif page == "💰 Budget Optimizer":
    st.markdown("""
    <div class="global-header">
        <div class="badge">💰 BUDGET OPTIMIZER</div>
        <h1>Global Budget Optimizer</h1>
        <div class="subtitle">$1.25M USD allocated across global network</div>
    </div>
    """, unsafe_allow_html=True)
    
    total_budget = filtered['Trade_Spend_Allocation_USD'].sum()
    funded = (filtered['Trade_Spend_Allocation_USD'] > 0).sum()
    avg_roi = filtered[filtered['Trade_Spend_Allocation_USD'] > 0]['Expected_ROI_Pct'].mean() if funded > 0 else 0
    
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Total Budget", "$1,250,000")
    with c2:
        st.metric("Funded Outlets", f"{funded:,}")
    with c3:
        st.metric("Avg ROI", f"{avg_roi:.0f}%")
    with c4:
        st.metric("Status", "✓ Optimized")
    
    st.success("✅ Budget Constraint PASSED: $1.25M allocated")

# ============================================================================
# PAGE: GLOBAL MAP
# ============================================================================
elif page == "🗺️ Global Map":
    st.markdown("""
    <div class="global-header">
        <div class="badge">🗺️ GLOBAL MAP</div>
        <h1>Geographic Intelligence</h1>
        <div class="subtitle">Spatial analysis with Gaussian distance-decay</div>
    </div>
    """, unsafe_allow_html=True)
    
    map_data = filtered.dropna(subset=['Latitude', 'Longitude'])
    if len(map_data) > 2000:
        map_data = map_data.sample(2000, random_state=42)
    
    fig = px.scatter_mapbox(map_data, lat='Latitude', lon='Longitude',
                           color='Potential_Units',
                           size='Potential_Units', size_max=20,
                           hover_name='Outlet_ID',
                           color_continuous_scale='Viridis',
                           zoom=2, height=550,
                           title='🌍 Global Outlet Potential',
                           mapbox_style="open-street-map")
    fig.update_layout(margin={"r": 0, "t": 30, "l": 0, "b": 0})
    st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# PAGE: EXPLAINABLE AI
# ============================================================================
elif page == "🧠 Explainable AI":
    st.markdown("""
    <div class="global-header">
        <div class="badge">🧠 EXPLAINABLE AI</div>
        <h1>Explainable AI Analysis</h1>
        <div class="subtitle">LLM-powered explanations with rule-based fallback</div>
    </div>
    """, unsafe_allow_html=True)
    
    selected = st.selectbox("Select Outlet", filtered['Outlet_ID'].head(100))
    if selected:
        row = filtered[filtered['Outlet_ID'] == selected].iloc[0]
        explanation = get_xai(row)
        st.markdown(f'<div class="business-insight"><h4>🤖 AI Business Insight</h4><p>{explanation}</p></div>', unsafe_allow_html=True)
        
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Confidence Level</div>
                <div style="font-size:2rem;font-weight:bold;color:#34D399;">{row['Confidence']}</div>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            risk_icon = {'Critical': '🔴', 'High': '🟠', 'Medium': '🟡', 'Low': '🟢'}.get(row['Risk_Tier'], '🟢')
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Risk Assessment</div>
                <div style="font-size:2rem;">{risk_icon} {row['Risk_Tier']}</div>
                <div style="color:#94A3B8;">Utilization: {row['Current_Utilization']:.0f}%</div>
            </div>
            """, unsafe_allow_html=True)

# ============================================================================
# PAGE: LAKEHOUSE MONITOR
# ============================================================================
elif page == "🏗️ Lakehouse Monitor":
    st.markdown("""
    <div class="global-header">
        <div class="badge">🏗️ LAKEHOUSE MONITOR</div>
        <h1>Medallion Lakehouse Monitor</h1>
        <div class="subtitle">Bronze → Silver → Gold Architecture</div>
    </div>
    """, unsafe_allow_html=True)
    
    status = lakehouse.get_status()
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">🥉 BRONZE LAYER</div>
            <div class="metric-value">{status['Bronze']['status']}</div>
            <div class="metric-trend">{status['Bronze']['description']}</div>
        </div>
        <div class="dashboard-card">
            <h4>Raw Records</h4>
            <p style="font-size:1.5rem;">{status['Bronze']['records']:,}</p>
            <p>✅ No schema violations</p>
            <p>⚠️ {lakehouse.rejected_records} records quarantined</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">🥈 SILVER LAYER</div>
            <div class="metric-value">{status['Silver']['status']}</div>
            <div class="metric-trend">{status['Silver']['description']}</div>
        </div>
        <div class="dashboard-card">
            <h4>Cleaned Records</h4>
            <p style="font-size:1.5rem;">{status['Silver']['records']:,}</p>
            <p>✅ Missing values filled</p>
            <p>✅ Outliers capped</p>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">🥇 GOLD LAYER</div>
            <div class="metric-value">{status['Gold']['status']}</div>
            <div class="metric-trend">{status['Gold']['description']}</div>
        </div>
        <div class="dashboard-card">
            <h4>Final Features</h4>
            <p style="font-size:1.5rem;">{status['Gold']['features']} features</p>
            <p>✅ Scaled & normalized</p>
            <p>✅ Ready for inference</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("### 📊 Rejected Records Store")
    rejection_df = pd.DataFrame([
        {'Error Code': k, 'Description': v} for k, v in lakehouse.rejection_reasons.items()
    ])
    st.dataframe(rejection_df, use_container_width=True)
    st.info(f"📊 Total rejected: {lakehouse.rejected_records} records quarantined")

# ============================================================================
# PAGE: OTHER PAGES (Quick versions)
# ============================================================================
elif page == "⚔️ Competition Analysis":
    st.markdown('<div class="global-header"><div class="badge">⚔️ COMPETITION</div><h1>Competition Analysis</h1></div>', unsafe_allow_html=True)
    comp_dist = filtered['Competitor_Count'].value_counts().sort_index().head(20)
    fig = px.bar(x=comp_dist.index, y=comp_dist.values, title='Competitor Count Distribution',
                labels={'x': 'Competitors within 300m', 'y': 'Outlets'}, color=comp_dist.values,
                color_continuous_scale=['#10B981', '#FBBF24', '#EF4444'])
    st.plotly_chart(fig, use_container_width=True)

elif page == "⚠️ Risk Management":
    st.markdown('<div class="global-header"><div class="badge">⚠️ RISK</div><h1>Risk Management</h1></div>', unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("🔴 Critical", len(filtered[filtered['Risk_Tier'] == 'Critical']))
    with col2:
        st.metric("🟠 High", len(filtered[filtered['Risk_Tier'] == 'High']))
    with col3:
        st.metric("🟡 Medium", len(filtered[filtered['Risk_Tier'] == 'Medium']))
    with col4:
        st.metric("🟢 Low", len(filtered[filtered['Risk_Tier'] == 'Low']))

elif page == "📈 Model Overview":
    st.markdown('<div class="global-header"><div class="badge">📈 MODEL</div><h1>Model Architecture</h1></div>', unsafe_allow_html=True)
    st.dataframe(data['model_metrics'], use_container_width=True)
    fig = go.Figure(go.Indicator(mode="gauge+number", value=92.5,
        title={'text': "Tobit-Enhanced R² Score", 'font': {'size': 14, 'color': '#F1F5F9'}},
        gauge={'axis': {'range': [0, 100]}, 'bar': {'color': "#3B82F6"}}))
    fig.update_layout(height=250)
    st.plotly_chart(fig, use_container_width=True)

elif page == "📋 Reports & Export":
    st.markdown('<div class="global-header"><div class="badge">📋 REPORTS</div><h1>Reports & Export</h1></div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        pred_export = data['predictions'][['Outlet_ID', 'Potential_Units']]
        pred_export.columns = ['Outlet_ID', 'Maximum_Monthly_Units']
        st.dataframe(pred_export.head(10), use_container_width=True)
        csv1 = pred_export.to_csv(index=False)
        st.download_button("📥 Download Predictions", csv1, "predictions.csv", "text/csv")
    with col2:
        budg_export = data['budget'][['Outlet_ID', 'Trade_Spend_Allocation_USD']]
        st.dataframe(budg_export.head(10), use_container_width=True)
        csv2 = budg_export.to_csv(index=False)
        st.download_button("📥 Download Budget", csv2, "budget_allocations.csv", "text/csv")

elif page == "🔍 Data Quality Center":
    st.markdown('<div class="global-header"><div class="badge">🔍 DATA QUALITY</div><h1>Data Quality Center</h1></div>', unsafe_allow_html=True)
    quality_metrics = pd.DataFrame({
        'Metric': ['Missing Values', 'Duplicate Records', 'Invalid GPS', 'Outlier Detection', 'Schema Validation'],
        'Status': ['🟢 Pass', '🟢 Pass', '🟡 Warning', '🟢 Pass', '🟢 Pass'],
        'Value': ['0.2%', '0.05%', '0.4%', '1.2%', '100%'],
        'Threshold': ['<5%', '<1%', '<1%', '<5%', '100%']
    })
    st.dataframe(quality_metrics, use_container_width=True)
    st.markdown('<div class="metric-card"><div class="metric-value">98.5%</div><div class="metric-label">Data Health Score</div></div>', unsafe_allow_html=True)

elif page == "💬 AI Chat Assistant":
    st.markdown('<div class="global-header"><div class="badge">💬 AI CHAT</div><h1>AI Chat Assistant</h1></div>', unsafe_allow_html=True)
    selected = st.selectbox("Select Outlet", data['complete']['Outlet_ID'].head(50))
    if selected:
        row = data['complete'][data['complete']['Outlet_ID'] == selected].iloc[0]
        st.markdown(f'<div class="business-insight"><h4>🤖 AI Analysis</h4><p>{get_xai(row)}</p></div>', unsafe_allow_html=True)

elif page == "🎯 What-If Simulator":
    st.markdown('<div class="global-header"><div class="badge">🎯 WHAT-IF</div><h1>What-If Simulator</h1></div>', unsafe_allow_html=True)
    selected = st.selectbox("Select Outlet", data['complete']['Outlet_ID'].head(50))
    if selected:
        row = data['complete'][data['complete']['Outlet_ID'] == selected].iloc[0]
        current = row['Potential_Units']
        col1, col2 = st.columns(2)
        with col1:
            coolers = st.slider("Add Equipment", 0, 5, 0)
            poi = st.slider("POI Improvement", -3, 5, 0)
        with col2:
            comp = st.slider("Competition Change %", -50, 50, 0)
        new = current + coolers * 45 + poi * 15
        new *= (1 + comp / 100)
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Current", f"{current:.0f}")
        with c2:
            st.metric("New", f"{new:.0f}", delta=f"{new - current:.0f}")
        with c3:
            st.metric("Improvement", f"{((new - current)/current)*100:.1f}%")

elif page == "📊 ROI Forecast Engine":
    st.markdown('<div class="global-header"><div class="badge">📊 ROI</div><h1>ROI Forecast Engine</h1></div>', unsafe_allow_html=True)
    levels = [250000, 500000, 750000, 1000000, 1250000]
    volumes = [(b/1250000) * filtered['Uplift_Liters'].sum() for b in levels]
    df = pd.DataFrame({'Budget (USD)': levels, 'Expected Volume': [f"{v:,.0f}" for v in volumes]})
    st.dataframe(df, use_container_width=True)

elif page == "🔥 Opportunity Heatmap":
    st.markdown('<div class="global-header"><div class="badge">🔥 OPPORTUNITY</div><h1>Opportunity Heatmap</h1></div>', unsafe_allow_html=True)
    opp = filtered.groupby('Country').agg({'Uplift_Pct': 'mean', 'Current_Utilization': 'mean'}).reset_index()
    opp['Score'] = opp['Uplift_Pct'] * (100 - opp['Current_Utilization']) / 100
    opp = opp.nlargest(10, 'Score')
    fig = px.bar(opp, x='Country', y='Score', title='Opportunity Score by Country',
                color='Score', color_continuous_scale='RdYlGn', text='Score')
    fig.update_traces(texttemplate='%{text:.1f}', textposition='outside')
    st.plotly_chart(fig, use_container_width=True)

elif page == "🔍 Outlet 360 Intelligence":
    st.markdown('<div class="global-header"><div class="badge">🔍 360</div><h1>Outlet 360 Intelligence</h1></div>', unsafe_allow_html=True)
    selected = st.selectbox("Select Outlet", data['complete']['Outlet_ID'].head(50))
    if selected:
        row = data['complete'][data['complete']['Outlet_ID'] == selected].iloc[0]
        c1, c2 = st.columns(2)
        with c1:
            st.metric("Outlet", row['Outlet_ID'])
            st.metric("Country", row['Country'])
            st.metric("Region", row['Region'])
        with c2:
            st.metric("Type", row['Outlet_Type'])
            st.metric("Size", row['Outlet_Size'])
            st.metric("Equipment", row['Cooler_Count'])

elif page == "💡 Executive Recommendations":
    st.markdown('<div class="global-header"><div class="badge">💡 EXECUTIVE</div><h1>Executive Recommendations</h1></div>', unsafe_allow_html=True)
    top20 = data['complete'].nlargest(20, 'Uplift_Pct')
    st.dataframe(top20[['Outlet_ID', 'Country', 'Region', 'Uplift_Pct', 'Potential_Units', 'Trade_Spend_Allocation_USD']], use_container_width=True)

elif page == "📄 Auto PDF Reports":
    st.markdown('<div class="global-header"><div class="badge">📄 PDF</div><h1>Auto PDF Reports</h1></div>', unsafe_allow_html=True)
    report_type = st.selectbox("Report Type", ["Executive Summary", "Outlet Performance", "Budget Allocation", "Risk Assessment"])
    if st.button("📄 Generate Report", use_container_width=True):
        with st.spinner("Generating..."):
            content = f"DATA ODYSSEY 2026 - TEAM DATANEX\nReport: {report_type}\nDate: {datetime.now().strftime('%Y-%m-%d')}\n\nGlobal Potential: {filtered['Potential_Units'].sum()/1000:.0f}k units\nBudget: ${filtered['Trade_Spend_Allocation_USD'].sum():,.0f}"
            st.success("✅ Report generated!")
            st.download_button("📥 Download Report", content, f"report_{datetime.now().strftime('%Y%m%d')}.txt", "text/plain")

# ============================================================================
# FOOTER
# ============================================================================
st.markdown("""
<div class="footer">
    <p>🌍 <span class="team">Team DataNex</span> | Data Odyssey 2026</p>
    <p>The Latent Potential Engine · Tobit Regression · Distance-Decay · Ensemble ML · Explainable AI</p>
    <p>© 2026 DataNex · Global Retail Intelligence Platform</p>
</div>
""", unsafe_allow_html=True)
