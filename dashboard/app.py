import dash
from dash import dcc, html, dash_table, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.express as px
import pandas as pd
import requests
import os

# Initialize Dash App with Professional Dark Theme
app = dash.Dash(
    __name__, 
    external_stylesheets=[dbc.themes.CYBORG, dbc.icons.BOOTSTRAP],
    suppress_callback_exceptions=True
)

# --- STYLING CONSTANTS ---
SIDEBAR_STYLE = {
    "position": "fixed", 
    "top": 0, "left": 0, "bottom": 0, 
    "width": "18rem", 
    "padding": "2rem 1rem", 
    "backgroundColor": "#0f111a", 
    "borderRight": "1px solid #1e2130"
}
CONTENT_STYLE = {
    "marginLeft": "20rem", 
    "marginRight": "2rem", 
    "padding": "2rem 1rem"
}
CARD_STYLE = {
    "backgroundColor": "#16192c", 
    "borderRadius": "15px", 
    "border": "none", 
    "padding": "25px", 
    "marginBottom": "20px"
}

# --- DATA FETCHING (Metadata for Dropdowns) ---
try:
    meta = requests.get("http://localhost:5000/api/metadata").json()
    LOCATIONS = meta['locations']
    TYPES = meta['types']
except:
    LOCATIONS = ["Alaska", "California", "Japan", "Russia"]
    TYPES = ["Earthquake", "Flood", "Wildfire"]

# --- PAGE 1: HOME PAGE ---
def render_home():
    return html.Div([
        # Hero Section
        html.Div([
            dbc.Row([
                dbc.Col([
                    html.H1("Predicting the Unpredictable.", className="display-3 fw-bold text-white"),
                    html.P(
                        "DisasterShield is an advanced AI-driven platform forecasting global hazards "
                        "using a Weighted Fusion Mechanism (LSTM + Prophet + Random Forest).",
                        className="lead text-muted",
                    ),
                    dbc.Button("Enter Dashboard", href="/dashboard", color="primary", size="lg", className="mt-3"),
                ], md=8),
                dbc.Col([
                    html.I(className="bi bi-shield-shaded text-primary", style={"fontSize": "10rem", "opacity": "0.3"})
                ], md=4, className="text-center d-none d-md-block")
            ], className="py-5")
        ]),

        # Dataset Stats
        html.H4("Dataset Insights", className="text-white mb-4 fw-bold"),
        dbc.Row([
            dbc.Col(dbc.Card([html.H2("133,653", className="text-primary"), html.P("Global Records")], style=CARD_STYLE), md=3),
            dbc.Col(dbc.Card([html.H2("410", className="text-success"), html.P("Monitored Locations")], style=CARD_STYLE), md=3),
            dbc.Col(dbc.Card([html.H2("43", className="text-warning"), html.P("Disaster Types")], style=CARD_STYLE), md=3),
            dbc.Col(dbc.Card([html.H2("94%", className="text-info"), html.P("AI Confidence")], style=CARD_STYLE), md=3),
        ], className="text-center"),

        # Methodology
        html.H4("Weighted Fusion Engine", className="text-white mb-4 mt-5 fw-bold"),
        dbc.Row([
            dbc.Col(dbc.Card([
                html.I(className="bi bi-clock-history text-info", style={"fontSize": "2rem"}),
                html.H5("LSTM (40%)", className="mt-2"),
                html.P("Analyzes 30-day temporal sequences to detect immediate risk patterns.", className="small text-muted")
            ], style=CARD_STYLE), md=4),
            dbc.Col(dbc.Card([
                html.I(className="bi bi-graph-up-arrow text-warning", style={"fontSize": "2rem"}),
                html.H5("Prophet (30%)", className="mt-2"),
                html.P("Forecasts long-term seasonality and yearly disaster trends.", className="small text-muted")
            ], style=CARD_STYLE), md=4),
            dbc.Col(dbc.Card([
                html.I(className="bi bi-tree text-success", style={"fontSize": "2rem"}),
                html.H5("Random Forest (30%)", className="mt-2"),
                html.P("Classifies risk based on categorical features and historical magnitudes.", className="small text-muted")
            ], style=CARD_STYLE), md=4),
        ])
    ])

# --- PAGE 2: DASHBOARD ---
def render_dashboard():
    return html.Div([
        html.H2("DisasterShield Analytics Dashboard", className="text-white mb-4"),
        
        # Controls Filter
        dbc.Row([
            dbc.Col([
                html.Label("Location"),
                dcc.Dropdown(id='loc-drop', options=[{'label': i, 'value': i} for i in LOCATIONS], value='Alaska')
            ], md=4),
            dbc.Col([
                html.Label("Disaster Type"),
                dcc.Dropdown(id='type-drop', options=[{'label': i, 'value': i} for i in ['All Types'] + TYPES], value='All Types')
            ], md=4),
            dbc.Col([
                dbc.Button("Generate AI Prediction", id="predict-btn", color="primary", className="mt-4 w-100")
            ], md=4),
        ], className="mb-4 p-3", style=CARD_STYLE),

        # KPI Metrics
        dbc.Row([
            dbc.Col(dbc.Card([html.H6("Risk Score"), html.H2(id="risk-score-val"), html.P(id="risk-level-txt")], style=CARD_STYLE), md=3),
            dbc.Col(dbc.Card([html.H6("AI Confidence"), html.H2(id="conf-val"), html.P("Model Agreement")], style=CARD_STYLE), md=3),
            dbc.Col(dbc.Card([html.H6("Historical Records"), html.H2(id="hist-count"), html.P("Total in Database")], style=CARD_STYLE), md=3),
            dbc.Col(dbc.Card([html.H6("Monitoring Status"), html.H2("Active", className="text-success"), html.P("Real-time Ready")], style=CARD_STYLE), md=3),
        ], className="mb-4 text-center"),

        # Visualizations
        dbc.Row([
            dbc.Col(dcc.Graph(id="trend-chart"), md=8),
            dbc.Col(dcc.Graph(id="contribution-pie"), md=4),
        ])
    ])

# --- APP LAYOUT WITH SIDEBAR ---
app.layout = html.Div([
    dcc.Location(id="url"),
    html.Div([
        html.H3("🛡️ DisasterShield", className="text-primary fw-bold"),
        html.Hr(),
        dbc.Nav([
            dbc.NavLink([html.I(className="bi bi-house me-2"), "Home"], href="/", active="exact"),
            dbc.NavLink([html.I(className="bi bi-speedometer2 me-2"), "Dashboard"], href="/dashboard", active="exact"),
            dbc.NavLink([html.I(className="bi bi-geo-alt me-2"), "Risk Map"], href="/map", active="exact"),
            dbc.NavLink([html.I(className="bi bi-table me-2"), "Historical Data"], href="/data", active="exact"),
        ], vertical=True, pills=True),
        html.Div([
            html.P("Version 2.0.1", className="text-muted small"),
            html.P("Last Update: 2026", className="text-muted small"),
        ], style={"position": "absolute", "bottom": "20px", "left": "20px"})
    ], style=SIDEBAR_STYLE),

    html.Div(id="page-content", style=CONTENT_STYLE)
])

# --- NAVIGATION CALLBACK ---
@app.callback(Output("page-content", "children"), [Input("url", "pathname")])
def display_page(pathname):
    if pathname == "/dashboard": return render_dashboard()
    if pathname == "/map": 
        df = pd.read_csv('data/master_processed.csv')
        fig = px.scatter_mapbox(df, lat="latitude", lon="longitude", color="risk_score", size="total_events", zoom=1, template="plotly_dark")
        fig.update_layout(mapbox_style="carto-darkmatter", height=700, margin={"r":0,"t":0,"l":0,"b":0})
        return html.Div([html.H2("Global Geospatial Risk Map"), dcc.Graph(figure=fig)])
    if pathname == "/data":
        df = pd.read_csv('data/master_processed.csv').tail(100)
        return html.Div([html.H2("Historical Records Explorer"), dash_table.DataTable(data=df.to_dict('records'), page_size=15, style_table={'overflowX':'auto'}, style_header={'backgroundColor':'#111'}, style_cell={'backgroundColor':'#222','color':'white'})])
    return render_home()

# --- PREDICTION CALLBACK ---
@app.callback(
    [Output("risk-score-val", "children"), Output("risk-score-val", "style"),
     Output("risk-level-txt", "children"), Output("conf-val", "children"),
     Output("hist-count", "children"), Output("trend-chart", "figure"),
     Output("contribution-pie", "figure")],
    [Input("predict-btn", "n_clicks")],
    [State("loc-drop", "value"), State("type-drop", "value")]
)
def run_prediction(n, loc, d_type):
    if not loc: return dash.no_update
    
    # API Call to Backend Fusion Engine
    try:
        res = requests.post("http://localhost:5000/api/predict", json={"location": loc, "disaster_type": d_type}).json()
        
        # Trend Data from CSV
        df = pd.read_csv('data/master_processed.csv')
        loc_data = df[df['location'] == loc]
        fig_trend = px.line(loc_data, x="date", y="risk_score", title=f"Historical Volatility: {loc}", template="plotly_dark")
        fig_trend.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        
        # Weighted Fusion Visualization
        fig_pie = px.pie(names=['LSTM (40%)', 'Prophet (30%)', 'RF (30%)'], values=[40, 30, 30], hole=0.7, template="plotly_dark")
        fig_pie.update_layout(showlegend=False, paper_bgcolor='rgba(0,0,0,0)')

        return (
            f"{res['score']}%", {"color": res['color']},
            res['risk_level'], f"{res['confidence']}%",
            f"{res['historical_count']}", fig_trend, fig_pie
        )
    except Exception as e:
        return "N/A", {"color": "gray"}, "Backend Offline", "0%", "0", {}, {}

if __name__ == "__main__":
    app.run(port=8050, debug=True)