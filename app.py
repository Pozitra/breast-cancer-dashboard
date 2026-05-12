import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import kagglehub
from kagglehub import KaggleDatasetAdapter

st.set_page_config(
    page_title="Breast Cancer Wisconsin - Interaktív Dashboard",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 Breast Cancer Wisconsin (Diagnostic) – Interaktív Dashboard")
st.markdown("**Szakdolgozat vizualizáció** | Wisconsin Egyetem emlőrák diagnosztikai adathalmaz")

@st.cache_data
def load_data():
    df = kagglehub.load_dataset(
        KaggleDatasetAdapter.PANDAS,
        "uciml/breast-cancer-wisconsin-data",
        "data.csv",
    )
    if "Unnamed: 32" in df.columns:
        df = df.drop(columns=["Unnamed: 32"])
    df = df.dropna()
    df['diagnosis_label'] = df['diagnosis'].map({
        'M': 'Malignant (Rosszindulatú)',
        'B': 'Benign (Jóindulatú)'
    })
    return df

with st.spinner("Adatok betöltése..."):
    df = load_data()

st.success(f"✅ Adathalmaz betöltve: {df.shape[0]} minta, {df.shape[1]} oszlop")

col1, col2, col3 = st.columns(3)
col1.metric("Összes minta", df.shape[0])
col2.metric("Rosszindulatú (M)", int((df['diagnosis'] == 'M').sum()))
col3.metric("Jóindulatú (B)", int((df['diagnosis'] == 'B').sum()))

st.divider()

# 1. Diagnózis eloszlás
st.subheader("1. Diagnózis eloszlás")
fig1 = px.pie(df, names='diagnosis_label',
              title='Diagnózis eloszlás',
              hole=0.3,
              color_discrete_sequence=px.colors.qualitative.Set2)
fig1.update_traces(textposition='inside', textinfo='percent+label')
fig1.update_layout(height=500)
st.plotly_chart(fig1, use_container_width=True)

st.divider()

# 2. Átlagos tulajdonságok összehasonlítása
st.subheader("2. Átlagos tulajdonságok összehasonlítása")
mean_features = ['radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean']
comparison_data = df.groupby('diagnosis_label')[mean_features].mean().reset_index()

fig2 = go.Figure()
for feature in mean_features:
    fig2.add_trace(go.Bar(
        name=feature,
        x=comparison_data['diagnosis_label'],
        y=comparison_data[feature],
        text=comparison_data[feature].round(2),
        textposition='auto',
    ))
fig2.update_layout(
    title='Átlagos tulajdonságok diagnózis szerint',
    xaxis_title='Diagnózis',
    yaxis_title='Érték',
    barmode='group',
    hovermode='x unified',
    height=500
)
st.plotly_chart(fig2, use_container_width=True)

st.divider()

# 3. Scatter plot
st.subheader("3. Radius vs Area")
fig3 = px.scatter(df,
                  x='radius_mean',
                  y='area_mean',
                  color='diagnosis_label',
                  size='perimeter_mean',
                  hover_data=['texture_mean', 'smoothness_mean', 'compactness_mean'],
                  title='Radius vs Area (Méret: Perimeter)',
                  labels={'radius_mean': 'Átlagos sugár',
                         'area_mean': 'Átlagos terület',
                         'diagnosis_label': 'Diagnózis'},
                  color_discrete_sequence=['#FF6B6B', '#4ECDC4'])
fig3.update_layout(hovermode='closest', height=600)
st.plotly_chart(fig3, use_container_width=True)

st.divider()

# 4. Box plot
st.subheader("4. Tulajdonságok eloszlása diagnózis szerint")
features_to_plot = ['radius_mean', 'texture_mean', 'smoothness_mean', 'compactness_mean']
fig4 = make_subplots(rows=2, cols=2, subplot_titles=features_to_plot)
for idx, feature in enumerate(features_to_plot):
    row = idx // 2 + 1
    col = idx % 2 + 1
    for diagnosis in df['diagnosis_label'].unique():
        filtered_data = df[df['diagnosis_label'] == diagnosis][feature]
        fig4.add_trace(
            go.Box(y=filtered_data, name=diagnosis, legendgroup=diagnosis,
                   showlegend=(idx == 0)),
            row=row, col=col
        )
fig4.update_layout(
    title_text='Tulajdonságok eloszlása diagnózis szerint',
    height=700,
    showlegend=True
)
st.plotly_chart(fig4, use_container_width=True)

st.divider()

# 5. Korrelációs heatmap
st.subheader("5. Korrelációs mátrix")
mean_columns = [col for col in df.columns if 'mean' in col and col != 'diagnosis_label']
correlation_matrix = df[mean_columns].corr()
fig5 = px.imshow(correlation_matrix,
                 labels=dict(color="Korreláció"),
                 color_continuous_scale='RdBu_r',
                 aspect="auto",
                 title='Korrelációs mátrix (Mean értékek)',
                 zmin=-1, zmax=1)
fig5.update_layout(height=700)
st.plotly_chart(fig5, use_container_width=True)

st.divider()

# 6. 3D Scatter
st.subheader("6. 3D Vizualizáció")
fig6 = px.scatter_3d(df,
                     x='radius_mean',
                     y='texture_mean',
                     z='area_mean',
                     color='diagnosis_label',
                     size='perimeter_mean',
                     hover_data=['smoothness_mean', 'compactness_mean'],
                     title='3D: Radius, Texture, Area',
                     labels={'radius_mean': 'Sugár',
                            'texture_mean': 'Textúra',
                            'area_mean': 'Terület'},
                     color_discrete_sequence=['#FF6B6B', '#4ECDC4'])
fig6.update_layout(height=700)
st.plotly_chart(fig6, use_container_width=True)

st.divider()

# 7. Slider diagram
st.subheader("7. Radius és Texture értékek összehasonlítása (slider)")
df_sorted = df.sort_values('radius_mean').reset_index(drop=True)
df_sorted['index'] = df_sorted.index

fig7 = go.Figure()
fig7.add_trace(go.Bar(
    x=df_sorted['index'],
    y=df_sorted['radius_mean'],
    name='Radius Mean',
    marker_color='#FF6B6B',
    yaxis='y',
    hovertemplate='Index: %{x}<br>Radius: %{y:.2f}<extra></extra>'
))
fig7.add_trace(go.Bar(
    x=df_sorted['index'],
    y=df_sorted['texture_mean'],
    name='Texture Mean',
    marker_color='#4ECDC4',
    yaxis='y2',
    hovertemplate='Index: %{x}<br>Texture: %{y:.2f}<extra></extra>'
))
fig7.update_layout(
    title='Radius és Texture értékek összehasonlítása',
    xaxis=dict(
        title='Minta index (Radius szerint rendezve)',
        rangeslider=dict(visible=True, thickness=0.05),
        type='linear',
        range=[0, 50]
    ),
    yaxis=dict(
        title=dict(text='Radius Mean', font=dict(color='#FF6B6B')),
        tickfont=dict(color='#FF6B6B')
    ),
    yaxis2=dict(
        title=dict(text='Texture Mean', font=dict(color='#4ECDC4')),
        tickfont=dict(color='#4ECDC4'),
        overlaying='y',
        side='right'
    ),
    barmode='overlay',
    height=600,
    hovermode='x unified'
)
st.plotly_chart(fig7, use_container_width=True)

st.divider()
st.caption("Breast Cancer Wisconsin Diagnostic Dataset | Szakdolgozat vizualizáció")
