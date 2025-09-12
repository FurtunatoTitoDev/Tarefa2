"""
Visualizer Module - CORRIGIDO
=============================

Gerador de visualizações interativas para análise SpaceX.
Utiliza Plotly para gráficos interativos e responsivos.

Classes:
    Visualizer: Criador de visualizações
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Any
import logging


class Visualizer:
    """
    Gerador de visualizações interativas.
    
    Cria gráficos otimizados para cada tipo de análise
    com design consistente e interatividade.
    """
    
    def __init__(self):
        """Inicializa o visualizador."""
        self.logger = logging.getLogger(__name__)
        
        # Cores padrão
        self.colors = {
            'primary': '#1f77b4',
            'success': '#2ca02c',
            'failure': '#d62728', 
            'warning': '#ff7f0e',
            'info': '#17becf'
        }
    
    def create_success_distribution(self, df: pd.DataFrame) -> go.Figure:
        """
        Cria gráfico de distribuição sucessos vs falhas.
        
        Args:
            df: DataFrame com dados
            
        Returns:
            Figura Plotly
        """
        try:
            if 'success' not in df.columns:
                raise ValueError("Coluna 'success' obrigatória")
            
            # Contar sucessos/falhas
            counts = df['success'].value_counts()
            labels = ['Falha', 'Sucesso']
            values = [counts.get(False, 0), counts.get(True, 0)]
            colors = [self.colors['failure'], self.colors['success']]
            
            fig = go.Figure(data=[go.Pie(
                labels=labels,
                values=values,
                marker=dict(colors=colors),
                textinfo='label+percent+value',
                hovertemplate='<b>%{label}</b><br>Quantidade: %{value}<br>Percentual: %{percent}<extra></extra>'
            )])
            
            fig.update_layout(
                title='Distribuição de Resultados dos Lançamentos',
                height=400
            )
            
            return fig
            
        except Exception as e:
            self.logger.error(f"Erro na distribuição: {e}")
            return go.Figure()
    
    def create_temporal_evolution(self, df: pd.DataFrame) -> go.Figure:
        """
        Cria evolução temporal dos lançamentos.
        
        Args:
            df: DataFrame com dados
            
        Returns:
            Figura Plotly
        """
        try:
            if 'launch_date_utc' not in df.columns:
                return go.Figure().add_annotation(text="Coluna launch_date_utc não encontrada")
            
            # Preparar dados
            df_temp = df.copy()
            df_temp['launch_date'] = pd.to_datetime(df_temp['launch_date_utc'], errors='coerce')
            df_temp = df_temp.dropna(subset=['launch_date'])
            
            if len(df_temp) == 0:
                return go.Figure().add_annotation(text="Nenhuma data válida encontrada")
            
            # Agrupar por trimestre
            df_temp['year_quarter'] = df_temp['launch_date'].dt.to_period('Q')
            
            quarterly = df_temp.groupby('year_quarter').agg({
                'launch_id': 'count',
                'success': ['sum', 'mean']
            }).reset_index()
            
            quarterly.columns = ['quarter', 'total_launches', 'successful_launches', 'success_rate']
            quarterly['quarter_str'] = quarterly['quarter'].astype(str)
            quarterly['cumulative_success'] = quarterly['successful_launches'].cumsum()
            
            # Subplots
            fig = make_subplots(
                rows=2, cols=1,
                subplot_titles=('Lançamentos por Trimestre', 'Sucessos Acumulados'),
                vertical_spacing=0.1
            )
            
            # Barras de lançamentos
            fig.add_trace(
                go.Bar(
                    x=quarterly['quarter_str'],
                    y=quarterly['total_launches'],
                    name='Total Lançamentos',
                    marker_color=self.colors['primary']
                ),
                row=1, col=1
            )
            
            # Sucessos acumulados
            fig.add_trace(
                go.Scatter(
                    x=quarterly['quarter_str'],
                    y=quarterly['cumulative_success'],
                    mode='lines+markers',
                    name='Sucessos Acumulados',
                    line=dict(color=self.colors['success'], width=3)
                ),
                row=2, col=1
            )
            
            fig.update_layout(
                title='Evolução Temporal dos Lançamentos SpaceX',
                height=700,
                showlegend=False
            )
            
            return fig
            
        except Exception as e:
            self.logger.error(f"Erro na evolução temporal: {e}")
            return go.Figure()
    
    def create_correlation_matrix(self, df: pd.DataFrame) -> go.Figure:
        """
        Cria matriz de correlação.
        
        Args:
            df: DataFrame com dados
            
        Returns:
            Figura Plotly
        """
        try:
            numeric_df = df.select_dtypes(include=[np.number])
            
            if numeric_df.empty:
                return go.Figure().add_annotation(text="Nenhuma variável numérica")
            
            corr_matrix = numeric_df.corr()
            
            fig = go.Figure(data=go.Heatmap(
                z=corr_matrix.values,
                x=corr_matrix.columns,
                y=corr_matrix.columns,
                colorscale='RdBu',
                zmid=0,
                text=np.round(corr_matrix.values, 2),
                texttemplate='%{text}',
                hovertemplate='%{x} vs %{y}<br>Correlação: %{z:.3f}<extra></extra>'
            ))
            
            fig.update_layout(
                title='Matriz de Correlação das Variáveis Numéricas',
                height=600
            )
            
            return fig
            
        except Exception as e:
            self.logger.error(f"Erro na matriz de correlação: {e}")
            return go.Figure()
    
    def create_distribution_plot(self, df: pd.DataFrame, column: str) -> go.Figure:
        """
        Cria gráfico de distribuição para uma variável.
        
        Args:
            df: DataFrame com dados
            column: Coluna para analisar
            
        Returns:
            Figura Plotly
        """
        try:
            if column not in df.columns:
                return go.Figure().add_annotation(text=f"Coluna {column} não encontrada")
            
            data = df[column].dropna()
            
            if len(data) == 0:
                return go.Figure().add_annotation(text=f"Nenhum dado válido em {column}")
            
            # Subplots
            fig = make_subplots(
                rows=2, cols=1,
                subplot_titles=(f'Histograma - {column}', f'Boxplot - {column}'),
                vertical_spacing=0.15
            )
            
            # Histograma
            fig.add_trace(
                go.Histogram(
                    x=data,
                    nbinsx=30,
                    name='Distribuição',
                    marker_color=self.colors['primary']
                ),
                row=1, col=1
            )
            
            # Boxplot
            fig.add_trace(
                go.Box(
                    x=data,
                    name='Estatísticas',
                    marker_color=self.colors['info']
                ),
                row=2, col=1
            )
            
            fig.update_layout(
                title=f'Análise de Distribuição: {column}',
                height=600,
                showlegend=False
            )
            
            return fig
            
        except Exception as e:
            self.logger.error(f"Erro na distribuição: {e}")
            return go.Figure()
    
    def create_rocket_family_analysis(self, family_stats: pd.DataFrame) -> go.Figure:
        """
        Visualização de famílias de foguetes.
        
        Args:
            family_stats: DataFrame com estatísticas
            
        Returns:
            Figura Plotly
        """
        try:
            if family_stats.empty:
                return go.Figure().add_annotation(text="Nenhum dado de família")
            
            # Subplots
            fig = make_subplots(
                rows=1, cols=2,
                subplot_titles=('Taxa de Sucesso', 'Volume de Lançamentos'),
                specs=[[{"secondary_y": False}, {"type": "pie"}]]
            )
            
            # Taxa de sucesso
            fig.add_trace(
                go.Bar(
                    x=family_stats['rocket_family'],
                    y=family_stats['success_rate'],
                    text=family_stats['success_rate'].apply(lambda x: f'{x:.1%}'),
                    textposition='auto',
                    marker_color=self.colors['success']
                ),
                row=1, col=1
            )
            
            # Volume (pizza)
            fig.add_trace(
                go.Pie(
                    labels=family_stats['rocket_family'],
                    values=family_stats['total_launches'],
                    textinfo='label+percent'
                ),
                row=1, col=2
            )
            
            fig.update_layout(
                title='Análise das Famílias de Foguetes (Regex)',
                height=500,
                showlegend=False
            )
            
            fig.update_yaxes(tickformat='.0%', row=1, col=1)
            
            return fig
            
        except Exception as e:
            self.logger.error(f"Erro na análise de famílias: {e}")
            return go.Figure()
    
    def create_wilson_intervals_plot(self, wilson_results: pd.DataFrame) -> go.Figure:
        """
        Gráfico dos intervalos Wilson.
        
        Args:
            wilson_results: DataFrame com resultados Wilson
            
        Returns:
            Figura Plotly
        """
        try:
            if wilson_results.empty:
                return go.Figure().add_annotation(text="Nenhum resultado Wilson")
            
            # Ordenar por taxa de sucesso
            data = wilson_results.sort_values('success_rate', ascending=True)
            
            fig = go.Figure()
            
            # Para cada plataforma
            for i, (_, row) in enumerate(data.iterrows()):
                platform = row['launchpad']
                success_rate = row['success_rate']
                lower = row['wilson_lower']
                upper = row['wilson_upper']
                
                # Ponto central
                fig.add_trace(go.Scatter(
                    x=[success_rate],
                    y=[platform],
                    mode='markers',
                    marker=dict(size=12, color=self.colors['primary']),
                    name=f'{platform}: {success_rate:.1%}',
                    showlegend=False,
                    hovertemplate=f'<b>{platform}</b><br>Taxa: {success_rate:.1%}<br>IC: [{lower:.3f}, {upper:.3f}]<extra></extra>'
                ))
                
                # Linha do intervalo
                fig.add_shape(
                    type="line",
                    x0=lower, x1=upper,
                    y0=i, y1=i,
                    line=dict(color=self.colors['primary'], width=4)
                )
            
            # Linha de referência 90%
            fig.add_vline(
                x=0.9,
                line_dash="dash",
                line_color=self.colors['success'],
                annotation_text="90% Referência"
            )
            
            fig.update_layout(
                title='Intervalos de Confiança Wilson (95%)',
                xaxis_title="Taxa de Sucesso",
                yaxis_title="Plataforma",
                xaxis=dict(tickformat='.0%'),
                height=400 + len(data) * 40
            )
            
            return fig
            
        except Exception as e:
            self.logger.error(f"Erro no Wilson: {e}")
            return go.Figure()
    
    def create_anomaly_plot(self, anomaly_result: Dict[str, Any]) -> go.Figure:
        """
        Visualização das anomalias detectadas.
        
        Args:
            anomaly_result: Resultado da detecção
            
        Returns:
            Figura Plotly
        """
        try:
            if 'limits' not in anomaly_result:
                return go.Figure().add_annotation(text="Dados incompletos")
            
            limits = anomaly_result['limits']
            variable = anomaly_result.get('variable', 'Variable')
            
            fig = go.Figure()
            
            # Simular dados normais para visualização
            normal_count = anomaly_result.get('normal_count', 100)
            normal_data = np.random.normal(limits['mean'], limits['std_dev'], normal_count)
            
            # Filtrar para zona normal
            normal_mask = (normal_data >= limits['lower_3sigma']) & (normal_data <= limits['upper_3sigma'])
            normal_data = normal_data[normal_mask]
            
            if len(normal_data) > 0:
                fig.add_trace(go.Scatter(
                    x=range(len(normal_data)),
                    y=normal_data,
                    mode='markers',
                    name='Dados Normais',
                    marker=dict(color=self.colors['primary'], size=6, opacity=0.6)
                ))
            
            # Anomalias
            if 'anomaly_values' in anomaly_result and 'anomaly_indices' in anomaly_result:
                anomaly_values = anomaly_result['anomaly_values']
                anomaly_indices = anomaly_result['anomaly_indices']
                
                if len(anomaly_values) > 0:
                    fig.add_trace(go.Scatter(
                        x=anomaly_indices,
                        y=anomaly_values,
                        mode='markers',
                        name='Anomalias',
                        marker=dict(color=self.colors['failure'], size=10, symbol='x')
                    ))
            
            # Linhas de referência
            fig.add_hline(y=limits['mean'], line_dash="dash", line_color=self.colors['success'],
                         annotation_text=f"Média: {limits['mean']:.2f}")
            fig.add_hline(y=limits['upper_3sigma'], line_dash="dash", line_color=self.colors['failure'],
                         annotation_text=f"Limite Superior (+3σ)")
            fig.add_hline(y=limits['lower_3sigma'], line_dash="dash", line_color=self.colors['failure'],
                         annotation_text=f"Limite Inferior (-3σ)")
            
            # Zona normal
            fig.add_hrect(
                y0=limits['lower_3sigma'], y1=limits['upper_3sigma'],
                fillcolor=self.colors['success'], opacity=0.1,
                annotation_text="Zona Normal (±3σ)"
            )
            
            fig.update_layout(
                title=f'Detecção de Anomalias (3-Sigma): {variable}',
                xaxis_title="Índice",
                yaxis_title=variable,
                height=500
            )
            
            return fig
            
        except Exception as e:
            self.logger.error(f"Erro nas anomalias: {e}")
            return go.Figure()
    
    def create_confusion_matrix(self, cm: np.ndarray, model_name: str) -> go.Figure:
        """
        Matriz de confusão.
        
        Args:
            cm: Matriz de confusão
            model_name: Nome do modelo
            
        Returns:
            Figura Plotly
        """
        try:
            fig = go.Figure(data=go.Heatmap(
                z=cm,
                x=['Predito: Falha', 'Predito: Sucesso'],
                y=['Real: Falha', 'Real: Sucesso'],
                colorscale='Blues',
                text=cm,
                texttemplate='%{text}',
                textfont=dict(size=16, color="white"),
                hovertemplate='%{y} vs %{x}<br>Quantidade: %{z}<extra></extra>'
            ))
            
            fig.update_layout(
                title=f'Matriz de Confusão - {model_name}',
                height=400,
                width=400
            )
            
            return fig
            
        except Exception as e:
            self.logger.error(f"Erro na matriz de confusão: {e}")
            return go.Figure()
    
    def create_roc_curves(self, model_results: Dict[str, Dict[str, Any]]) -> go.Figure:
        """
        Curvas ROC de múltiplos modelos.
        
        Args:
            model_results: Resultados dos modelos
            
        Returns:
            Figura Plotly
        """
        try:
            fig = go.Figure()
            
            colors = [self.colors['primary'], self.colors['success'], self.colors['warning']]
            color_idx = 0
            
            for model_name, results in model_results.items():
                if 'roc_data' in results and 'auc' in results:
                    roc_data = results['roc_data']
                    auc = results['auc']
                    
                    fig.add_trace(go.Scatter(
                        x=roc_data['fpr'],
                        y=roc_data['tpr'],
                        mode='lines',
                        name=f'{model_name} (AUC = {auc:.3f})',
                        line=dict(color=colors[color_idx % len(colors)], width=3)
                    ))
                    
                    color_idx += 1
            
            # Linha diagonal
            fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1],
                mode='lines',
                name='Classificador Aleatório',
                line=dict(dash='dash', color='gray')
            ))
            
            fig.update_layout(
                title='Curvas ROC - Comparação de Modelos',
                xaxis_title='Taxa de Falsos Positivos',
                yaxis_title='Taxa de Verdadeiros Positivos',
                height=500
            )
            
            return fig
            
        except Exception as e:
            self.logger.error(f"Erro nas curvas ROC: {e}")
            return go.Figure()


# Testagem básica se executado diretamente
if __name__ == "__main__":
    print("Visualizer module - Teste de sintaxe OK")
    viz = Visualizer()
    print(f"Cores disponíveis: {viz.colors}")