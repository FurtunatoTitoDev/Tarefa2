#!/usr/bin/env python3
"""
SpaceX ML Application - Aplicação Principal
============================================

Aplicação completa de Machine Learning para predição de sucesso SpaceX.
Estrutura organizada em ML_APP/ para evitar conflitos.

Execução:
    cd Tarefa2/ML_APP
    python run_ml_app.py

Autor: SpaceX Analytics Team
Versão: 1.0.0
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys
import os
from pathlib import Path
import warnings
import json
from datetime import datetime

# Configuração inicial
warnings.filterwarnings('ignore')

# Configurar path para módulos
current_dir = Path(__file__).parent
modules_dir = current_dir / "modules"

if str(modules_dir) not in sys.path:
    sys.path.insert(0, str(modules_dir))

# Configuração Streamlit
st.set_page_config(
    page_title="SpaceX ML Predictor",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Verificar estrutura de arquivos
def verify_file_structure():
    """Verifica se todos os arquivos necessários existem."""
    required_files = [
        'modules/data_loader.py',
        'modules/feature_engineer.py', 
        'modules/ml_trainer.py',
        'modules/ml_evaluator.py',
        'modules/anomaly_detector.py',
        'modules/statistical_analyzer.py',
        'modules/visualizer.py',
        'modules/config.py',
        'modules/logger.py'
    ]
    
    missing_files = []
    for file_path in required_files:
        if not (current_dir / file_path).exists():
            missing_files.append(file_path)
    
    return missing_files

class SpaceXMLApp:
    """Aplicação principal de ML SpaceX."""
    
    def __init__(self):
        """Inicializa a aplicação."""
        self.setup_session_state()
        self.load_modules()
    
    def setup_session_state(self):
        """Configura estado da sessão."""
        if 'data_loaded' not in st.session_state:
            st.session_state.data_loaded = False
        if 'models_trained' not in st.session_state:
            st.session_state.models_trained = False
    
    def load_modules(self):
        """Carrega módulos necessários."""
        try:
            # Importar módulos com nomes corretos
            from data_loader import DataLoader
            from feature_engineer import FeatureEngineer  
            from ml_trainer import MLTrainer
            from ml_evaluator import MLEvaluator
            from anomaly_detector import AnomalyDetector
            from statistical_analyzer import StatisticalAnalyzer
            from visualizer import Visualizer
            from config import Config
            from logger import Logger
            
            # Inicializar componentes
            self.config = Config()
            self.logger = Logger().get_logger(__name__)
            self.data_loader = DataLoader()
            self.feature_engineer = FeatureEngineer()
            self.ml_trainer = MLTrainer()
            self.ml_evaluator = MLEvaluator()
            self.anomaly_detector = AnomalyDetector()
            self.statistical_analyzer = StatisticalAnalyzer()
            self.visualizer = Visualizer()
            
            self.modules_loaded = True
            
        except ImportError as e:
            st.error(f"Erro ao carregar módulos: {e}")
            missing_files = verify_file_structure()
            if missing_files:
                st.error("Arquivos ausentes:")
                for file in missing_files:
                    st.write(f"- {file}")
            self.modules_loaded = False
    
    def render_header(self):
        """Renderiza cabeçalho."""
        st.title("🚀 SpaceX Launch Success Predictor")
        st.markdown("### Aplicação ML - Funcionamento 100% Offline")
        
        # Status do sistema
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if (Path("../data/clean")).exists():
                st.success("✅ Dados ETL")
            else:
                st.error("❌ Dados ETL não encontrados")
        
        with col2:
            if self.modules_loaded:
                st.success("✅ Módulos ML")
            else:
                st.error("❌ Erro nos módulos")
        
        with col3:
            if st.session_state.data_loaded:
                st.success("✅ Dados carregados")
            else:
                st.warning("⏳ Aguardando")
    
    def render_sidebar(self):
        """Renderiza barra lateral."""
        st.sidebar.title("🎯 Navegação ML")
        
        # Status
        if st.session_state.data_loaded:
            df = st.session_state.features_df
            st.sidebar.metric("Lançamentos", len(df))
            if 'success' in df.columns:
                rate = df['success'].mean()
                st.sidebar.metric("Taxa Sucesso", f"{rate:.1%}")
        else:
            st.sidebar.metric("Lançamentos", "N/A")
            st.sidebar.metric("Taxa Sucesso", "N/A")
        
        st.sidebar.markdown("---")
        
        # Páginas
        pages = [
            "🏠 Visão Geral",
            "📊 Análise Exploratória",
            "🚀 Famílias Foguetes (Regex)",
            "🏢 Plataformas (IC Wilson)",
            "⚠️ Anomalias (3-Sigma)",
            "🤖 Machine Learning",
            "📋 Dados & Qualidade"
        ]
        
        selected = st.sidebar.selectbox("Página:", pages)
        
        st.sidebar.markdown("---")
        
        # Ações
        if not st.session_state.data_loaded:
            if st.sidebar.button("🔄 Carregar Dados"):
                self.load_data()
        
        if st.session_state.data_loaded and not st.session_state.models_trained:
            if st.sidebar.button("🚀 Treinar Modelos"):
                self.train_models()
        
        return selected
    
    def load_data(self):
        """Carrega dados do pipeline ETL."""
        try:
            with st.spinner("Carregando dados..."):
                # Carregar tabelas
                tables = self.data_loader.load_all_tables()
                
                if not tables or 'fact_launches' not in tables:
                    st.error("Falha no carregamento. Execute pipeline ETL primeiro.")
                    return
                
                # Feature engineering
                features_df = self.feature_engineer.create_features(tables)
                
                if features_df.empty:
                    st.error("Falha na criação de features")
                    return
                
                # Armazenar
                st.session_state.raw_tables = tables
                st.session_state.features_df = features_df
                st.session_state.data_loaded = True
                
                st.success(f"✅ {len(features_df)} lançamentos carregados!")
                st.rerun()
                
        except Exception as e:
            st.error(f"Erro: {e}")
    
    def train_models(self):
        """Treina modelos ML."""
        try:
            with st.spinner("Treinando modelos ML..."):
                df = st.session_state.features_df
                
                # Preparar dados
                X, y = self.feature_engineer.prepare_ml_data(df)
                
                # Split 70/15/15
                splits = self.ml_trainer.split_data(X, y)
                
                # Treinar modelos
                models = self.ml_trainer.train_all_models(splits)
                
                # Avaliar
                results = self.ml_evaluator.evaluate_all_models(models, splits)
                
                # Armazenar
                st.session_state.ml_models = models
                st.session_state.ml_results = results
                st.session_state.ml_splits = splits
                st.session_state.models_trained = True
                
                st.success("Modelos treinados com sucesso!")
                
                # Mostrar resultados
                for name, metrics in results.items():
                    acc = metrics.get('accuracy', 0)
                    f1 = metrics.get('f1', 0)
                    st.success(f"{name}: Acc={acc:.3f}, F1={f1:.3f}")
                    
                st.rerun()
                    
        except Exception as e:
            st.error(f"Erro no treinamento: {e}")
            
        
    def render_overview_page(self):
        """Página visão geral."""
        st.header("🏠 Visão Geral")
        
        if not st.session_state.data_loaded:
            st.warning("Carregue os dados primeiro.")
            return
        
        df = st.session_state.features_df
        
        # DEBUG: Mostrar colunas disponíveis
        st.write("DEBUG - Colunas disponíveis:", list(df.columns))
        
        # Métricas
        col1, col2, col3, col4 = st.columns(4)
        
        total = len(df)
        successes = df['success'].sum() if 'success' in df.columns else 0
        rate = successes / total if total > 0 else 0
        
        # Usar nome correto da coluna de foguete
        rocket_col = None
        for col in df.columns:
            if 'rocket' in col.lower() and 'name' in col.lower():
                rocket_col = col
                break
        
        rockets = df[rocket_col].nunique() if rocket_col else 0
        
        col1.metric("Total Lançamentos", total)
        col2.metric("Sucessos", successes)
        col3.metric("Taxa Sucesso", f"{rate:.1%}")
        col4.metric("Foguetes Únicos", rockets if rocket_col else "N/A")
        
    def render_eda_page(self):
        """Página análise exploratória."""
        st.header("📊 Análise Exploratória")
        
        if not st.session_state.data_loaded:
            st.warning("Carregue os dados primeiro.")
            return
        
        df = st.session_state.features_df
        
        # Correlações
        st.subheader("🔗 Correlações")
        fig_corr = self.visualizer.create_correlation_matrix(df)
        st.plotly_chart(fig_corr, use_container_width=True)
        
        # Distribuições
        st.subheader("📈 Distribuições")
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            col = st.selectbox("Variável:", numeric_cols)
            fig_dist = self.visualizer.create_distribution_plot(df, col)
            st.plotly_chart(fig_dist, use_container_width=True)
    
    def render_rocket_families_page(self):
        """Página famílias de foguetes."""
        st.header("🚀 Famílias de Foguetes (Regex)")
        
        if not st.session_state.data_loaded:
            st.warning("Carregue os dados primeiro.")
            return
        
        df = st.session_state.features_df
        
        # Padrões regex
        st.subheader("🔍 Padrões Regex Implementados")
        patterns = self.statistical_analyzer.get_rocket_patterns()
        pattern_df = pd.DataFrame([
            {'Família': k, 'Pattern': v} for k, v in patterns.items()
        ])
        st.dataframe(pattern_df)
        
        # Análise
        family_stats = self.statistical_analyzer.analyze_rocket_families(df)
        if not family_stats.empty:
            st.subheader("📊 Estatísticas por Família")
            st.dataframe(family_stats)
            
            fig = self.visualizer.create_rocket_family_analysis(family_stats)
            st.plotly_chart(fig, use_container_width=True)
    
    def render_launchpads_page(self):
        """Página plataformas Wilson."""
        st.header("🏢 Plataformas - IC Wilson 95%")
        
        if not st.session_state.data_loaded:
            st.warning("Carregue os dados primeiro.")
            return
        
        df = st.session_state.features_df
        
        # Fórmula Wilson
        st.subheader("📐 Fórmula Wilson (Manual)")
        st.latex(r'''
        IC_{Wilson} = \frac{\hat{p} + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}
        ''')
        
        # Análise
        wilson_results = self.statistical_analyzer.analyze_launchpad_reliability(df)
        if not wilson_results.empty:
            st.subheader("📈 Resultados")
            st.dataframe(wilson_results)
            
            fig = self.visualizer.create_wilson_intervals_plot(wilson_results)
            st.plotly_chart(fig, use_container_width=True)
    
    def render_anomalies_page(self):
        """Página anomalias 3-Sigma."""
        st.header("⚠️ Anomalias (3-Sigma Manual)")
        
        if not st.session_state.data_loaded:
            st.warning("Carregue os dados primeiro.")
            return
        
        df = st.session_state.features_df
        
        # Metodologia
        st.subheader("🔬 Método 3-Sigma")
        st.write("**Princípio:** Anomalia se |valor - μ| > 3σ")
        st.write("**Implementação:** Manual, sem bibliotecas externas")
        
        # Análise
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            col = st.selectbox("Variável:", numeric_cols)
            
            result = self.anomaly_detector.detect_3sigma_anomalies(df, col)
            if 'error' not in result:
                # Métricas
                col1, col2, col3 = st.columns(3)
                col1.metric("Anomalias", result['num_anomalies'])
                col2.metric("Percentual", f"{result['anomaly_percentage']:.1f}%")
                col3.metric("Dados Normais", result['normal_count'])
                
                # Visualização
                fig = self.visualizer.create_anomaly_plot(result)
                st.plotly_chart(fig, use_container_width=True)
                
                # Detalhes
                if result['num_anomalies'] > 0:
                    st.subheader("🔍 Detalhes das Anomalias")
                    details = self.anomaly_detector.get_anomaly_details(df, result)
                    if not details.empty:
                        st.dataframe(details)
    
    def render_ml_page(self):
        """Página Machine Learning."""
        st.header("🤖 Machine Learning")
        
        if not st.session_state.data_loaded:
            st.warning("Carregue os dados primeiro.")
            return
        
        if not st.session_state.models_trained:
            st.info("**Treine os modelos usando a barra lateral.**")
            st.write("**Modelos:** Regressão Logística + Random Forest")
            st.write("**Split:** 70% treino, 15% validação, 15% teste")
            return
        
        results = st.session_state.ml_results
        
        # Verificar se há resultados válidos
        if not results or len(results) == 0:
            st.error("Nenhum resultado de modelo disponível")
            return
        
        # Comparação
        st.subheader("📊 Comparação de Modelos")
        comparison = []
        for name, metrics in results.items():
            comparison.append({
                'Modelo': name,
                'Acurácia': f"{metrics.get('accuracy', 0):.3f}",
                'Precisão': f"{metrics.get('precision', 0):.3f}",
                'Recall': f"{metrics.get('recall', 0):.3f}",
                'F1-Score': f"{metrics.get('f1', 0):.3f}"
            })
        st.dataframe(comparison)
        
        # Matrizes de confusão - COM VALIDAÇÃO
        st.subheader("🔢 Matrizes de Confusão")
        
        if len(results) > 0:  # Verificar antes de criar colunas
            # Limitar número de colunas (máximo 4 para layout)
            max_cols = min(len(results), 4)
            cols = st.columns(max_cols)
            
            for i, (name, metrics) in enumerate(results.items()):
                col_idx = i % max_cols  # Distribuir entre colunas disponíveis
                with cols[col_idx]:
                    if 'confusion_matrix' in metrics:
                        fig = self.visualizer.create_confusion_matrix(
                            metrics['confusion_matrix'], name
                        )
                        st.plotly_chart(fig, use_container_width=True)
        
        # Curvas ROC
        if any('roc_data' in m for m in results.values()):
            st.subheader("📈 Curvas ROC")
            fig_roc = self.visualizer.create_roc_curves(results)
            st.plotly_chart(fig_roc, use_container_width=True)
        
        # Desbalanceamento
        if results:  # Verificar se há resultados
            first_result = list(results.values())[0]
            if first_result.get('is_imbalanced', False):
                st.warning("⚠️ Dataset desbalanceado: Precisão/Recall > Acurácia")
        
    def render_quality_page(self):
        """Página qualidade dos dados."""
        st.header("📋 Dados & Qualidade")
        
        # Relatório ETL
        quality_path = Path("../data/out/quality_report.json")
        if quality_path.exists():
            with open(quality_path) as f:
                report = json.load(f)
            
            st.subheader("📊 Relatório Pipeline ETL")
            col1, col2, col3 = st.columns(3)
            col1.metric("Processados", report.get('total_records', 'N/A'))
            col2.metric("Aprovação", f"{report.get('pass_rate', 0)*100:.1f}%")
            col3.metric("Rejeições", report.get('rejected_records', 'N/A'))
            
            # Download
            st.download_button(
                "📥 Download Relatório",
                json.dumps(report, indent=2),
                f"quality_report_{datetime.now().strftime('%Y%m%d')}.json"
            )
        else:
            st.warning("Relatório de qualidade não encontrado.")
        
        # Dados atuais
        if st.session_state.data_loaded:
            df = st.session_state.features_df
            st.subheader("📈 Dados Carregados")
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Registros", len(df))
            col2.metric("Colunas", len(df.columns))
            col3.metric("Nulos", df.isnull().sum().sum())
            
            # Download dados
            csv = df.to_csv(index=False)
            st.download_button(
                "📥 Download Dataset",
                csv,
                f"spacex_ml_{datetime.now().strftime('%Y%m%d')}.csv"
            )
    
    def run(self):
        """Executa aplicação principal."""
        if not self.modules_loaded:
            st.error("Módulos não carregados. Verifique estrutura de arquivos.")
            return
        
        self.render_header()
        page = self.render_sidebar()
        
        if page == "🏠 Visão Geral":
            self.render_overview_page()
        elif page == "📊 Análise Exploratória":
            self.render_eda_page()
        elif page == "🚀 Famílias Foguetes (Regex)":
            self.render_rocket_families_page()
        elif page == "🏢 Plataformas (IC Wilson)":
            self.render_launchpads_page()
        elif page == "⚠️ Anomalias (3-Sigma)":
            self.render_anomalies_page()
        elif page == "🤖 Machine Learning":
            self.render_ml_page()
        elif page == "📋 Dados & Qualidade":
            self.render_quality_page()


def main():
    """Função principal."""
    # Usar caminho absoluto baseado na estrutura confirmada
    data_path = Path(r"C:\Users\Furtunato Tito\Pictures\Tarefa2\data\clean")
    
    # Verificar se diretório existe
    if not data_path.exists():
        st.error(f"Diretório não encontrado: {data_path}")
        st.info("Verifique se os dados estão em C:\\Users\\Furtunato Tito\\Pictures\\Tarefa2\\data\\clean\\")
        return
    
    # Verificar arquivos essenciais
    required_files = [
        'fact_launches.csv',
        'dim_rocket.csv', 
        'dim_launchpad.csv',
        'dim_payload.csv'
    ]
    
    missing_files = []
    for filename in required_files:
        if not (data_path / filename).exists():
            missing_files.append(filename)
    
    if missing_files:
        st.error(f"Arquivos ausentes: {', '.join(missing_files)}")
        available_files = list(data_path.glob('*.csv'))
        st.info(f"Arquivos disponíveis: {[f.name for f in available_files]}")
        return
    
    st.success(f"Dados OK: {len(list(data_path.glob('*.csv')))} arquivos encontrados")
    
    # Executar aplicação
    try:
        app = SpaceXMLApp()
        app.run()
    except Exception as e:
        st.error(f"Erro ao inicializar aplicação: {e}")
        st.exception(e)  # Mostra stack trace completo

if __name__ == "__main__":
    main()