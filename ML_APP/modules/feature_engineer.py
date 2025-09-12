"""
Feature Engineer Module - CORRIGIDO
===================================

Feature engineering robusto para dados SpaceX.
Trata erros de tipos de dados e valores ausentes.

Classes:
    FeatureEngineer: Engenharia de features
"""

import pandas as pd
import numpy as np
import re
from typing import Dict, Tuple
import logging
from sklearn.preprocessing import LabelEncoder


class FeatureEngineer:
    """
    Engenheiro de features para dados SpaceX.
    
    Versão robusta que trata adequadamente:
    - Conversão de datas
    - Valores ausentes
    - Tipos de dados inconsistentes
    """
    
    def __init__(self):
        """Inicializa o engenheiro."""
        self.logger = logging.getLogger(__name__)
        self.label_encoders = {}
    
    def create_features(self, tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Pipeline principal de criação de features.
        
        Args:
            tables: Dicionário com tabelas carregadas
            
        Returns:
            DataFrame com features processadas
        """
        try:
            # Começar com tabela principal
            if 'fact_launches' not in tables:
                self.logger.error("Tabela fact_launches não encontrada")
                return pd.DataFrame()
            
            df = tables['fact_launches'].copy()
            self.logger.info(f"Iniciando com {len(df)} lançamentos")
            
            # Features temporais (com tratamento robusto)
            df = self._create_temporal_features(df)
            
            # Features categóricas
            df = self._create_categorical_features(df)
            
            # Features numéricas
            df = self._create_numeric_features(df)
            
            # Merge com outras tabelas se disponíveis
            df = self._merge_dimension_tables(df, tables)
            
            self.logger.info(f"Features criadas: {len(df.columns)} colunas")
            return df
            
        except Exception as e:
            self.logger.error(f"Erro no pipeline de features: {e}")
            return pd.DataFrame()
    
    def _create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cria features temporais com tratamento robusto."""
        try:
            if 'launch_date_utc' in df.columns:
                # Conversão segura de datas
                df['launch_date'] = pd.to_datetime(df['launch_date_utc'], errors='coerce')
                
                # Só criar features se há datas válidas
                valid_dates = df['launch_date'].notna()
                if valid_dates.any():
                    df.loc[valid_dates, 'year'] = df.loc[valid_dates, 'launch_date'].dt.year
                    df.loc[valid_dates, 'month'] = df.loc[valid_dates, 'launch_date'].dt.month
                    df.loc[valid_dates, 'quarter'] = df.loc[valid_dates, 'launch_date'].dt.quarter
                    df.loc[valid_dates, 'day_of_week'] = df.loc[valid_dates, 'launch_date'].dt.dayofweek
                    
                    # Preencher NaN com valores padrão
                    df['year'].fillna(2020, inplace=True)  # Valor padrão
                    df['month'].fillna(6, inplace=True)    # Valor padrão
                    df['quarter'].fillna(2, inplace=True)  # Valor padrão
                    df['day_of_week'].fillna(0, inplace=True)  # Valor padrão
                    
                    self.logger.info("Features temporais criadas")
                else:
                    # Se não há datas válidas, criar com valores padrão
                    df['year'] = 2020
                    df['month'] = 6
                    df['quarter'] = 2
                    df['day_of_week'] = 0
                    self.logger.warning("Nenhuma data válida - usando valores padrão")
            
            return df
            
        except Exception as e:
            self.logger.error(f"Erro nas features temporais: {e}")
            return df
    
    def _create_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cria features categóricas."""
        try:
            # Feature de sucesso (garantir que é numérica)
            if 'success' in df.columns:
                # Converter para numérico de forma segura
                df['success_numeric'] = df['success'].astype(str).map({
                    'True': 1, 'true': 1, '1': 1, '1.0': 1,
                    'False': 0, 'false': 0, '0': 0, '0.0': 0
                })
                # Preencher NaN com 0 (falha)
                df['success_numeric'] = df['success_numeric'].fillna(0).astype(int)
                df['success'] = df['success_numeric']  # Usar versão limpa
            
            # Features de foguete
            if 'rocket_id' in df.columns:
                df['has_rocket_id'] = (~df['rocket_id'].isna()).astype(int)
            
            # Features de launchpad
            if 'launchpad_id' in df.columns:
                df['has_launchpad_id'] = (~df['launchpad_id'].isna()).astype(int)
            
            return df
            
        except Exception as e:
            self.logger.error(f"Erro nas features categóricas: {e}")
            return df
    
    def _create_numeric_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cria features numéricas."""
        try:
            # Flight number
            if 'flight_number' in df.columns:
                df['flight_number_filled'] = pd.to_numeric(df['flight_number'], errors='coerce').fillna(0)
            
            # Mass (se disponível)
            if 'mass_kg' in df.columns:
                df['mass_kg_filled'] = pd.to_numeric(df['mass_kg'], errors='coerce').fillna(0)
                df['has_mass_data'] = (~df['mass_kg'].isna()).astype(int)
            
            # Cost (se disponível)
            if 'cost_per_launch_usd' in df.columns:
                df['cost_filled'] = pd.to_numeric(df['cost_per_launch_usd'], errors='coerce').fillna(0)
                df['has_cost_data'] = (~df['cost_per_launch_usd'].isna()).astype(int)
            
            return df
            
        except Exception as e:
            self.logger.error(f"Erro nas features numéricas: {e}")
            return df
    
    def _merge_dimension_tables(self, df: pd.DataFrame, tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Merge com tabelas de dimensão."""
        try:
            # Merge com dim_rocket
            if 'dim_rocket' in tables and 'rocket_id' in df.columns:
                rocket_df = tables['dim_rocket'].copy()
                if 'name' in rocket_df.columns:
                    rocket_df = rocket_df.rename(columns={'name': 'rocket_name'})
                
                df = df.merge(rocket_df, on='rocket_id', how='left')
                self.logger.info("Merge com dim_rocket realizado")
            
            # Merge com dim_launchpad
            if 'dim_launchpad' in tables and 'launchpad_id' in df.columns:
                launchpad_df = tables['dim_launchpad'].copy()
                if 'name' in launchpad_df.columns:
                    launchpad_df = launchpad_df.rename(columns={'name': 'launchpad_name'})
                
                df = df.merge(launchpad_df, on='launchpad_id', how='left')
                self.logger.info("Merge com dim_launchpad realizado")
            
            return df
            
        except Exception as e:
            self.logger.error(f"Erro no merge: {e}")
            return df
    
    def prepare_ml_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepara dados para ML com tratamento robusto.
        
        Args:
            df: DataFrame com features
            
        Returns:
            Tupla (X, y) para ML
        """
        try:
            if df.empty:
                self.logger.error("DataFrame vazio")
                return pd.DataFrame(), pd.Series()
            
            # Garantir que temos coluna target
            target_col = None
            for col in ['success', 'success_numeric']:
                if col in df.columns:
                    target_col = col
                    break
            
            if not target_col:
                self.logger.error("Coluna de target não encontrada")
                return pd.DataFrame(), pd.Series()
            
            # Separar target
            y = df[target_col].copy()
            X = df.drop(columns=[target_col]).copy()
            
            # Remover colunas não adequadas para ML
            cols_to_remove = []
            for col in X.columns:
                # Remover IDs
                if col.endswith('_id') or col.startswith('id_'):
                    cols_to_remove.append(col)
                # Remover datas
                elif 'date' in col.lower() and X[col].dtype == 'datetime64[ns]':
                    cols_to_remove.append(col)
                # Remover texto longo
                elif X[col].dtype == 'object':
                    # Verificar se é texto longo
                    try:
                        avg_length = X[col].astype(str).str.len().mean()
                        if avg_length > 20:  # Texto longo
                            cols_to_remove.append(col)
                    except:
                        cols_to_remove.append(col)
            
            X = X.drop(columns=cols_to_remove)
            self.logger.info(f"Removidas {len(cols_to_remove)} colunas inadequadas para ML")
            
            # Tratar variáveis categóricas
            categorical_cols = X.select_dtypes(include=['object']).columns
            for col in categorical_cols:
                try:
                    # Label encoding
                    le = LabelEncoder()
                    # Preencher NaN primeiro
                    X[col] = X[col].fillna('Unknown')
                    X[col] = le.fit_transform(X[col])
                    self.label_encoders[col] = le
                except Exception as e:
                    self.logger.warning(f"Erro no encoding de {col}: {e}")
                    # Remover coluna problemática
                    X = X.drop(columns=[col])
            
            # Tratar valores ausentes numéricos
            numeric_cols = X.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                if X[col].isnull().any():
                    # Usar mediana para valores ausentes
                    median_val = X[col].median()
                    if pd.isna(median_val):
                        median_val = 0  # Fallback
                    X[col] = X[col].fillna(median_val)
            
            # Garantir que y é numérico
            y = pd.to_numeric(y, errors='coerce').fillna(0).astype(int)
            
            # Verificar resultado final
            if X.empty or len(y) == 0:
                self.logger.error("Dados ML resultaram vazios após processamento")
                return pd.DataFrame(), pd.Series()
            
            if len(X) != len(y):
                self.logger.error(f"Desalinhamento: X={len(X)}, y={len(y)}")
                return pd.DataFrame(), pd.Series()
            
            self.logger.info(f"Dados ML preparados: {X.shape[0]} amostras, {X.shape[1]} features")
            self.logger.info(f"Distribuição target: {y.value_counts().to_dict()}")
            
            return X, y
            
        except Exception as e:
            self.logger.error(f"Erro na preparação ML: {e}")
            return pd.DataFrame(), pd.Series()