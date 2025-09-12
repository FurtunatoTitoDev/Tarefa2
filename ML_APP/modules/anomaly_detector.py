"""
Anomaly Detector Module
=======================

Detecção de anomalias usando método 3-Sigma implementado manualmente.
Conforme especificação, não utiliza bibliotecas prontas para detecção.

Classes:
    AnomalyDetector: Detecção via método 3-Sigma manual

Implementação manual completa:
- Cálculo de limites 3-Sigma do zero
- Classificação por severidade
- Análise multi-variável
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
import logging
from math import sqrt


class AnomalyDetector:
    """
    Detector de anomalias método 3-Sigma implementado manualmente.
    
    Identifica anomalias como valores > 3 desvios padrão da média.
    Aproximadamente 99.7% dos dados normais ficam em [μ-3σ, μ+3σ].
    """
    
    def __init__(self):
        """Inicializa o detector."""
        self.logger = logging.getLogger(__name__)
    
    def calculate_sigma_limits(self, data: pd.Series) -> Dict[str, float]:
        """
        Calcula limites 3-Sigma manualmente (sem bibliotecas).
        
        Args:
            data: Série de dados
            
        Returns:
            Dicionário com estatísticas e limites
        """
        try:
            # Remover valores nulos
            clean_data = data.dropna()
            
            if len(clean_data) == 0:
                self.logger.warning("Nenhum dado válido para cálculo")
                return {}
            
            # Calcular média manualmente
            n = len(clean_data)
            mean = sum(clean_data) / n
            
            # Calcular desvio padrão manualmente
            squared_diffs = [(x - mean) ** 2 for x in clean_data]
            variance = sum(squared_diffs) / (n - 1) if n > 1 else 0
            std_dev = sqrt(variance)
            
            # Limites 3-Sigma
            lower_3s = mean - 3 * std_dev
            upper_3s = mean + 3 * std_dev
            
            return {
                'mean': mean,
                'std_dev': std_dev,
                'variance': variance,
                'lower_3sigma': lower_3s,
                'upper_3sigma': upper_3s,
                'sample_size': n
            }
            
        except Exception as e:
            self.logger.error(f"Erro no cálculo 3-Sigma: {e}")
            return {}
    
    def detect_3sigma_anomalies(self, df: pd.DataFrame, 
                               column: str) -> Dict[str, Any]:
        """
        Detecta anomalias em uma variável usando 3-Sigma.
        
        Args:
            df: DataFrame com dados
            column: Nome da coluna para análise
            
        Returns:
            Resultado completo da detecção
        """
        try:
            if column not in df.columns:
                raise ValueError(f"Coluna '{column}' não encontrada")
            
            data = df[column].copy()
            
            # Calcular limites
            limits = self.calculate_sigma_limits(data)
            
            if not limits:
                return {'error': 'Falha no cálculo de limites'}
            
            # Identificar anomalias
            clean_data = data.dropna()
            
            anomaly_mask = (
                (clean_data < limits['lower_3sigma']) |
                (clean_data > limits['upper_3sigma'])
            )
            
            anomaly_indices = clean_data[anomaly_mask].index.tolist()
            anomaly_values = clean_data[anomaly_mask].values.tolist()
            
            # Calcular Z-scores das anomalias
            z_scores = []
            for value in anomaly_values:
                if limits['std_dev'] > 0:
                    z_score = (value - limits['mean']) / limits['std_dev']
                    z_scores.append(z_score)
                else:
                    z_scores.append(0.0)
            
            # Classificar por severidade
            severity_counts = {
                'mild': 0,      # 3σ ≤ |z| < 4σ
                'moderate': 0,  # 4σ ≤ |z| < 5σ  
                'severe': 0     # |z| ≥ 5σ
            }
            
            for z in z_scores:
                abs_z = abs(z)
                if 3 <= abs_z < 4:
                    severity_counts['mild'] += 1
                elif 4 <= abs_z < 5:
                    severity_counts['moderate'] += 1
                elif abs_z >= 5:
                    severity_counts['severe'] += 1
            
            # Compilar resultado
            result = {
                'variable': column,
                'limits': limits,
                'anomaly_indices': anomaly_indices,
                'anomaly_values': anomaly_values,
                'z_scores': z_scores,
                'num_anomalies': len(anomaly_indices),
                'anomaly_percentage': (len(anomaly_indices) / len(clean_data)) * 100,
                'severity_counts': severity_counts,
                'normal_count': len(clean_data) - len(anomaly_indices),
                'total_count': len(clean_data),
                'three_sigma_limit': 3 * limits['std_dev']
            }
            
            # Log resultado
            self.logger.info(f"Detecção 3σ em '{column}': "
                           f"{result['num_anomalies']} anomalias "
                           f"({result['anomaly_percentage']:.1f}%)")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Erro na detecção: {e}")
            return {'error': str(e)}
    
    def detect_multiple_variables(self, df: pd.DataFrame,
                                 variables: List[str] = None) -> Dict[str, Any]:
        """
        Detecta anomalias em múltiplas variáveis.
        
        Args:
            df: DataFrame com dados
            variables: Lista de variáveis (None = todas numéricas)
            
        Returns:
            Resultados para cada variável
        """
        try:
            # Selecionar variáveis numéricas
            if variables is None:
                variables = df.select_dtypes(include=[np.number]).columns.tolist()
            
            # Filtrar variáveis existentes
            available_vars = [var for var in variables if var in df.columns]
            
            if not available_vars:
                return {'error': 'Nenhuma variável numérica encontrada'}
            
            results = {}
            
            # Analisar cada variável
            for var in available_vars:
                var_result = self.detect_3sigma_anomalies(df, var)
                
                if 'error' not in var_result:
                    results[var] = var_result
                else:
                    self.logger.warning(f"Falha em {var}: {var_result['error']}")
            
            return results
            
        except Exception as e:
            self.logger.error(f"Erro na detecção multi-variável: {e}")
            return {'error': str(e)}
    
    def get_anomaly_details(self, df: pd.DataFrame, 
                           anomaly_result: Dict[str, Any],
                           context_columns: List[str] = None) -> pd.DataFrame:
        """
        Extrai detalhes dos registros anômalos.
        
        Args:
            df: DataFrame original
            anomaly_result: Resultado da detecção
            context_columns: Colunas adicionais para contexto
            
        Returns:
            DataFrame com detalhes das anomalias
        """
        try:
            if 'anomaly_indices' not in anomaly_result:
                return pd.DataFrame()
            
            indices = anomaly_result['anomaly_indices']
            
            if not indices:
                return pd.DataFrame()
            
            # Colunas básicas
            base_cols = ['launch_id', 'launch_date_utc', 'rocket_name', 'success']
            
            # Adicionar coluna da variável
            variable = anomaly_result.get('variable', '')
            if variable and variable in df.columns:
                base_cols.append(variable)
            
            # Adicionar colunas de contexto
            if context_columns:
                base_cols.extend([col for col in context_columns if col in df.columns])
            
            # Filtrar colunas disponíveis
            available_cols = [col for col in base_cols if col in df.columns]
            
            # Extrair dados das anomalias
            anomaly_df = df.loc[indices, available_cols].copy()
            
            # Adicionar informações da anomalia
            if variable and variable in df.columns and 'z_scores' in anomaly_result:
                z_scores = anomaly_result['z_scores']
                anomaly_df[f'{variable}_z_score'] = z_scores
                
                # Classificar severidade
                severity_labels = []
                for z in z_scores:
                    abs_z = abs(z)
                    if 3 <= abs_z < 4:
                        severity_labels.append('Leve')
                    elif 4 <= abs_z < 5:
                        severity_labels.append('Moderada')
                    elif abs_z >= 5:
                        severity_labels.append('Severa')
                    else:
                        severity_labels.append('Desconhecida')
                
                anomaly_df[f'{variable}_severity'] = severity_labels
            
            # Ordenar por severidade (z-score absoluto)
            if f'{variable}_z_score' in anomaly_df.columns:
                anomaly_df['abs_z_score'] = abs(anomaly_df[f'{variable}_z_score'])
                anomaly_df = anomaly_df.sort_values('abs_z_score', ascending=False)
                anomaly_df = anomaly_df.drop('abs_z_score', axis=1)
            
            return anomaly_df
            
        except Exception as e:
            self.logger.error(f"Erro ao extrair detalhes: {e}")
            return pd.DataFrame()
    
    def generate_anomaly_report(self, detection_results: Dict[str, Any]) -> str:
        """
        Gera relatório textual das anomalias.
        
        Args:
            detection_results: Resultados da detecção
            
        Returns:
            Relatório formatado
        """
        try:
            lines = []
            lines.append("RELATÓRIO DE DETECÇÃO DE ANOMALIAS (3-SIGMA)")
            lines.append("=" * 55)
            lines.append("")
            
            if not detection_results or 'error' in detection_results:
                return "Erro ou nenhum resultado disponível."
            
            # Resultados por variável
            for var_name, results in detection_results.items():
                if isinstance(results, dict) and 'error' not in results:
                    lines.append(f"VARIÁVEL: {var_name}")
                    lines.append(f"  Anomalias detectadas: {results['num_anomalies']}")
                    lines.append(f"  Percentual: {results['anomaly_percentage']:.1f}%")
                    lines.append(f"  Dados normais: {results['normal_count']}")
                    lines.append(f"  Total analisado: {results['total_count']}")
                    
                    # Limites
                    limits = results['limits']
                    lines.append(f"  Média: {limits['mean']:.3f}")
                    lines.append(f"  Desvio padrão: {limits['std_dev']:.3f}")
                    lines.append(f"  Limite inferior: {limits['lower_3sigma']:.3f}")
                    lines.append(f"  Limite superior: {limits['upper_3sigma']:.3f}")
                    
                    # Severidade
                    severity = results['severity_counts']
                    total_severity = sum(severity.values())
                    if total_severity > 0:
                        lines.append(f"  Severidade:")
                        lines.append(f"    Leves: {severity['mild']}")
                        lines.append(f"    Moderadas: {severity['moderate']}")
                        lines.append(f"    Severas: {severity['severe']}")
                    
                    lines.append("")
            
            # Metodologia
            lines.append("METODOLOGIA:")
            lines.append("• Método 3-Sigma implementado manualmente")
            lines.append("• Anomalia: |valor - μ| > 3σ")
            lines.append("• ~99.7% dados normais em [μ-3σ, μ+3σ]")
            lines.append("• Classificação: Leve(3-4σ), Moderada(4-5σ), Severa(≥5σ)")
            
            return "\n".join(lines)
            
        except Exception as e:
            self.logger.error(f"Erro no relatório: {e}")
            return f"Erro ao gerar relatório: {e}"