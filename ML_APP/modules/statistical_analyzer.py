"""
Statistical Analyzer Module
===========================

Análises estatísticas específicas incluindo Intervalo de Confiança Wilson
implementado manualmente conforme especificação do projeto.

Classes:
    StatisticalAnalyzer: Análises estatísticas completas

Implementações manuais:
- Intervalo de Confiança Wilson (95%)
- Classificação regex de famílias de foguetes
- Análises comparativas de performance
"""

import pandas as pd
import numpy as np
import re
from typing import Dict, List, Tuple, Any
import logging
from math import sqrt


class StatisticalAnalyzer:
    """
    Analisador estatístico para dados SpaceX.
    
    Implementa análises estatísticas específicas do projeto
    com foco em confiabilidade e classificação de dados.
    """
    
    def __init__(self):
        """Inicializa o analisador."""
        self.logger = logging.getLogger(__name__)
        
        # Patterns regex para famílias de foguetes (implementação manual)
        self.rocket_patterns = {
            'Falcon 1': r'^Falcon\s*1\b',
            'Falcon 9': r'^Falcon\s*9\b',
            'Falcon Heavy': r'^Falcon\s*Heavy\b',
            'Starship': r'^(Starship|SN\d+)\b',
            'Dragon': r'^Dragon\b',
            'Atlas': r'^Atlas\b',
            'Delta': r'^Delta\b',
            'Antares': r'^Antares\b'
        }
    
    def wilson_confidence_interval(self, successes: int, total: int,
                                 confidence: float = 0.95) -> Tuple[float, float]:
        """
        Implementação manual do Intervalo de Confiança Wilson.
        
        Fórmula implementada manualmente:
        IC = (p̂ + z²/2n ± z√[p̂(1-p̂)/n + z²/4n²]) / (1 + z²/n)
        
        Args:
            successes: Número de sucessos
            total: Total de tentativas  
            confidence: Nível de confiança (0.95 = 95%)
            
        Returns:
            Tupla (limite_inferior, limite_superior)
        """
        try:
            if total == 0:
                self.logger.warning("Total zero - retornando (0, 0)")
                return 0.0, 0.0
            
            # Z-scores para diferentes níveis de confiança
            z_values = {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}
            z = z_values.get(confidence, 1.96)
            
            # Proporção amostral
            p = successes / total
            n = total
            
            # Componentes da fórmula Wilson (implementação manual)
            z_squared = z * z
            
            # Denominador
            denominator = 1 + z_squared / n
            
            # Centro ajustado
            center = (p + z_squared / (2 * n)) / denominator
            
            # Margem de erro
            p_complement = 1 - p
            variance_term = (p * p_complement / n) + (z_squared / (4 * n * n))
            margin = (z * sqrt(variance_term)) / denominator
            
            # Limites finais
            lower = max(0.0, center - margin)
            upper = min(1.0, center + margin)
            
            self.logger.debug(f"Wilson IC: p={p:.3f}, IC=[{lower:.3f}, {upper:.3f}]")
            
            return lower, upper
            
        except Exception as e:
            self.logger.error(f"Erro no cálculo Wilson: {e}")
            return 0.0, 0.0
    
    def analyze_launchpad_reliability(self, df: pd.DataFrame,
                                    min_launches: int = 3) -> pd.DataFrame:
        """
        Análise de confiabilidade das plataformas usando IC Wilson.
        
        Args:
            df: DataFrame com dados de lançamentos
            min_launches: Mínimo de lançamentos para análise
            
        Returns:
            DataFrame com análise completa
        """
        try:
            if 'launchpad_name' not in df.columns or 'success' not in df.columns:
                raise ValueError("Colunas obrigatórias: launchpad_name, success")
            
            # Agrupar por plataforma
            stats = df.groupby('launchpad_name').agg({
                'launch_id': 'count',
                'success': ['sum', 'mean']
            }).reset_index()
            
            stats.columns = ['launchpad', 'total_launches', 'successful_launches', 'success_rate']
            
            # Filtrar por mínimo de lançamentos
            stats = stats[stats['total_launches'] >= min_launches].copy()
            
            if len(stats) == 0:
                self.logger.warning(f"Nenhuma plataforma com >= {min_launches} lançamentos")
                return pd.DataFrame()
            
            # Calcular intervalos Wilson
            wilson_results = []
            
            for _, row in stats.iterrows():
                successes = int(row['successful_launches'])
                total = int(row['total_launches'])
                
                lower, upper = self.wilson_confidence_interval(successes, total)
                
                wilson_results.append({
                    'wilson_lower': lower,
                    'wilson_upper': upper,
                    'wilson_width': upper - lower
                })
            
            wilson_df = pd.DataFrame(wilson_results)
            result = pd.concat([stats.reset_index(drop=True), wilson_df], axis=1)
            
            # Adicionar classificação de confiabilidade
            result['reliability_status'] = result.apply(
                self._classify_reliability, axis=1
            )
            
            # Ordenar por taxa de sucesso
            result = result.sort_values('success_rate', ascending=False)
            
            self.logger.info(f"Análise de confiabilidade: {len(result)} plataformas")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Erro na análise de confiabilidade: {e}")
            return pd.DataFrame()
    
    def _classify_reliability(self, row: pd.Series) -> str:
        """
        Classifica confiabilidade baseada no IC Wilson.
        
        Args:
            row: Linha com dados da plataforma
            
        Returns:
            Classificação de confiabilidade
        """
        try:
            wilson_lower = row.get('wilson_lower', 0)
            success_rate = row.get('success_rate', 0)
            
            if wilson_lower > 0.9:
                return 'EXCELENTE'  # Limite inferior > 90%
            elif success_rate > 0.9:
                return 'BOM'        # Taxa pontual > 90%
            elif success_rate > 0.8:
                return 'MODERADO'   # Taxa pontual > 80%
            elif success_rate > 0.6:
                return 'REGULAR'    # Taxa pontual > 60%
            else:
                return 'NECESSITA_MELHORIA'
                
        except Exception:
            return 'INDETERMINADO'
    
    def classify_rocket_family(self, rocket_name: str) -> str:
        """
        Classifica foguete em família usando regex manual.
        
        Args:
            rocket_name: Nome do foguete
            
        Returns:
            Família do foguete
        """
        if pd.isna(rocket_name) or str(rocket_name).strip() == '':
            return 'Unknown'
        
        rocket_str = str(rocket_name).strip()
        
        # Aplicar patterns em ordem de prioridade
        for family, pattern in self.rocket_patterns.items():
            if re.search(pattern, rocket_str, re.IGNORECASE):
                return family
        
        # Fallback: primeira palavra
        words = rocket_str.split()
        return words[0].title() if words else 'Unknown'
    
    def analyze_rocket_families(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Análise completa das famílias de foguetes.
        
        Args:
            df: DataFrame com dados de lançamentos
            
        Returns:
            DataFrame com estatísticas por família
        """
        try:
            if 'rocket_name' not in df.columns:
                raise ValueError("Coluna rocket_name obrigatória")
            
            # Aplicar classificação regex
            df_families = df.copy()
            df_families['rocket_family'] = df_families['rocket_name'].apply(
                self.classify_rocket_family
            )
            
            # Log do mapeamento
            mappings = df_families[['rocket_name', 'rocket_family']].drop_duplicates()
            self.logger.info("Mapeamento regex aplicado:")
            for _, row in mappings.iterrows():
                self.logger.info(f"  '{row['rocket_name']}' -> '{row['rocket_family']}'")
            
            # Estatísticas por família
            family_stats = df_families.groupby('rocket_family').agg({
                'launch_id': 'count',
                'success': ['sum', 'mean']
            }).reset_index()
            
            family_stats.columns = ['rocket_family', 'total_launches', 'successful_launches', 'success_rate']
            family_stats = family_stats.sort_values('success_rate', ascending=False)
            
            # Intervalos Wilson para famílias com dados suficientes
            wilson_data = []
            for _, row in family_stats.iterrows():
                successes = int(row['successful_launches'])
                total = int(row['total_launches'])
                
                if total >= 3:  # Mínimo para IC confiável
                    lower, upper = self.wilson_confidence_interval(successes, total)
                    wilson_data.append({
                        'wilson_lower': lower,
                        'wilson_upper': upper,
                        'wilson_width': upper - lower
                    })
                else:
                    wilson_data.append({
                        'wilson_lower': np.nan,
                        'wilson_upper': np.nan,
                        'wilson_width': np.nan
                    })
            
            wilson_df = pd.DataFrame(wilson_data)
            result = pd.concat([family_stats.reset_index(drop=True), wilson_df], axis=1)
            
            self.logger.info(f"Análise de famílias: {len(result)} famílias")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Erro na análise de famílias: {e}")
            return pd.DataFrame()
    
    def get_rocket_patterns(self) -> Dict[str, str]:
        """
        Retorna patterns regex documentados.
        
        Returns:
            Dicionário com patterns regex
        """
        return self.rocket_patterns.copy()
    
    def analyze_temporal_trends(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Análise de tendências temporais.
        
        Args:
            df: DataFrame com dados
            
        Returns:
            Análise temporal completa
        """
        try:
            if 'launch_date_utc' not in df.columns:
                raise ValueError("Coluna launch_date_utc obrigatória")
            
            # Converter datas
            df_temporal = df.copy()
            df_temporal['launch_date'] = pd.to_datetime(
                df_temporal['launch_date_utc'], errors='coerce'
            )
            df_temporal = df_temporal.dropna(subset=['launch_date'])
            
            if len(df_temporal) == 0:
                return {'error': 'Nenhuma data válida'}
            
            # Criar períodos
            df_temporal['year_quarter'] = df_temporal['launch_date'].dt.to_period('Q')
            
            # Estatísticas por trimestre
            quarterly = df_temporal.groupby('year_quarter').agg({
                'launch_id': 'count',
                'success': ['sum', 'mean']
            }).reset_index()
            
            quarterly.columns = ['quarter', 'total_launches', 'successful_launches', 'success_rate']
            quarterly['cumulative_success'] = quarterly['successful_launches'].cumsum()
            
            # Análise de tendência
            if len(quarterly) >= 6:
                recent = quarterly.tail(3)['success_rate'].mean()
                early = quarterly.head(3)['success_rate'].mean()
                trend = 'MELHORIA' if recent > early else 'DECLÍNIO'
            else:
                trend = 'DADOS_INSUFICIENTES'
            
            analysis = {
                'quarterly_data': quarterly.to_dict('records'),
                'period_summary': {
                    'start_date': df_temporal['launch_date'].min(),
                    'end_date': df_temporal['launch_date'].max(),
                    'total_quarters': len(quarterly)
                },
                'trend_analysis': {
                    'overall_trend': trend,
                    'peak_quarter': quarterly.loc[quarterly['success_rate'].idxmax()].to_dict() if len(quarterly) > 0 else None
                }
            }
            
            self.logger.info(f"Análise temporal: {len(quarterly)} trimestres, tendência: {trend}")
            
            return analysis
            
        except Exception as e:
            self.logger.error(f"Erro na análise temporal: {e}")
            return {'error': str(e)}
    
    def compare_groups(self, df: pd.DataFrame, group_column: str) -> Dict[str, Any]:
        """
        Compara taxas de sucesso entre grupos.
        
        Args:
            df: DataFrame com dados
            group_column: Coluna para agrupamento
            
        Returns:
            Análise comparativa
        """
        try:
            if group_column not in df.columns or 'success' not in df.columns:
                raise ValueError(f"Colunas obrigatórias: {group_column}, success")
            
            # Estatísticas por grupo
            group_stats = df.groupby(group_column).agg({
                'launch_id': 'count',
                'success': ['sum', 'mean']
            }).reset_index()
            
            group_stats.columns = ['group', 'total_launches', 'successful_launches', 'success_rate']
            
            # Intervalos Wilson
            wilson_data = []
            for _, row in group_stats.iterrows():
                lower, upper = self.wilson_confidence_interval(
                    int(row['successful_launches']),
                    int(row['total_launches'])
                )
                wilson_data.append({
                    'wilson_lower': lower,
                    'wilson_upper': upper
                })
            
            wilson_df = pd.DataFrame(wilson_data)
            result = pd.concat([group_stats.reset_index(drop=True), wilson_df], axis=1)
            
            # Ordenar por performance
            result = result.sort_values('success_rate', ascending=False)
            
            # Análise
            analysis = {
                'group_column': group_column,
                'total_groups': len(result),
                'best_group': result.iloc[0]['group'] if len(result) > 0 else None,
                'detailed_results': result.to_dict('records')
            }
            
            return analysis
            
        except Exception as e:
            self.logger.error(f"Erro na comparação: {e}")
            return {'error': str(e)}