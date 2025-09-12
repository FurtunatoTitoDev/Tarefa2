"""
Data Loader Module
==================

Responsável pelo carregamento e validação dos dados do pipeline ETL.
Carrega dados exclusivamente de data/clean/ garantindo funcionamento offline.

Classes:
    DataLoader: Carrega todas as tabelas do pipeline ETL

Características:
- Funciona totalmente offline
- Validação de integridade dos dados
- Tratamento de erros robusto
- Logging detalhado
"""

import pandas as pd
import os
from pathlib import Path
from typing import Dict, Optional, Tuple
import logging


class DataLoader:
    """
    Carregador de dados do pipeline ETL SpaceX.
    
    Carrega e valida todos os arquivos CSV do diretório data/clean/
    seguindo a estrutura do data warehouse dimensional.
    """
    
    def __init__(self, data_clean_dir: str = "data/clean"):
        """
        Inicializa o carregador de dados.
        
        Args:
            data_clean_dir: Diretório contendo os arquivos CSV limpos
        """
        self.data_clean_dir = Path(data_clean_dir)
        self.logger = logging.getLogger(__name__)
        
        # Mapeamento dos arquivos esperados
        self.expected_files = {
            'fact_launches': 'fact_launches.csv',
            'dim_rocket': 'dim_rocket.csv',
            'dim_launchpad': 'dim_launchpad.csv',
            'dim_payload': 'dim_payload.csv',
            'dim_core': 'dim_core.csv',
            'bridge_launch_payload': 'bridge_launch_payload.csv',
            'bridge_launch_core': 'bridge_launch_core.csv'
        }
        
        # Colunas obrigatórias para validação
        self.required_columns = {
            'fact_launches': ['launch_id', 'launch_date_utc', 'success'],
            'dim_rocket': ['rocket_id', 'name'],
            'dim_launchpad': ['launchpad_id', 'name'],
            'dim_payload': ['payload_id'],
            'dim_core': ['core_id'],
            'bridge_launch_payload': ['launch_id', 'payload_id'],
            'bridge_launch_core': ['launch_id', 'core_id']
        }
    
    def validate_data_directory(self) -> bool:
        """
        Valida se o diretório de dados existe e contém os arquivos necessários.
        
        Returns:
            True se válido, False caso contrário
        """
        try:
            if not self.data_clean_dir.exists():
                self.logger.error(f"Diretório de dados não encontrado: {self.data_clean_dir}")
                return False
            
            missing_files = []
            for table_name, filename in self.expected_files.items():
                file_path = self.data_clean_dir / filename
                if not file_path.exists():
                    missing_files.append(filename)
            
            if missing_files:
                self.logger.error(f"Arquivos ausentes: {missing_files}")
                return False
            
            self.logger.info("Validação do diretório de dados bem-sucedida")
            return True
            
        except Exception as e:
            self.logger.error(f"Erro na validação do diretório: {e}")
            return False
    
    def load_single_table(self, table_name: str) -> Optional[pd.DataFrame]:
        """
        Carrega uma única tabela com validação.
        
        Args:
            table_name: Nome da tabela a carregar
            
        Returns:
            DataFrame carregado ou None se erro
        """
        try:
            if table_name not in self.expected_files:
                self.logger.error(f"Tabela desconhecida: {table_name}")
                return None
            
            filename = self.expected_files[table_name]
            file_path = self.data_clean_dir / filename
            
            # Carregar CSV
            df = pd.read_csv(file_path)
            
            # Validar colunas obrigatórias
            required_cols = self.required_columns.get(table_name, [])
            missing_cols = [col for col in required_cols if col not in df.columns]
            
            if missing_cols:
                self.logger.error(f"Colunas ausentes em {table_name}: {missing_cols}")
                return None
            
            # Log sucesso
            self.logger.info(f"Carregado {table_name}: {len(df)} registros, {len(df.columns)} colunas")
            
            return df
            
        except FileNotFoundError:
            self.logger.error(f"Arquivo não encontrado: {filename}")
            return None
        except pd.errors.EmptyDataError:
            self.logger.error(f"Arquivo vazio: {filename}")
            return None
        except Exception as e:
            self.logger.error(f"Erro ao carregar {table_name}: {e}")
            return None
    
    def load_all_tables(self) -> Dict[str, pd.DataFrame]:
        """
        Carrega todas as tabelas do pipeline ETL.
        
        Returns:
            Dicionário com todas as tabelas carregadas
        """
        try:
            # Validar diretório primeiro
            if not self.validate_data_directory():
                return {}
            
            tables = {}
            failed_loads = []
            
            # Carregar cada tabela
            for table_name in self.expected_files.keys():
                df = self.load_single_table(table_name)
                
                if df is not None:
                    tables[table_name] = df
                else:
                    failed_loads.append(table_name)
            
            # Log resultados
            if failed_loads:
                self.logger.warning(f"Falha ao carregar: {failed_loads}")
            
            self.logger.info(f"Carregamento concluído: {len(tables)}/{len(self.expected_files)} tabelas")
            
            return tables
            
        except Exception as e:
            self.logger.error(f"Erro crítico no carregamento: {e}")
            return {}
    
    def get_data_summary(self, tables: Dict[str, pd.DataFrame]) -> Dict[str, Dict]:
        """
        Gera resumo estatístico dos dados carregados.
        
        Args:
            tables: Dicionário de tabelas carregadas
            
        Returns:
            Resumo com estatísticas de cada tabela
        """
        summary = {}
        
        for table_name, df in tables.items():
            try:
                summary[table_name] = {
                    'rows': len(df),
                    'columns': len(df.columns),
                    'memory_usage_mb': df.memory_usage(deep=True).sum() / (1024 * 1024),
                    'null_counts': df.isnull().sum().to_dict(),
                    'data_types': df.dtypes.astype(str).to_dict()
                }
            except Exception as e:
                self.logger.error(f"Erro ao gerar resumo para {table_name}: {e}")
                summary[table_name] = {'error': str(e)}
        
        return summary
    
    def validate_data_integrity(self, tables: Dict[str, pd.DataFrame]) -> Dict[str, bool]:
        """
        Valida integridade referencial básica entre tabelas.
        
        Args:
            tables: Dicionário de tabelas carregadas
            
        Returns:
            Status de validação para cada verificação
        """
        validations = {}
        
        try:
            # Verificar se tabela principal existe
            if 'fact_launches' not in tables:
                validations['fact_launches_exists'] = False
                return validations
            
            validations['fact_launches_exists'] = True
            fact_launches = tables['fact_launches']
            
            # Validar IDs únicos na tabela de fatos
            launch_ids_unique = fact_launches['launch_id'].nunique() == len(fact_launches)
            validations['launch_ids_unique'] = launch_ids_unique
            
            # Validar referências para dimensões (se existirem)
            if 'dim_rocket' in tables:
                rocket_refs_valid = fact_launches['rocket_id'].notna().all()
                validations['rocket_references_valid'] = rocket_refs_valid
            
            if 'dim_launchpad' in tables:
                launchpad_refs_valid = fact_launches['launchpad_id'].notna().all()
                validations['launchpad_references_valid'] = launchpad_refs_valid
            
            # Validar bridges (se existirem)
            if 'bridge_launch_payload' in tables:
                bridge_payload = tables['bridge_launch_payload']
                bridge_launch_ids_valid = bridge_payload['launch_id'].isin(fact_launches['launch_id']).all()
                validations['bridge_payload_launch_ids_valid'] = bridge_launch_ids_valid
            
            if 'bridge_launch_core' in tables:
                bridge_core = tables['bridge_launch_core']
                bridge_core_ids_valid = bridge_core['launch_id'].isin(fact_launches['launch_id']).all()
                validations['bridge_core_launch_ids_valid'] = bridge_core_ids_valid
            
            # Validar datas
            if 'launch_date_utc' in fact_launches.columns:
                try:
                    pd.to_datetime(fact_launches['launch_date_utc'])
                    validations['dates_parseable'] = True
                except:
                    validations['dates_parseable'] = False
            
            # Validar valores booleanos de sucesso
            if 'success' in fact_launches.columns:
                success_valid = fact_launches['success'].dtype == bool or fact_launches['success'].isin([0, 1, True, False]).all()
                validations['success_values_valid'] = success_valid
            
        except Exception as e:
            self.logger.error(f"Erro na validação de integridade: {e}")
            validations['validation_error'] = str(e)
        
        return validations
    
    def load_with_validation(self) -> Tuple[Dict[str, pd.DataFrame], Dict[str, bool]]:
        """
        Carrega dados com validação completa.
        
        Returns:
            Tupla contendo (tabelas_carregadas, status_validações)
        """
        try:
            # Carregar dados
            tables = self.load_all_tables()
            
            if not tables:
                return {}, {'load_failed': True}
            
            # Validar integridade
            validations = self.validate_data_integrity(tables)
            
            # Log resultado final
            valid_count = sum(1 for v in validations.values() if v is True)
            total_count = len(validations)
            
            self.logger.info(f"Validação concluída: {valid_count}/{total_count} verificações passou")
            
            return tables, validations
            
        except Exception as e:
            self.logger.error(f"Erro crítico no carregamento com validação: {e}")
            return {}, {'critical_error': str(e)}