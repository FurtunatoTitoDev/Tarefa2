"""
Config Module
=============

Configurações centralizadas da aplicação ML.
Gerencia caminhos, parâmetros e configurações globais.

Classes:
    Config: Configurações da aplicação
"""

import os
from pathlib import Path
from typing import Dict, Any


class Config:
    """
    Configurações centralizadas da aplicação ML SpaceX.
    
    Define todos os parâmetros, caminhos e configurações
    necessárias para funcionamento offline.
    """
    
    def __init__(self):
        """Inicializa configurações padrão."""
        # Diretórios base (relativos ao projeto)
        self.PROJECT_ROOT = Path.cwd().parent  # ML_APP está em subpasta
        self.DATA_CLEAN_DIR = self.PROJECT_ROOT / "data" / "clean"
        self.DATA_OUT_DIR = self.PROJECT_ROOT / "data" / "out"
        
        # Arquivos específicos
        self.QUALITY_REPORT_FILE = self.DATA_OUT_DIR / "quality_report.json"
        
        # Configurações ML
        self.ML_RANDOM_STATE = 42
        self.ML_TRAIN_SIZE = 0.70    # 70% treino
        self.ML_VAL_SIZE = 0.15      # 15% validação  
        self.ML_TEST_SIZE = 0.15     # 15% teste
        self.ML_CV_FOLDS = 5
        
        # Configurações estatísticas
        self.CONFIDENCE_LEVEL = 0.95
        self.MIN_LAUNCHES_ANALYSIS = 3
        self.ANOMALY_SIGMA_THRESHOLD = 3.0
        
        # Arquivos CSV esperados
        self.EXPECTED_CSV_FILES = {
            'fact_launches': 'fact_launches.csv',
            'dim_rocket': 'dim_rocket.csv',
            'dim_launchpad': 'dim_launchpad.csv',
            'dim_payload': 'dim_payload.csv', 
            'dim_core': 'dim_core.csv',
            'bridge_launch_payload': 'bridge_launch_payload.csv',
            'bridge_launch_core': 'bridge_launch_core.csv'
        }
        
        # Colunas obrigatórias por tabela
        self.REQUIRED_COLUMNS = {
            'fact_launches': ['launch_id', 'launch_date_utc', 'success'],
            'dim_rocket': ['rocket_id', 'name'],
            'dim_launchpad': ['launchpad_id', 'name'],
            'dim_payload': ['payload_id'],
            'dim_core': ['core_id'],
            'bridge_launch_payload': ['launch_id', 'payload_id'],
            'bridge_launch_core': ['launch_id', 'core_id']
        }
    
    def get_file_path(self, table_name: str) -> Path:
        """
        Retorna caminho para arquivo CSV.
        
        Args:
            table_name: Nome da tabela
            
        Returns:
            Caminho do arquivo
        """
        if table_name not in self.EXPECTED_CSV_FILES:
            raise ValueError(f"Tabela desconhecida: {table_name}")
        
        filename = self.EXPECTED_CSV_FILES[table_name]
        return self.DATA_CLEAN_DIR / filename
    
    def validate_environment(self) -> Dict[str, bool]:
        """
        Valida ambiente e arquivos necessários.
        
        Returns:
            Status das validações
        """
        validations = {}
        
        # Verificar diretórios
        validations['data_clean_exists'] = self.DATA_CLEAN_DIR.exists()
        validations['data_out_exists'] = self.DATA_OUT_DIR.exists()
        
        # Verificar arquivos CSV
        missing_files = []
        for table_name, filename in self.EXPECTED_CSV_FILES.items():
            file_path = self.DATA_CLEAN_DIR / filename
            if not file_path.exists():
                missing_files.append(filename)
        
        validations['all_csv_present'] = len(missing_files) == 0
        validations['missing_csv_files'] = missing_files
        
        # Verificar relatório de qualidade
        validations['quality_report_exists'] = self.QUALITY_REPORT_FILE.exists()
        
        return validations
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Exporta configurações como dicionário.
        
        Returns:
            Configurações em formato dict
        """
        return {
            'project_root': str(self.PROJECT_ROOT),
            'data_clean_dir': str(self.DATA_CLEAN_DIR),
            'data_out_dir': str(self.DATA_OUT_DIR),
            'ml_random_state': self.ML_RANDOM_STATE,
            'train_size': self.ML_TRAIN_SIZE,
            'val_size': self.ML_VAL_SIZE,
            'test_size': self.ML_TEST_SIZE,
            'confidence_level': self.CONFIDENCE_LEVEL,
            'min_launches': self.MIN_LAUNCHES_ANALYSIS,
            'expected_files': self.EXPECTED_CSV_FILES
        }