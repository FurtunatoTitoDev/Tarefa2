"""
Logger Module
=============

Sistema de logging configurável para aplicação ML.
Fornece logging estruturado com diferentes níveis.

Classes:
    Logger: Sistema de logging
"""

import logging
import sys
from typing import Optional


class Logger:
    """
    Sistema de logging para aplicação SpaceX ML.
    
    Configura logging consistente em todos os módulos
    com formatação apropriada e níveis configuráveis.
    """
    
    def __init__(self, name: str = "spacex_ml", level: str = "INFO"):
        """
        Inicializa sistema de logging.
        
        Args:
            name: Nome base do logger
            level: Nível de logging (DEBUG, INFO, WARNING, ERROR)
        """
        self.name = name
        self.level = getattr(logging, level.upper(), logging.INFO)
        self.logger = None
        self._setup_logger()
    
    def _setup_logger(self) -> None:
        """Configura o logger principal."""
        # Criar logger
        self.logger = logging.getLogger(self.name)
        self.logger.setLevel(self.level)
        
        # Evitar duplicação de handlers
        if self.logger.handlers:
            return
        
        # Formatador
        formatter = logging.Formatter(
            fmt='%(asctime)s | %(name)s | %(levelname)s | %(funcName)s:%(lineno)d | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        # Handler para console
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(self.level)
        console_handler.setFormatter(formatter)
        
        # Adicionar handler
        self.logger.addHandler(console_handler)
        
        # Configurar logs de bibliotecas externas
        self._configure_external_loggers()
    
    def _configure_external_loggers(self) -> None:
        """Configura logging de bibliotecas externas."""
        # Reduzir verbosidade de bibliotecas
        external_loggers = [
            'matplotlib', 'plotly', 'urllib3', 
            'requests', 'pandas', 'sklearn'
        ]
        
        for logger_name in external_loggers:
            ext_logger = logging.getLogger(logger_name)
            ext_logger.setLevel(logging.WARNING)
    
    def get_logger(self, module_name: Optional[str] = None) -> logging.Logger:
        """
        Retorna logger configurado.
        
        Args:
            module_name: Nome do módulo (opcional)
            
        Returns:
            Logger configurado
        """
        if module_name:
            return logging.getLogger(f"{self.name}.{module_name}")
        return self.logger
    
    def set_level(self, level: str) -> None:
        """
        Altera nível de logging.
        
        Args:
            level: Novo nível (DEBUG, INFO, WARNING, ERROR)
        """
        new_level = getattr(logging, level.upper(), logging.INFO)
        self.logger.setLevel(new_level)
        
        # Atualizar handlers
        for handler in self.logger.handlers:
            handler.setLevel(new_level)
        
        self.level = new_level
    
    def add_file_handler(self, file_path: str) -> None:
        """
        Adiciona handler para arquivo.
        
        Args:
            file_path: Caminho do arquivo de log
        """
        try:
            # Formatador para arquivo
            file_formatter = logging.Formatter(
                fmt='%(asctime)s | %(name)s | %(levelname)s | %(module)s.%(funcName)s:%(lineno)d | %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            
            # Handler para arquivo
            file_handler = logging.FileHandler(file_path, encoding='utf-8')
            file_handler.setLevel(self.level)
            file_handler.setFormatter(file_formatter)
            
            # Adicionar ao logger
            self.logger.addHandler(file_handler)
            
            self.logger.info(f"Log file configurado: {file_path}")
            
        except Exception as e:
            self.logger.error(f"Erro ao configurar arquivo de log: {e}")
    
    def get_effective_level(self) -> str:
        """
        Retorna nível atual de logging.
        
        Returns:
            Nome do nível atual
        """
        level_names = {
            logging.DEBUG: 'DEBUG',
            logging.INFO: 'INFO', 
            logging.WARNING: 'WARNING',
            logging.ERROR: 'ERROR',
            logging.CRITICAL: 'CRITICAL'
        }
        
        return level_names.get(self.logger.getEffectiveLevel(), 'UNKNOWN')


# Instância global para uso conveniente
_global_logger = None

def get_logger(module_name: Optional[str] = None) -> logging.Logger:
    """
    Função conveniente para obter logger.
    
    Args:
        module_name: Nome do módulo
        
    Returns:
        Logger configurado
    """
    global _global_logger
    
    if _global_logger is None:
        _global_logger = Logger()
    
    return _global_logger.get_logger(module_name)

def setup_logging(level: str = "INFO", log_file: Optional[str] = None) -> None:
    """
    Configura logging global da aplicação.
    
    Args:
        level: Nível de logging
        log_file: Arquivo de log (opcional)
    """
    global _global_logger
    
    _global_logger = Logger(level=level)
    
    if log_file:
        _global_logger.add_file_handler(log_file)