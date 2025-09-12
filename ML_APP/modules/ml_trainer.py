"""
ML Trainer Module
=================

Treinamento de modelos de Machine Learning para predição de sucesso SpaceX.
Implementa os dois modelos obrigatórios conforme especificação.

Classes:
    MLTrainer: Treinamento de modelos ML

Requisitos atendidos:
- Regressão Logística (baseline)
- Random Forest (modelo baseado em árvores)
- Train/Validation/Test split (70/15/15)
- Otimização de hiperparâmetros
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Any, List
import logging
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')


class MLTrainer:
    """
    Treinador de modelos ML para dados SpaceX.
    
    Implementa pipeline completo:
    - Split Train/Val/Test (70/15/15)
    - Regressão Logística + Random Forest
    - Otimização de hiperparâmetros
    """
    
    def __init__(self, random_state: int = 42):
        """
        Inicializa o treinador.
        
        Args:
            random_state: Semente para reprodutibilidade
        """
        self.random_state = random_state
        self.logger = logging.getLogger(__name__)
        self.scaler = StandardScaler()
        self.models = {}
        
    def split_data(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Divisão Train/Validation/Test (70/15/15).
        
        Args:
            X: Features
            y: Target
            
        Returns:
            Dicionário com splits dos dados
        """
        try:
            # Primeiro split: separar teste (15%)
            X_temp, X_test, y_temp, y_test = train_test_split(
                X, y, 
                test_size=0.15,
                random_state=self.random_state,
                stratify=y
            )
            
            # Segundo split: separar train/validation do restante
            # 70% total treino, 15% total validação
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp,
                test_size=0.176,  # 15/85 ≈ 0.176 para obter 15% do total
                random_state=self.random_state,
                stratify=y_temp
            )
            
            splits = {
                'X_train': X_train,
                'y_train': y_train,
                'X_val': X_val, 
                'y_val': y_val,
                'X_test': X_test,
                'y_test': y_test
            }
            
            # Log das proporções
            total = len(X)
            self.logger.info(f"Split dos dados:")
            self.logger.info(f"  Treino: {len(X_train)} ({len(X_train)/total:.1%})")
            self.logger.info(f"  Validação: {len(X_val)} ({len(X_val)/total:.1%})")
            self.logger.info(f"  Teste: {len(X_test)} ({len(X_test)/total:.1%})")
            
            return splits
            
        except Exception as e:
            self.logger.error(f"Erro no split dos dados: {e}")
            return {}
    
    def train_logistic_regression(self, X_train: pd.DataFrame, y_train: pd.Series,
                                X_val: pd.DataFrame, y_val: pd.Series) -> Dict[str, Any]:
        """
        Treina modelo de Regressão Logística.
        
        Args:
            X_train: Features de treino
            y_train: Target de treino
            X_val: Features de validação
            y_val: Target de validação
            
        Returns:
            Modelo treinado e metadados
        """
        try:
            self.logger.info("Treinando Regressão Logística...")
            
            # Normalizar features
            self.scaler.fit(X_train)
            X_train_scaled = self.scaler.transform(X_train)
            X_val_scaled = self.scaler.transform(X_val)
            
            # Grid search para otimização
            param_grid = {
                'C': [0.01, 0.1, 1.0, 10.0],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear'],
                'max_iter': [1000]
            }
            
            lr = LogisticRegression(random_state=self.random_state)
            
            grid_search = GridSearchCV(
                lr, param_grid, 
                cv=5, 
                scoring='f1',
                n_jobs=-1
            )
            
            grid_search.fit(X_train_scaled, y_train)
            
            # Melhor modelo
            best_lr = grid_search.best_estimator_
            
            # Validação
            val_score = best_lr.score(X_val_scaled, y_val)
            
            result = {
                'model': best_lr,
                'model_name': 'Logistic_Regression',
                'best_params': grid_search.best_params_,
                'cv_score': grid_search.best_score_,
                'val_score': val_score,
                'requires_scaling': True,
                'scaler': self.scaler
            }
            
            self.logger.info(f"LR - Melhores params: {grid_search.best_params_}")
            self.logger.info(f"LR - Score CV: {grid_search.best_score_:.3f}")
            self.logger.info(f"LR - Score Val: {val_score:.3f}")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Erro no treinamento LR: {e}")
            return {}
    
    def train_random_forest(self, X_train: pd.DataFrame, y_train: pd.Series,
                          X_val: pd.DataFrame, y_val: pd.Series) -> Dict[str, Any]:
        """
        Treina modelo Random Forest.
        
        Args:
            X_train: Features de treino
            y_train: Target de treino
            X_val: Features de validação  
            y_val: Target de validação
            
        Returns:
            Modelo treinado e metadados
        """
        try:
            self.logger.info("Treinando Random Forest...")
            
            # Grid search para otimização
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, None],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2],
                'max_features': ['sqrt', 'log2']
            }
            
            rf = RandomForestClassifier(
                random_state=self.random_state,
                n_jobs=-1
            )
            
            grid_search = GridSearchCV(
                rf, param_grid,
                cv=5,
                scoring='f1', 
                n_jobs=-1
            )
            
            grid_search.fit(X_train, y_train)
            
            # Melhor modelo
            best_rf = grid_search.best_estimator_
            
            # Validação
            val_score = best_rf.score(X_val, y_val)
            
            result = {
                'model': best_rf,
                'model_name': 'Random_Forest',
                'best_params': grid_search.best_params_,
                'cv_score': grid_search.best_score_,
                'val_score': val_score,
                'requires_scaling': False,
                'feature_importance': best_rf.feature_importances_
            }
            
            self.logger.info(f"RF - Melhores params: {grid_search.best_params_}")
            self.logger.info(f"RF - Score CV: {grid_search.best_score_:.3f}")
            self.logger.info(f"RF - Score Val: {val_score:.3f}")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Erro no treinamento RF: {e}")
            return {}
    
    def train_all_models(self, splits: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        """
        Treina todos os modelos obrigatórios.
        
        Args:
            splits: Dados divididos
            
        Returns:
            Dicionário com todos os modelos treinados
        """
        try:
            X_train = splits['X_train']
            y_train = splits['y_train']
            X_val = splits['X_val']
            y_val = splits['y_val']
            
            models = {}
            
            # Treinar Regressão Logística
            lr_result = self.train_logistic_regression(X_train, y_train, X_val, y_val)
            if lr_result:
                models['Logistic_Regression'] = lr_result
            
            # Treinar Random Forest
            rf_result = self.train_random_forest(X_train, y_train, X_val, y_val)
            if rf_result:
                models['Random_Forest'] = rf_result
            
            self.models = models
            self.logger.info(f"Treinamento concluído: {len(models)} modelos")
            
            return models
            
        except Exception as e:
            self.logger.error(f"Erro no treinamento geral: {e}")
            return {}