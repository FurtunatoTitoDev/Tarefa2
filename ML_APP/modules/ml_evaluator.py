"""
ML Evaluator Module
==================

Avaliação completa de modelos de Machine Learning conforme especificações.

Classes:
    MLEvaluator: Avaliação de modelos ML

Métricas implementadas:
- Acurácia, Precisão, Recall, F1-Score
- Matriz de Confusão
- Curva ROC e AUC
- Análise de desbalanceamento
"""

import pandas as pd
import numpy as np
from typing import Dict, Any
import logging
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve, classification_report
)


class MLEvaluator:
    """
    Avaliador completo de modelos ML.
    
    Calcula todas as métricas obrigatórias e fornece
    interpretação adequada para datasets desbalanceados.
    """
    
    def __init__(self):
        """Inicializa o avaliador."""
        self.logger = logging.getLogger(__name__)
    
    def evaluate_single_model(self, model_info: Dict[str, Any], 
                             X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
        """
        Avalia um único modelo no conjunto de teste.
        
        Args:
            model_info: Informações do modelo treinado
            X_test: Features de teste
            y_test: Target de teste
            
        Returns:
            Métricas completas do modelo
        """
        try:
            model = model_info['model']
            model_name = model_info['model_name']
            requires_scaling = model_info.get('requires_scaling', False)
            
            # Preparar dados de teste
            X_test_processed = X_test.copy()
            
            if requires_scaling and 'scaler' in model_info:
                scaler = model_info['scaler']
                X_test_processed = pd.DataFrame(
                    scaler.transform(X_test_processed),
                    columns=X_test_processed.columns,
                    index=X_test_processed.index
                )
            
            # Predições
            y_pred = model.predict(X_test_processed)
            
            # Probabilidades (se disponível)
            y_pred_proba = None
            if hasattr(model, 'predict_proba'):
                proba_matrix = model.predict_proba(X_test_processed)
                if proba_matrix.shape[1] >= 2:
                    y_pred_proba = proba_matrix[:, 1]  # Classe positiva
            
            # Calcular métricas obrigatórias
            metrics = self._calculate_metrics(
                y_test, y_pred, y_pred_proba, model_name
            )
            
            # Adicionar informações do modelo
            metrics.update({
                'model_name': model_name,
                'best_params': model_info.get('best_params', {}),
                'cv_score': model_info.get('cv_score', None),
                'val_score': model_info.get('val_score', None),
                'test_size': len(y_test)
            })
            
            # Importância de features (se disponível)
            if 'feature_importance' in model_info:
                metrics['feature_importance'] = model_info['feature_importance']
                metrics['feature_names'] = X_test.columns.tolist()
            
            self.logger.info(f"Avaliação {model_name}: "
                           f"Acc={metrics['accuracy']:.3f}, "
                           f"F1={metrics['f1']:.3f}")
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"Erro na avaliação do modelo: {e}")
            return {}
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray,
                          y_pred_proba: np.ndarray = None, 
                          model_name: str = "Model") -> Dict[str, Any]:
        """
        Calcula todas as métricas obrigatórias.
        
        Args:
            y_true: Valores reais
            y_pred: Predições
            y_pred_proba: Probabilidades preditas
            model_name: Nome do modelo
            
        Returns:
            Dicionário com todas as métricas
        """
        try:
            metrics = {}
            
            # Métricas obrigatórias básicas
            metrics['accuracy'] = accuracy_score(y_true, y_pred)
            metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
            metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
            metrics['f1'] = f1_score(y_true, y_pred, zero_division=0)
            
            # Matriz de confusão
            cm = confusion_matrix(y_true, y_pred)
            metrics['confusion_matrix'] = cm
            
            # Análise da matriz de confusão
            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
                metrics['true_negatives'] = int(tn)
                metrics['false_positives'] = int(fp)
                metrics['false_negatives'] = int(fn)
                metrics['true_positives'] = int(tp)
            
            # Curva ROC e AUC (se probabilidades disponíveis)
            if y_pred_proba is not None and len(np.unique(y_true)) > 1:
                try:
                    auc = roc_auc_score(y_true, y_pred_proba)
                    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
                    
                    metrics['auc'] = auc
                    metrics['roc_data'] = {
                        'fpr': fpr.tolist(),
                        'tpr': tpr.tolist(),
                        'thresholds': thresholds.tolist()
                    }
                except Exception as e:
                    self.logger.warning(f"Erro ao calcular ROC para {model_name}: {e}")
            
            # Relatório de classificação detalhado
            try:
                report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
                metrics['classification_report'] = report
            except Exception as e:
                self.logger.warning(f"Erro no relatório de classificação: {e}")
            
            # Análise de balanceamento
            class_counts = np.bincount(y_true)
            total_samples = len(y_true)
            
            if len(class_counts) >= 2:
                class_0_pct = class_counts[0] / total_samples
                class_1_pct = class_counts[1] / total_samples
                min_class_pct = min(class_0_pct, class_1_pct)
                
                metrics['class_distribution'] = {
                    'class_0_count': int(class_counts[0]),
                    'class_1_count': int(class_counts[1]),
                    'class_0_pct': class_0_pct,
                    'class_1_pct': class_1_pct
                }
                
                # Classificar como desbalanceado se classe minoritária < 40%
                metrics['is_imbalanced'] = min_class_pct < 0.4
                
                if metrics['is_imbalanced']:
                    self.logger.info(f"Dataset desbalanceado detectado para {model_name} "
                                   f"(classe minoritária: {min_class_pct:.1%})")
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"Erro no cálculo de métricas: {e}")
            return {}
    
    def evaluate_all_models(self, models: Dict[str, Dict[str, Any]], 
                           splits: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        """
        Avalia todos os modelos no conjunto de teste.
        
        Args:
            models: Dicionário com modelos treinados
            splits: Splits dos dados (contém X_test, y_test)
            
        Returns:
            Resultados de avaliação de todos os modelos
        """
        try:
            X_test = splits['X_test']
            y_test = splits['y_test']
            
            self.logger.info(f"Avaliando {len(models)} modelos no conjunto de teste")
            
            results = {}
            
            for model_name, model_info in models.items():
                self.logger.info(f"Avaliando {model_name}...")
                
                model_results = self.evaluate_single_model(model_info, X_test, y_test)
                
                if model_results:
                    results[model_name] = model_results
                else:
                    self.logger.error(f"Falha na avaliação de {model_name}")
            
            # Comparação final
            if len(results) > 1:
                self._log_model_comparison(results)
            
            return results
            
        except Exception as e:
            self.logger.error(f"Erro na avaliação de modelos: {e}")
            return {}
    
    def _log_model_comparison(self, results: Dict[str, Dict[str, Any]]) -> None:
        """
        Loga comparação entre modelos.
        
        Args:
            results: Resultados de todos os modelos
        """
        try:
            self.logger.info("Comparação de modelos:")
            
            # Ordenar por F1-Score
            sorted_models = sorted(
                results.items(),
                key=lambda x: x[1].get('f1', 0),
                reverse=True
            )
            
            for model_name, metrics in sorted_models:
                acc = metrics.get('accuracy', 0)
                prec = metrics.get('precision', 0)
                rec = metrics.get('recall', 0)
                f1 = metrics.get('f1', 0)
                
                self.logger.info(
                    f"  {model_name}: "
                    f"Acc={acc:.3f}, Prec={prec:.3f}, "
                    f"Rec={rec:.3f}, F1={f1:.3f}"
                )
            
            # Identificar melhor modelo
            best_model = sorted_models[0]
            self.logger.info(f"Melhor modelo (F1): {best_model[0]} (F1={best_model[1]['f1']:.3f})")
            
        except Exception as e:
            self.logger.error(f"Erro na comparação: {e}")
    
    def generate_evaluation_report(self, results: Dict[str, Dict[str, Any]]) -> str:
        """
        Gera relatório textual da avaliação.
        
        Args:
            results: Resultados da avaliação
            
        Returns:
            Relatório formatado
        """
        try:
            lines = []
            lines.append("RELATÓRIO DE AVALIAÇÃO DE MODELOS ML")
            lines.append("=" * 50)
            lines.append("")
            
            if not results:
                return "Nenhum resultado disponível para relatório."
            
            # Informações gerais
            first_result = list(results.values())[0]
            test_size = first_result.get('test_size', 'N/A')
            is_imbalanced = first_result.get('is_imbalanced', False)
            
            lines.append(f"Conjunto de teste: {test_size} amostras")
            lines.append(f"Dataset desbalanceado: {'Sim' if is_imbalanced else 'Não'}")
            lines.append("")
            
            # Resultados por modelo
            for model_name, metrics in results.items():
                lines.append(f"MODELO: {model_name}")
                lines.append(f"  Acurácia: {metrics.get('accuracy', 0):.3f}")
                lines.append(f"  Precisão: {metrics.get('precision', 0):.3f}")
                lines.append(f"  Recall: {metrics.get('recall', 0):.3f}")
                lines.append(f"  F1-Score: {metrics.get('f1', 0):.3f}")
                
                if 'auc' in metrics:
                    lines.append(f"  AUC: {metrics['auc']:.3f}")
                
                # Matriz de confusão
                if 'confusion_matrix' in metrics:
                    cm = metrics['confusion_matrix']
                    lines.append(f"  Matriz de Confusão:")
                    lines.append(f"    [[{cm[0,0]:3d}, {cm[0,1]:3d}]")
                    lines.append(f"     [{cm[1,0]:3d}, {cm[1,1]:3d}]]")
                
                # Hiperparâmetros
                if 'best_params' in metrics and metrics['best_params']:
                    lines.append(f"  Melhores parâmetros: {metrics['best_params']}")
                
                lines.append("")
            
            # Interpretação
            lines.append("INTERPRETAÇÃO:")
            if is_imbalanced:
                lines.append("- Dataset desbalanceado: Precisão e Recall > Acurácia")
                lines.append("- F1-Score oferece visão equilibrada")
            else:
                lines.append("- Dataset balanceado: todas as métricas confiáveis")
            
            lines.append("")
            lines.append("MÉTRICAS EXPLICADAS:")
            lines.append("- Acurácia: % de predições corretas")
            lines.append("- Precisão: % de sucessos preditos que são reais")
            lines.append("- Recall: % de sucessos reais capturados")
            lines.append("- F1-Score: Média harmônica Precisão/Recall")
            
            return "\n".join(lines)
            
        except Exception as e:
            self.logger.error(f"Erro ao gerar relatório: {e}")
            return f"Erro ao gerar relatório: {e}"