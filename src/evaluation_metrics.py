"""
Módulo de Métricas de Evaluación para Sistemas de Recuperación y RAG

Este módulo implementa las métricas más importantes para evaluar:
- Sistemas de recuperación de información (Information Retrieval)
- Sistemas RAG (Retrieval-Augmented Generation)
- Calidad de embeddings y ranking

Métricas implementadas:
1. Esenciales: Hit Rate@k, MRR, Precision@k, Recall@k, Latencia
2. Intermedias: NDCG@k, F1@k, MAP
3. Análisis: Distribution de scores, Coverage
"""

import time
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
from collections import defaultdict
import json


@dataclass
class RetrievalResult:
    """Representa un resultado de recuperación"""
    doc_id: str
    score: float
    rank: int
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class EvaluationDataset:
    """Dataset para evaluación con ground truth"""
    query: str
    relevant_doc_ids: List[str]  # IDs de documentos relevantes
    relevance_scores: Optional[Dict[str, float]] = None  # Scores de relevancia (para NDCG)


class MetricsCalculator:
    """Calculadora de métricas para evaluación de sistemas de recuperación"""

    def __init__(self):
        self.metrics_history = []

    # ==================== MÉTRICAS ESENCIALES ====================

    def hit_rate_at_k(self, retrieved_ids: List[str], relevant_ids: List[str], k: int = 5) -> float:
        """
        Hit Rate@k: ¿Hay al menos 1 documento relevante en los top-k?

        Args:
            retrieved_ids: Lista ordenada de IDs recuperados
            relevant_ids: Lista de IDs relevantes (ground truth)
            k: Número de documentos a considerar

        Returns:
            1.0 si hay al menos 1 hit, 0.0 si no
        """
        top_k = retrieved_ids[:k]
        return 1.0 if any(doc_id in relevant_ids for doc_id in top_k) else 0.0

    def mean_reciprocal_rank(self, retrieved_ids: List[str], relevant_ids: List[str]) -> float:
        """
        MRR: Inverso de la posición del primer documento relevante

        Args:
            retrieved_ids: Lista ordenada de IDs recuperados
            relevant_ids: Lista de IDs relevantes

        Returns:
            1/rank del primer hit, o 0.0 si no hay hits
        """
        for rank, doc_id in enumerate(retrieved_ids, start=1):
            if doc_id in relevant_ids:
                return 1.0 / rank
        return 0.0

    def precision_at_k(self, retrieved_ids: List[str], relevant_ids: List[str], k: int = 5) -> float:
        """
        Precision@k: Proporción de documentos relevantes en top-k

        Args:
            retrieved_ids: Lista ordenada de IDs recuperados
            relevant_ids: Lista de IDs relevantes
            k: Número de documentos a considerar

        Returns:
            Precision score (0.0 a 1.0)
        """
        if k == 0:
            return 0.0

        top_k = retrieved_ids[:k]
        relevant_retrieved = sum(1 for doc_id in top_k if doc_id in relevant_ids)
        return relevant_retrieved / k

    def recall_at_k(self, retrieved_ids: List[str], relevant_ids: List[str], k: int = 5) -> float:
        """
        Recall@k: Proporción de documentos relevantes totales que aparecen en top-k

        Args:
            retrieved_ids: Lista ordenada de IDs recuperados
            relevant_ids: Lista de IDs relevantes
            k: Número de documentos a considerar

        Returns:
            Recall score (0.0 a 1.0)
        """
        if len(relevant_ids) == 0:
            return 0.0

        top_k = retrieved_ids[:k]
        relevant_retrieved = sum(1 for doc_id in top_k if doc_id in relevant_ids)
        return relevant_retrieved / len(relevant_ids)

    def f1_at_k(self, retrieved_ids: List[str], relevant_ids: List[str], k: int = 5) -> float:
        """
        F1@k: Media armónica entre Precision@k y Recall@k

        Args:
            retrieved_ids: Lista ordenada de IDs recuperados
            relevant_ids: Lista de IDs relevantes
            k: Número de documentos a considerar

        Returns:
            F1 score (0.0 a 1.0)
        """
        precision = self.precision_at_k(retrieved_ids, relevant_ids, k)
        recall = self.recall_at_k(retrieved_ids, relevant_ids, k)

        if precision + recall == 0:
            return 0.0

        return 2 * (precision * recall) / (precision + recall)

    # ==================== MÉTRICAS INTERMEDIAS ====================

    def ndcg_at_k(self, retrieved_ids: List[str], relevance_scores: Dict[str, float], k: int = 10) -> float:
        """
        NDCG@k: Normalized Discounted Cumulative Gain
        Evalúa calidad del ranking considerando relevancia gradual

        Args:
            retrieved_ids: Lista ordenada de IDs recuperados
            relevance_scores: Dict {doc_id: relevance_score} (ej: 0-5)
            k: Número de documentos a considerar

        Returns:
            NDCG score (0.0 a 1.0)
        """
        def dcg(scores: List[float]) -> float:
            """Discounted Cumulative Gain"""
            return sum(score / np.log2(idx + 2) for idx, score in enumerate(scores))

        # DCG de los resultados recuperados
        retrieved_scores = [relevance_scores.get(doc_id, 0.0) for doc_id in retrieved_ids[:k]]
        dcg_score = dcg(retrieved_scores)

        # IDCG: DCG del ranking ideal (ordenado por relevancia)
        ideal_scores = sorted(relevance_scores.values(), reverse=True)[:k]
        idcg_score = dcg(ideal_scores)

        if idcg_score == 0:
            return 0.0

        return dcg_score / idcg_score

    def mean_average_precision(self, retrieved_ids: List[str], relevant_ids: List[str]) -> float:
        """
        MAP: Mean Average Precision
        Promedio de precision en cada documento relevante recuperado

        Args:
            retrieved_ids: Lista ordenada de IDs recuperados
            relevant_ids: Lista de IDs relevantes

        Returns:
            MAP score (0.0 a 1.0)
        """
        if len(relevant_ids) == 0:
            return 0.0

        precision_sum = 0.0
        relevant_count = 0

        for k, doc_id in enumerate(retrieved_ids, start=1):
            if doc_id in relevant_ids:
                relevant_count += 1
                precision_sum += self.precision_at_k(retrieved_ids, relevant_ids, k)

        if relevant_count == 0:
            return 0.0

        return precision_sum / len(relevant_ids)

    # ==================== MÉTRICAS DE LATENCIA ====================

    @staticmethod
    def measure_latency(func, *args, **kwargs) -> Tuple[Any, float]:
        """
        Mide la latencia de una función

        Args:
            func: Función a ejecutar
            *args, **kwargs: Argumentos de la función

        Returns:
            (resultado, latencia_en_ms)
        """
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()

        latency_ms = (end_time - start_time) * 1000
        return result, latency_ms

    @staticmethod
    def calculate_latency_stats(latencies: List[float]) -> Dict[str, float]:
        """
        Calcula estadísticas de latencia

        Args:
            latencies: Lista de latencias en ms

        Returns:
            Dict con p50, p95, p99, mean, min, max
        """
        if not latencies:
            return {}

        sorted_latencies = sorted(latencies)
        return {
            'p50': np.percentile(sorted_latencies, 50),
            'p95': np.percentile(sorted_latencies, 95),
            'p99': np.percentile(sorted_latencies, 99),
            'mean': np.mean(sorted_latencies),
            'min': np.min(sorted_latencies),
            'max': np.max(sorted_latencies)
        }

    # ==================== ANÁLISIS DE SCORES ====================

    @staticmethod
    def analyze_score_distribution(results: List[RetrievalResult],
                                   relevant_ids: List[str]) -> Dict[str, Any]:
        """
        Analiza la distribución de scores entre relevantes y no relevantes

        Args:
            results: Lista de RetrievalResult
            relevant_ids: IDs de documentos relevantes

        Returns:
            Dict con estadísticas de distribución
        """
        relevant_scores = [r.score for r in results if r.doc_id in relevant_ids]
        non_relevant_scores = [r.score for r in results if r.doc_id not in relevant_ids]

        analysis = {
            'relevant': {
                'count': len(relevant_scores),
                'mean': np.mean(relevant_scores) if relevant_scores else 0.0,
                'std': np.std(relevant_scores) if relevant_scores else 0.0,
                'min': np.min(relevant_scores) if relevant_scores else 0.0,
                'max': np.max(relevant_scores) if relevant_scores else 0.0,
            },
            'non_relevant': {
                'count': len(non_relevant_scores),
                'mean': np.mean(non_relevant_scores) if non_relevant_scores else 0.0,
                'std': np.std(non_relevant_scores) if non_relevant_scores else 0.0,
                'min': np.min(non_relevant_scores) if non_relevant_scores else 0.0,
                'max': np.max(non_relevant_scores) if non_relevant_scores else 0.0,
            }
        }

        # Separación entre distribuciones
        if relevant_scores and non_relevant_scores:
            analysis['separation'] = (
                np.mean(relevant_scores) - np.mean(non_relevant_scores)
            )
        else:
            analysis['separation'] = 0.0

        return analysis

    # ==================== EVALUACIÓN COMPLETA ====================

    def evaluate_retrieval(self,
                          retrieved_ids: List[str],
                          relevant_ids: List[str],
                          relevance_scores: Optional[Dict[str, float]] = None,
                          k_values: List[int] = [1, 5, 10]) -> Dict[str, Any]:
        """
        Evaluación completa de un sistema de recuperación

        Args:
            retrieved_ids: Lista ordenada de IDs recuperados
            relevant_ids: Lista de IDs relevantes
            relevance_scores: Dict opcional {doc_id: score} para NDCG
            k_values: Lista de valores k para evaluar

        Returns:
            Dict con todas las métricas
        """
        metrics = {
            'mrr': self.mean_reciprocal_rank(retrieved_ids, relevant_ids),
            'map': self.mean_average_precision(retrieved_ids, relevant_ids)
        }

        # Métricas @k
        for k in k_values:
            metrics[f'hit_rate@{k}'] = self.hit_rate_at_k(retrieved_ids, relevant_ids, k)
            metrics[f'precision@{k}'] = self.precision_at_k(retrieved_ids, relevant_ids, k)
            metrics[f'recall@{k}'] = self.recall_at_k(retrieved_ids, relevant_ids, k)
            metrics[f'f1@{k}'] = self.f1_at_k(retrieved_ids, relevant_ids, k)

            if relevance_scores:
                metrics[f'ndcg@{k}'] = self.ndcg_at_k(retrieved_ids, relevance_scores, k)

        return metrics

    def evaluate_dataset(self,
                        dataset: List[EvaluationDataset],
                        retrieval_function,
                        k_values: List[int] = [1, 5, 10],
                        measure_latency: bool = True) -> Dict[str, Any]:
        """
        Evalúa un sistema completo sobre un dataset

        Args:
            dataset: Lista de EvaluationDataset
            retrieval_function: Función que toma (query) y retorna lista de doc_ids
            k_values: Valores de k para evaluar
            measure_latency: Si medir latencias

        Returns:
            Dict con métricas agregadas y por query
        """
        all_metrics = []
        latencies = []

        for eval_data in dataset:
            # Recuperar documentos
            if measure_latency:
                retrieved_ids, latency = self.measure_latency(
                    retrieval_function, eval_data.query
                )
                latencies.append(latency)
            else:
                retrieved_ids = retrieval_function(eval_data.query)

            # Calcular métricas
            query_metrics = self.evaluate_retrieval(
                retrieved_ids=retrieved_ids,
                relevant_ids=eval_data.relevant_doc_ids,
                relevance_scores=eval_data.relevance_scores,
                k_values=k_values
            )

            query_metrics['query'] = eval_data.query
            all_metrics.append(query_metrics)

        # Agregar métricas
        aggregated = self._aggregate_metrics(all_metrics)

        # Añadir estadísticas de latencia
        if latencies:
            aggregated['latency'] = self.calculate_latency_stats(latencies)

        aggregated['per_query_metrics'] = all_metrics
        aggregated['num_queries'] = len(dataset)

        return aggregated

    def _aggregate_metrics(self, metrics_list: List[Dict[str, float]]) -> Dict[str, float]:
        """Agrega métricas de múltiples queries"""
        if not metrics_list:
            return {}

        aggregated = {}

        # Obtener todas las claves numéricas
        numeric_keys = [k for k in metrics_list[0].keys() if isinstance(metrics_list[0][k], (int, float))]

        for key in numeric_keys:
            values = [m[key] for m in metrics_list]
            aggregated[f'{key}_mean'] = np.mean(values)
            aggregated[f'{key}_std'] = np.std(values)
            aggregated[f'{key}_min'] = np.min(values)
            aggregated[f'{key}_max'] = np.max(values)

        return aggregated

    # ==================== UTILIDADES ====================

    def save_evaluation_results(self, results: Dict[str, Any], filepath: str):
        """Guarda resultados de evaluación en JSON"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"✅ Resultados guardados en {filepath}")

    def print_evaluation_summary(self, results: Dict[str, Any]):
        """Imprime un resumen legible de la evaluación"""
        print("\n" + "="*60)
        print("RESUMEN DE EVALUACIÓN")
        print("="*60)

        if 'num_queries' in results:
            print(f"\n📊 Queries evaluadas: {results['num_queries']}")

        print("\n🎯 MÉTRICAS PRINCIPALES:")
        for metric in ['mrr_mean', 'map_mean', 'hit_rate@5_mean', 'precision@5_mean',
                       'recall@5_mean', 'f1@5_mean', 'ndcg@5_mean']:
            if metric in results:
                print(f"  {metric}: {results[metric]:.4f}")

        if 'latency' in results:
            print("\n⚡ LATENCIA:")
            for stat, value in results['latency'].items():
                print(f"  {stat}: {value:.2f} ms")

        print("="*60 + "\n")


class RAGMetricsCalculator:
    """
    Calculadora de métricas específicas para sistemas RAG
    Requiere evaluación con LLM o respuestas de referencia
    """

    def __init__(self):
        self.metrics_history = []

    def context_precision(self, retrieved_docs: List[str], relevant_docs: List[str]) -> float:
        """
        Context Precision: Qué proporción del contexto recuperado es relevante

        Args:
            retrieved_docs: Documentos recuperados
            relevant_docs: Documentos que realmente se necesitaban

        Returns:
            Score de precision (0.0 a 1.0)
        """
        if not retrieved_docs:
            return 0.0

        relevant_count = sum(1 for doc in retrieved_docs if doc in relevant_docs)
        return relevant_count / len(retrieved_docs)

    def context_recall(self, retrieved_docs: List[str], relevant_docs: List[str]) -> float:
        """
        Context Recall: Qué proporción de los documentos necesarios fue recuperada

        Args:
            retrieved_docs: Documentos recuperados
            relevant_docs: Documentos que realmente se necesitaban

        Returns:
            Score de recall (0.0 a 1.0)
        """
        if not relevant_docs:
            return 0.0

        retrieved_count = sum(1 for doc in relevant_docs if doc in retrieved_docs)
        return retrieved_count / len(relevant_docs)

    def calculate_rag_metrics(self,
                             retrieved_docs: List[str],
                             relevant_docs: List[str]) -> Dict[str, float]:
        """
        Calcula métricas completas para RAG

        Returns:
            Dict con context_precision, context_recall, context_f1
        """
        precision = self.context_precision(retrieved_docs, relevant_docs)
        recall = self.context_recall(retrieved_docs, relevant_docs)

        f1 = 0.0
        if precision + recall > 0:
            f1 = 2 * (precision * recall) / (precision + recall)

        return {
            'context_precision': precision,
            'context_recall': recall,
            'context_f1': f1
        }


# ==================== FUNCIONES DE CONVENIENCIA ====================

def quick_evaluate(retrieved_ids: List[str],
                   relevant_ids: List[str],
                   k: int = 5) -> Dict[str, float]:
    """
    Evaluación rápida con las métricas más importantes

    Args:
        retrieved_ids: IDs recuperados (ordenados por relevancia)
        relevant_ids: IDs relevantes (ground truth)
        k: Número de resultados a considerar

    Returns:
        Dict con hit_rate, mrr, precision, recall, f1
    """
    calc = MetricsCalculator()

    return {
        f'hit_rate@{k}': calc.hit_rate_at_k(retrieved_ids, relevant_ids, k),
        'mrr': calc.mean_reciprocal_rank(retrieved_ids, relevant_ids),
        f'precision@{k}': calc.precision_at_k(retrieved_ids, relevant_ids, k),
        f'recall@{k}': calc.recall_at_k(retrieved_ids, relevant_ids, k),
        f'f1@{k}': calc.f1_at_k(retrieved_ids, relevant_ids, k)
    }


def compare_systems(system_results: Dict[str, List[str]],
                   relevant_ids: List[str],
                   k: int = 5) -> Dict[str, Dict[str, float]]:
    """
    Compara múltiples sistemas de recuperación

    Args:
        system_results: Dict {system_name: retrieved_ids}
        relevant_ids: IDs relevantes
        k: Número de resultados a considerar

    Returns:
        Dict {system_name: metrics}
    """
    results = {}

    for system_name, retrieved_ids in system_results.items():
        results[system_name] = quick_evaluate(retrieved_ids, relevant_ids, k)

    return results
