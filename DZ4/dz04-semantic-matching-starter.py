#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ДЗ 4. Кейс hh.ru «Семантический подбор резюме и вакансий» — реализация дополнительного задания.

Реализация точного поиска, LSH и экспериментальной проверки. самостоятельно
в соответствии с КИМ-04 и правилами использования генеративного ИИ
(docs/ai-verification.md).

Запуск:  python dz04-semantic-matching-starter.py --variant N
Данные:  python scripts/generate_data.py --variant N --only embeddings
         (из корня репозитория). Для отладки заготовка использует встроенный
         генератор кластерных псевдо-эмбеддингов с тем же seed; итоговые
         замеры и recall@k в отчёте — на данных своего варианта.
"""
from __future__ import annotations

import argparse
import math
import random
import statistics
import time

Vector = list[float]

# ---------------------------------------------------------------------------
# 0. Параметры и отладочные данные: кластерные псевдо-эмбеддинги «профессий»
# ---------------------------------------------------------------------------

DIM = 24                 # размерность векторов (в данных варианта: 16–32)
N_CLUSTERS = 8           # число кластеров-«профессий»
K = 10                   # k ближайших вакансий для каждого резюме
M_BITS = [4, 8, 12, 16]  # число гиперплоскостей (бит подписи) для сравнения
REPEATS = 5              # повторов на замер (методика — docs/reproducibility.md)


def make_clustered_vectors(rng: random.Random, count: int, dim: int = DIM,
                           n_clusters: int = N_CLUSTERS,
                           centers: list[Vector] | None = None) -> list[Vector]:
    """Создаёт векторы вокруг общих центров «профессий»."""
    if centers is None:
        centers = [[rng.gauss(0.0, 1.0) for _ in range(dim)]
                   for _ in range(n_clusters)]
    vectors: list[Vector] = []
    for _ in range(count):
        center = centers[rng.randrange(n_clusters)]
        vectors.append([x + rng.gauss(0.0, 0.35) for x in center])
    return vectors


# ---------------------------------------------------------------------------
# 1. Точный поиск: косинусная близость и линейный скан
#    (векторные операции можно ускорить numpy, логика поиска — собственная)
# ---------------------------------------------------------------------------


def cosine_similarity(u: Vector, v: Vector) -> float:
    """Косинусная близость ненулевых векторов u и v. Вычисление требует O(d) операций."""
    if len(u) != len(v):
        raise ValueError("Размерности векторов должны совпадать")
    norm_u_sq = math.fsum(x * x for x in u)
    norm_v_sq = math.fsum(y * y for y in v)
    if norm_u_sq == 0.0 or norm_v_sq == 0.0:
        raise ValueError("Косинусная близость не определена для нулевого вектора")
    dot = math.fsum(x * y for x, y in zip(u, v))
    return dot / math.sqrt(norm_u_sq * norm_v_sq)


def exact_top_k(query: Vector, base: list[Vector], k: int) -> list[int]:
    """Линейный скан: индексы k ближайших к query векторов base.

    Порядок — по убыванию косинусной близости; при равенстве — меньший индекс.
    Если k больше размера базы — вернуть все индексы. Сложность отбора зависит от размера базы и k.
    """
    if k <= 0 or not base:
        return []
    scored = [(cosine_similarity(query, vector), index)
              for index, vector in enumerate(base)]
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [index for _, index in scored[:k]]


# ---------------------------------------------------------------------------
# 2. Ускорение: LSH-подпись случайными гиперплоскостями
#    + собственная хеш-таблица бакетов (по образцу ЛР 8)
# ---------------------------------------------------------------------------


def random_hyperplanes(m: int, dim: int, rng: random.Random) -> list[Vector]:
    """m случайных гиперплоскостей: нормали размерности dim (гауссовы координаты)."""
    if m < 0 or dim <= 0:
        raise ValueError("m должно быть >= 0, dim должно быть > 0")
    return [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(m)]


def lsh_signature(v: Vector, planes: list[Vector]) -> int:
    """LSH-подпись вектора: целое из m бит.

    Бит i равен 1, если скалярное произведение v с i-й гиперплоскостью
    неотрицательно, иначе 0. Подпись не зависит от масштаба вектора.
    """
    signature = 0
    for bit_index, normal in enumerate(planes):
        dot = math.fsum(x * y for x, y in zip(v, normal))
        if dot >= 0.0:
            signature |= (1 << bit_index)
    return signature


class BucketHashTable:
    """Хеш-таблица «подпись -> список индексов векторов», метод цепочек.

    Собственная реализация по образцу ЛР 8. Использовать готовые
    ассоциативные контейнеры (dict и т. п.) для хранения бакетов запрещено —
    dict допустим только как эталон в self_check().
    """

    def __init__(self, n_slots: int = 1024) -> None:
        # Каждый слот — цепочка пар (подпись, список индексов).
        self._slots: list[list[tuple[int, list[int]]]] = [[] for _ in range(n_slots)]

    def _slot_index(self, signature: int) -> int:
        """Номер слота для подписи (хеш-функция). Сложность отбора зависит от размера базы и k."""
        if not self._slots:
            raise ValueError("Хеш-таблица должна содержать хотя бы один слот")
        return signature % len(self._slots)

    def add(self, signature: int, index: int) -> None:
        """Добавить индекс вектора в бакет его подписи. Сложность отбора зависит от размера базы и k."""
        chain = self._slots[self._slot_index(signature)]
        for stored_signature, indices in chain:
            if stored_signature == signature:
                indices.append(index)
                return
        chain.append((signature, [index]))

    def get(self, signature: int) -> list[int]:
        """Список индексов бакета подписи; пустой список, если бакета нет."""
        chain = self._slots[self._slot_index(signature)]
        for stored_signature, indices in chain:
            if stored_signature == signature:
                return list(indices)
        return []


def lsh_top_k(query: Vector, base: list[Vector], k: int,
              planes: list[Vector], table: BucketHashTable) -> list[int]:
    """Приближённый поиск: кандидаты — бакет подписи запроса, далее точный отбор.

    Если кандидатов меньше k — вернуть всех найденных (recall@k это учтёт).
    Сложность зависит от размера найденного бакета.
    """
    if k <= 0:
        return []
    signature = lsh_signature(query, planes)
    candidates = table.get(signature)
    if not candidates:
        return []
    candidate_vectors = [base[index] for index in candidates]
    local_ids = exact_top_k(query, candidate_vectors, k)
    return [candidates[local_id] for local_id in local_ids]


def recall_at_k(exact_ids: list[int], approx_ids: list[int]) -> float:
    """Доля точных top-k ответов, найденных приближённым поиском (0.0–1.0)."""
    if not exact_ids:
        return 1.0
    return len(set(exact_ids).intersection(approx_ids)) / len(set(exact_ids))


# ---------------------------------------------------------------------------
# 3. Репрезентативные тесты и сверка с эталоном (шаги 1–3 методики верификации)
# ---------------------------------------------------------------------------


def _reference_cosine(u: Vector, v: Vector) -> float:
    """Эталон из стандартной библиотеки: косинус через math.fsum и math.sqrt."""
    dot = math.fsum(x * y for x, y in zip(u, v))
    norm_u = math.sqrt(math.fsum(x * x for x in u))
    norm_v = math.sqrt(math.fsum(y * y for y in v))
    return dot / (norm_u * norm_v)


def _reference_top_k(query: Vector, base: list[Vector], k: int) -> list[int]:
    """Эталон точного поиска: sorted() по убыванию косинуса, при равенстве — индекс."""
    order = sorted(range(len(base)),
                   key=lambda i: (-_reference_cosine(query, base[i]), i))
    return order[:k]


def self_check() -> None:
    """Граничные и типовые случаи + сверка с эталонами из стандартной библиотеки."""
    # --- косинусная близость: сонаправленные, ортогональные, противоположные ---
    assert math.isclose(cosine_similarity([1.0, 0.0], [2.0, 0.0]), 1.0)
    assert math.isclose(cosine_similarity([1.0, 0.0], [0.0, 3.0]), 0.0,
                        abs_tol=1e-12)
    assert math.isclose(cosine_similarity([1.0, 2.0], [-1.0, -2.0]), -1.0)

    # --- точный поиск: граничные случаи ---
    assert exact_top_k([1.0, 0.0], [[5.0, 0.0]], 1) == [0]          # база из одного
    assert exact_top_k([1.0, 0.0], [[1.0, 1.0], [1.0, 0.1]], 5) == [1, 0]  # k > базы

    # --- точный поиск: сверка с эталоном sorted()+math на случайных входах ---
    rng = random.Random(0)
    for _ in range(200):
        base = [[rng.gauss(0.0, 1.0) for _ in range(5)]
                for _ in range(rng.randint(1, 40))]
        query = [rng.gauss(0.0, 1.0) for _ in range(5)]
        k = rng.randint(1, len(base) + 2)
        assert exact_top_k(query, base, k) == _reference_top_k(query, base, k)

    # --- LSH-подпись: диапазон и инвариантность к масштабу ---
    planes = random_hyperplanes(6, 5, random.Random(2))
    assert len(planes) == 6 and all(len(p) == 5 for p in planes)
    vec = [0.5, -1.0, 2.0, 0.1, -0.3]
    sig = lsh_signature(vec, planes)
    assert 0 <= sig < 2 ** 6
    assert lsh_signature([2.0 * x for x in vec], planes) == sig

    # --- собственная хеш-таблица против эталона dict (мало слотов => коллизии) ---
    table = BucketHashTable(n_slots=8)
    reference: dict[int, list[int]] = {}
    rng = random.Random(1)
    for idx in range(300):
        signature = rng.randrange(64)
        table.add(signature, idx)
        reference.setdefault(signature, []).append(idx)
    for signature in range(64):
        assert table.get(signature) == reference.get(signature, [])

    # --- recall@k: полное совпадение, пустое пересечение, половина ---
    assert recall_at_k([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert recall_at_k([1, 2, 3, 4], [5, 6, 7, 8]) == 0.0
    assert recall_at_k([1, 2, 3, 4], [1, 2, 9, 9]) == 0.5
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 4. Эксперимент: время запроса и recall@k при разных m
#    (методика бенчмаркинга — docs/reproducibility.md)
# ---------------------------------------------------------------------------


def bench_per_query(fn, queries: list[Vector]) -> float:
    """Медиана времени одного запроса по REPEATS прогонам серии, с прогревом."""
    fn(queries[0])  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        for q in queries:
            fn(q)
        times.append((time.perf_counter() - t0) / len(queries))
    return statistics.median(times)


def run_experiment(seed: int) -> None:
    rng = random.Random(seed)
    # Резюме и вакансии строятся вокруг одних центров профессий,
    # поэтому между двумя наборами существует семантическая близость.
    centers = [[rng.gauss(0.0, 1.0) for _ in range(DIM)]
               for _ in range(N_CLUSTERS)]
    vacancies = make_clustered_vectors(rng, 5_000, centers=centers)
    resumes = make_clustered_vectors(rng, 100, centers=centers)

    # Точный поиск — эталон полноты (recall@K = 1.0 по определению).
    exact_answers = [exact_top_k(q, vacancies, K) for q in resumes]
    t_exact = bench_per_query(lambda q: exact_top_k(q, vacancies, K), resumes)
    print(f"линейный скан:  t = {t_exact * 1e3:8.3f} мс/запрос   recall@{K} = 1.000")

    results = []
    for m in M_BITS:
        planes = random_hyperplanes(m, DIM, rng)
        table = BucketHashTable()
        for j, v in enumerate(vacancies):
            table.add(lsh_signature(v, planes), j)
        t_lsh = bench_per_query(
            lambda q: lsh_top_k(q, vacancies, K, planes, table), resumes)
        recall = statistics.fmean(
            recall_at_k(exact_answers[i],
                        lsh_top_k(q, vacancies, K, planes, table))
            for i, q in enumerate(resumes))
        results.append((m, t_lsh * 1e3, recall))
        print(f"LSH  m = {m:>2}:    t = {t_lsh * 1e3:8.3f} мс/запрос   "
              f"recall@{K} = {recall:.3f}")

    import csv
    with open("dz04_variant9_results.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["m", "time_ms", "recall_at_10"])
        writer.writerows(results)
    print("\nСводка эксперимента (встроенные синтетические данные):")
    print("m; время_мс; recall@K")
    for row in results:
        print(f"{row[0]}; {row[1]:.6f}; {row[2]:.4f}")
    print("Результаты сохранены в dz04_variant9_results.csv")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    args = ap.parse_args()
    seed = 30 + args.variant  # см. docs/reproducibility.md
    random.seed(seed)
    self_check()
    run_experiment(seed)


if __name__ == "__main__":
    main()
