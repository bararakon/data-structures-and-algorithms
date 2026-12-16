#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 8. Хеш-таблица с отдельным цепочечным хешированием.

Запуск: python lab08-hash-table.py --variant 9
"""
from __future__ import annotations

import argparse
import csv
import platform
import random
import statistics
import string
import time

import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 1. Хеш-функции для строковых ключей
# ---------------------------------------------------------------------------

P = 31  # основание полинома (простое число, близкое к размеру алфавита)


def poly_hash(key: str, mod: int) -> int:
    """Полиномиальный хеш строки по модулю mod, схема Горнера."""
    if mod <= 0:
        raise ValueError("mod должен быть положительным")
    result = 0
    for char in key:
        result = (result * P + ord(char)) % mod
    return result


def bad_hash(key: str, mod: int) -> int:
    """Заведомо плохая хеш-функция: только первый символ ключа."""
    if mod <= 0:
        raise ValueError("mod должен быть положительным")
    return (ord(key[0]) if key else 0) % mod


# ---------------------------------------------------------------------------
# 2. Хеш-таблица с отдельными цепочками
# ---------------------------------------------------------------------------


class HashTable:
    """Хеш-таблица: бакеты — списки пар (ключ, значение)."""

    INITIAL_CAPACITY = 8

    def __init__(self, capacity: int = INITIAL_CAPACITY, hash_fn=poly_hash,
                 max_load_factor: float = 0.75) -> None:
        if capacity <= 0:
            raise ValueError("capacity должна быть положительной")
        if max_load_factor <= 0:
            raise ValueError("max_load_factor должен быть положительным")
        self._buckets: list[list[tuple[str, object]]] = [[] for _ in range(capacity)]
        self._size = 0
        self._hash_fn = hash_fn
        self._max_load_factor = max_load_factor

    def _bucket_index(self, key: str) -> int:
        """Индекс бакета для ключа при текущем числе бакетов."""
        return self._hash_fn(key, len(self._buckets))

    @property
    def load_factor(self) -> float:
        """Коэффициент загрузки α = размер / число бакетов."""
        return self._size / len(self._buckets)

    def put(self, key: str, value: object) -> None:
        """Вставить пару или обновить значение существующего ключа."""
        index = self._bucket_index(key)
        bucket = self._buckets[index]
        for position, (stored_key, _stored_value) in enumerate(bucket):
            if stored_key == key:
                bucket[position] = (key, value)
                return
        bucket.append((key, value))
        self._size += 1
        if self.load_factor > self._max_load_factor:
            self._rehash()

    def get(self, key: str, default: object = None) -> object:
        """Вернуть значение по ключу или default, если ключа нет."""
        for stored_key, value in self._buckets[self._bucket_index(key)]:
            if stored_key == key:
                return value
        return default

    def delete(self, key: str) -> None:
        """Удалить ключ; если ключа нет — возбудить KeyError."""
        bucket = self._buckets[self._bucket_index(key)]
        for position, (stored_key, _value) in enumerate(bucket):
            if stored_key == key:
                del bucket[position]
                self._size -= 1
                return
        raise KeyError(key)

    def __len__(self) -> int:
        return self._size

    def _rehash(self) -> None:
        """Удвоить число бакетов и заново распределить все пары."""
        old_buckets = self._buckets
        self._buckets = [[] for _ in range(len(old_buckets) * 2)]
        for bucket in old_buckets:
            for key, value in bucket:
                self._buckets[self._bucket_index(key)].append((key, value))

    def chain_lengths(self) -> list[int]:
        """Длины всех цепочек — сырьё для гистограммы."""
        return [len(bucket) for bucket in self._buckets]


# ---------------------------------------------------------------------------
# 3. Верификация: инварианты, граничные случаи, сверка с dict
# ---------------------------------------------------------------------------


def check_invariants(table: HashTable) -> None:
    """Программная проверка инвариантов таблицы."""
    n_buckets = len(table._buckets)
    seen: set[str] = set()
    for i, bucket in enumerate(table._buckets):
        for key, _value in bucket:
            assert table._hash_fn(key, n_buckets) == i, \
                f"ключ {key!r} лежит не в своём бакете"
            assert key not in seen, f"ключ {key!r} встречается дважды"
            seen.add(key)
    assert sum(table.chain_lengths()) == len(table), \
        "сумма длин цепочек не равна размеру таблицы"
    assert len(seen) == len(table), "число уникальных ключей не равно размеру таблицы"


def random_keys(rng: random.Random, n: int, length: int = 8) -> list[str]:
    """n различных случайных строковых ключей фиксированной длины."""
    keys: set[str] = set()
    while len(keys) < n:
        keys.add("".join(rng.choice(string.ascii_lowercase) for _ in range(length)))
    return sorted(keys)


def self_check() -> None:
    """Граничные и типовые случаи + сверка поведения с эталоном dict."""
    t = HashTable()
    assert len(t) == 0
    assert t.get("нет") is None
    assert t.get("нет", "default") == "default"
    t.put("a", 1)
    t.put("a", 2)
    assert len(t) == 1 and t.get("a") == 2
    t.delete("a")
    assert len(t) == 0
    try:
        t.delete("a")
        raise AssertionError("delete отсутствующего ключа обязан дать KeyError")
    except KeyError:
        pass

    # Проверка коллизий: разные ключи могут находиться в одной цепочке.
    collision_table = HashTable(capacity=1)
    collision_table.put("first", 10)
    collision_table.put("second", 20)
    assert collision_table.get("first") == 10
    assert collision_table.get("second") == 20
    collision_table.delete("first")
    assert collision_table.get("second") == 20
    check_invariants(collision_table)

    # Rehash: после массовой вставки α не превышает порога, ключи не теряются.
    t = HashTable()
    rng = random.Random(0)
    inserted_keys = random_keys(rng, 100)
    for number, key in enumerate(inserted_keys):
        t.put(key, number)
    assert len(t) == 100 and t.load_factor <= t._max_load_factor
    for number, key in enumerate(inserted_keys):
        assert t.get(key) == number
    check_invariants(t)

    # Сверка с dict на последовательности случайных операций.
    t, etalon = HashTable(), {}
    keys = random_keys(rng, 40)
    for _ in range(2000):
        key, op = rng.choice(keys), rng.random()
        if op < 0.5:
            value = rng.randint(0, 999)
            t.put(key, value)
            etalon[key] = value
        elif op < 0.8:
            assert t.get(key, -1) == etalon.get(key, -1)
        elif key in etalon:
            t.delete(key)
            del etalon[key]
        else:
            try:
                t.delete(key)
                raise AssertionError("ожидался KeyError")
            except KeyError:
                pass
        assert len(t) == len(etalon)
    for key, value in etalon.items():
        assert t.get(key) == value
    check_invariants(t)
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 4. Эксперимент: гистограмма длин цепочек для двух хеш-функций
# ---------------------------------------------------------------------------


def chain_length_experiment(seed: int, n_keys: int = 2000, capacity: int = 512) -> None:
    """Распределение длин цепочек: poly_hash против bad_hash на одном наборе ключей."""
    rng = random.Random(seed)
    keys = random_keys(rng, n_keys)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for axis, (name, fn) in zip(axes, [("poly_hash", poly_hash), ("bad_hash", bad_hash)]):
        table = HashTable(capacity=capacity, hash_fn=fn, max_load_factor=float("inf"))
        for key in keys:
            table.put(key, 0)
        check_invariants(table)
        lengths = table.chain_lengths()
        print(f"{name}: max цепочка = {max(lengths)}, "
              f"пустых бакетов = {lengths.count(0)} из {capacity}")
        axis.hist(lengths, bins=range(0, max(lengths) + 2), align="left",
                  rwidth=0.85, edgecolor="black")
        axis.set_title(name)
        axis.set_xlabel("Длина цепочки")
        axis.set_ylabel("Количество бакетов")
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle(f"Распределение длин цепочек (n={n_keys}, capacity={capacity})")
    figure.tight_layout()
    figure.savefig("lab08_chain_histograms.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


# ---------------------------------------------------------------------------
# 5. Бенчмарк: среднее время операций от α (методика — docs/reproducibility.md)
# ---------------------------------------------------------------------------

ALPHAS = [0.1, 0.25, 0.5, 0.75, 1.0, 2.0]
CAPACITY = 4096
N_PROBES = 1000
REPEATS = 5


def bench(fn) -> float:
    """Медиана времени выполнения fn() по REPEATS запускам, с прогревом."""
    fn()  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def run_benchmarks(seed: int) -> None:
    """Среднее время get и put при разных α + сравнение со встроенным dict."""
    rng = random.Random(seed)
    results = []
    print("\nмедианное время операций, мкс/операция:")
    for alpha in ALPHAS:
        n = int(CAPACITY * alpha)
        keys = random_keys(rng, n)
        values = list(range(n))
        table = HashTable(capacity=CAPACITY, max_load_factor=float("inf"))
        etalon = {}
        for key, value in zip(keys, values):
            table.put(key, value)
            etalon[key] = value
        probes = [rng.choice(keys) for _ in range(N_PROBES)]

        def probe_table() -> None:
            for key in probes:
                table.get(key)

        def probe_dict() -> None:
            for key in probes:
                etalon.get(key)

        t_table_get = bench(probe_table) / N_PROBES * 1e6
        t_dict_get = bench(probe_dict) / N_PROBES * 1e6

        def insert_table() -> None:
            fresh = HashTable(capacity=CAPACITY, max_load_factor=float("inf"))
            for key, value in zip(keys, values):
                fresh.put(key, value)

        def insert_dict() -> None:
            fresh = {}
            for key, value in zip(keys, values):
                fresh[key] = value

        t_table_put = bench(insert_table) / n * 1e6
        t_dict_put = bench(insert_dict) / n * 1e6
        results.append({
            "alpha": alpha,
            "hash_table_get_us": t_table_get,
            "dict_get_us": t_dict_get,
            "hash_table_put_us": t_table_put,
            "dict_put_us": t_dict_put,
        })
        print(f"α={alpha:>4}: get HashTable={t_table_get:8.3f}, dict={t_dict_get:8.3f}; "
              f"put HashTable={t_table_put:8.3f}, dict={t_dict_put:8.3f}")

    with open("lab08_benchmark_results.csv", "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].plot([r["alpha"] for r in results],
                 [r["hash_table_get_us"] for r in results], marker="o", label="HashTable")
    axes[0].plot([r["alpha"] for r in results],
                 [r["dict_get_us"] for r in results], marker="o", label="dict")
    axes[0].set_title("Операция get")
    axes[0].set_xlabel("Коэффициент загрузки α")
    axes[0].set_ylabel("Время, мкс/операция")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot([r["alpha"] for r in results],
                 [r["hash_table_put_us"] for r in results], marker="o", label="HashTable")
    axes[1].plot([r["alpha"] for r in results],
                 [r["dict_put_us"] for r in results], marker="o", label="dict")
    axes[1].set_title("Операция put")
    axes[1].set_xlabel("Коэффициент загрузки α")
    axes[1].set_ylabel("Время, мкс/операция")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    figure.suptitle("Зависимость времени операций от коэффициента загрузки")
    figure.tight_layout()
    figure.savefig("lab08_benchmark.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    args = ap.parse_args()
    seed = 30 + args.variant
    random.seed(seed)
    print(f"Вариант {args.variant}, seed={seed}")
    print(f"Python: {platform.python_version()}, платформа: {platform.platform()}")
    self_check()
    chain_length_experiment(seed)
    run_benchmarks(seed)
    print("\nСозданы файлы: lab08_chain_histograms.png, lab08_benchmark.png, "
          "lab08_benchmark_results.csv")


if __name__ == "__main__":
    main()
