#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ЛР 7. Сравнительный анализ КМП, Рабина–Карпа и Бойера–Мура — стартовая заготовка.

Заполненная реализация лабораторной работы по КИМ-07.
Реализация включает проверку корректности и сравнительный бенчмарк.

Соглашения:
- каждая функция поиска возвращает пару (occurrences, comparisons):
  список ВСЕХ индексов вхождений шаблона (включая перекрывающиеся,
  по возрастанию) и число выполненных сравнений символов;
- пустой шаблон считаем не встречающимся: возвращаем ([], 0);
- таблицу плохого символа стройте словарём {символ: индекс}, а не списком
  на 256 позиций — тексты могут содержать произвольные символы Юникода.

Запуск: python lab07-substring-search-completed.py --variant N
"""
from __future__ import annotations

import argparse
import csv
import random
import statistics
import time

# ---------------------------------------------------------------------------
# 1. Алгоритмы поиска подстрок (реализуются вручную, без re и str.find
#    в основной части; str.find используется только в эталоне для сверки)
# ---------------------------------------------------------------------------


def naive_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Наивный поиск: O((n - m + 1) * m), где n — длина текста, m — шаблона."""
    n, m = len(text), len(pattern)
    if m == 0 or m > n:
        return [], 0

    occurrences = []
    comparisons = 0
    for start in range(n - m + 1):
        j = 0
        while j < m:
            comparisons += 1
            if text[start + j] != pattern[j]:
                break
            j += 1
        if j == m:
            occurrences.append(start)
    return occurrences, comparisons


def prefix_function(pattern: str) -> list[int]:
    """Префикс-функция шаблона: pi[i] — длина наибольшего собственного
    префикса подстроки pattern[:i+1], совпадающего с её суффиксом.

    Построение работает за O(m): каждый символ шаблона добавляется
    в текущую границу не более одного раза, а откаты выполняются по pi.
    """
    pi = [0] * len(pattern)
    j = 0
    for i in range(1, len(pattern)):
        while j > 0 and pattern[i] != pattern[j]:
            j = pi[j - 1]
        if pattern[i] == pattern[j]:
            j += 1
        pi[i] = j
    return pi


def kmp_search(text: str, pattern: str) -> tuple[list[int], int]:
    """КМП: O(n + m) времени и O(m) дополнительной памяти."""
    n, m = len(text), len(pattern)
    if m == 0 or m > n:
        return [], 0

    pi = prefix_function(pattern)
    occurrences = []
    comparisons = 0
    j = 0
    for i in range(n):
        while j > 0:
            comparisons += 1
            if text[i] == pattern[j]:
                break
            j = pi[j - 1]
        if j == 0:
            comparisons += 1
            if text[i] == pattern[j]:
                j += 1
        else:
            # Сравнение text[i] == pattern[j] уже выполнено в while.
            j += 1

        if j == m:
            occurrences.append(i - m + 1)
            j = pi[j - 1]
    return occurrences, comparisons


def rabin_karp_search(text: str, pattern: str,
                      base: int = 256, mod: int = 1_000_000_007) -> tuple[list[int], int]:
    """Поиск Рабина–Карпа с полиномиальным хешем по модулю mod.

    Хеш окна пересчитывается за O(1) при сдвиге на один символ.
    При совпадении хешей ОБЯЗАТЕЛЬНА посимвольная проверка окна:
    равенство хешей не гарантирует равенства строк (коллизии).
    Средняя сложность O(n + m) при редких совпадениях хешей;
    худшая — O(n * m), если много коллизий/совпадающих хешей.
    """
    n, m = len(text), len(pattern)
    if m == 0 or m > n:
        return [], 0
    if mod <= 1:
        raise ValueError("mod должен быть больше 1")
    if base <= 0:
        raise ValueError("base должен быть положительным")

    high = pow(base, m - 1, mod)
    pattern_hash = 0
    window_hash = 0
    for i in range(m):
        pattern_hash = (pattern_hash * base + ord(pattern[i])) % mod
        window_hash = (window_hash * base + ord(text[i])) % mod

    occurrences = []
    comparisons = 0
    for start in range(n - m + 1):
        if pattern_hash == window_hash:
            # Хеш — только быстрый фильтр: обязательно проверяем символы.
            j = 0
            while j < m:
                comparisons += 1
                if text[start + j] != pattern[j]:
                    break
                j += 1
            if j == m:
                occurrences.append(start)

        if start < n - m:
            window_hash = (
                (window_hash - ord(text[start]) * high) * base
                + ord(text[start + m])
            ) % mod
    return occurrences, comparisons


def bad_char_table(pattern: str) -> dict[str, int]:
    """Таблица плохого символа: для каждого символа шаблона — индекс его
    последнего вхождения в pattern. Используется Бойером–Муром для сдвига.
    """
    last = {}
    for index, char in enumerate(pattern):
        last[char] = index
    return last


def boyer_moore_search(text: str, pattern: str) -> tuple[list[int], int]:
    """Поиск Бойера–Мура: сравнение с конца шаблона, сдвиг по эвристике
    плохого символа (сдвиг всегда не меньше 1).

    Эвристика хорошего суффикса также используется; на практике часто
    пропускает несколько позиций. Худший случай без оптимизации Galil —
    O(n * m), среднее поведение обычно существенно быстрее.
    """
    n, m = len(text), len(pattern)
    if m == 0 or m > n:
        return [], 0

    last = bad_char_table(pattern)

    # Предобработка сильных суффиксных сдвигов (good suffix).
    # shift[j + 1] — сдвиг после несовпадения в позиции j.
    shift = [0] * (m + 1)
    border = [0] * (m + 1)
    i, j = m, m + 1
    border[i] = j
    while i > 0:
        while j <= m and pattern[i - 1] != pattern[j - 1]:
            if shift[j] == 0:
                shift[j] = j - i
            j = border[j]
        i -= 1
        j -= 1
        border[i] = j

    j = border[0]
    for i in range(m + 1):
        if shift[i] == 0:
            shift[i] = j
        if i == j:
            j = border[j]

    occurrences = []
    comparisons = 0
    start = 0
    while start <= n - m:
        j = m - 1
        while j >= 0:
            comparisons += 1
            if pattern[j] != text[start + j]:
                break
            j -= 1

        if j < 0:
            occurrences.append(start)
            start += max(1, shift[0])
        else:
            bad_shift = j - last.get(text[start + j], -1)
            good_shift = shift[j + 1]
            start += max(1, bad_shift, good_shift)

    return occurrences, comparisons


# ---------------------------------------------------------------------------
# 2. Репрезентативные тесты и инварианты (шаги 1–3 методики верификации)
# ---------------------------------------------------------------------------


def reference_occurrences(text: str, pattern: str) -> list[int]:
    """Эталон из стандартной библиотеки: все вхождения через str.find
    с шагом 1 (перекрывающиеся вхождения учитываются)."""
    if not pattern:
        return []
    result = []
    pos = text.find(pattern)
    while pos != -1:
        result.append(pos)
        pos = text.find(pattern, pos + 1)
    return result


def self_check() -> None:
    """Граничные и типовые случаи + сверка всех алгоритмов с эталоном."""
    # эталон сам по себе должен вести себя ожидаемо
    assert reference_occurrences("aaaa", "aa") == [0, 1, 2]
    assert reference_occurrences("abc", "abcd") == []

    # префикс-функция: классические примеры (проверьте вручную на бумаге)
    assert prefix_function("abcabcd") == [0, 0, 0, 1, 2, 3, 0]
    assert prefix_function("aabaaab") == [0, 1, 0, 1, 2, 2, 3]

    algorithms = [naive_search, kmp_search, rabin_karp_search, boyer_moore_search]
    for search in algorithms:
        name = search.__name__
        occ, _ = search("aaaa", "aa")
        assert occ == [0, 1, 2], f"{name}: перекрывающиеся вхождения теряются"
        occ, _ = search("abc", "abc")
        assert occ == [0], f"{name}: шаблон, равный тексту"
        occ, _ = search("abc", "abcd")
        assert occ == [], f"{name}: шаблон длиннее текста"
        occ, _ = search("", "a")
        assert occ == [], f"{name}: пустой текст"
        occ, _ = search("abc", "")
        assert occ == [], f"{name}: пустой шаблон (инвариант заготовки)"

    # сверка с эталоном на случайных строках над малым алфавитом:
    # короткий алфавит провоцирует и перекрытия, и коллизии хешей
    rng = random.Random(0)
    for _ in range(300):
        text = "".join(rng.choice("ab") for _ in range(rng.randint(1, 60)))
        pattern = "".join(rng.choice("ab") for _ in range(rng.randint(1, 5)))
        expected = reference_occurrences(text, pattern)
        for search in algorithms:
            occ, comparisons = search(text, pattern)
            assert occ == expected, (
                f"{search.__name__}: text={text!r}, pattern={pattern!r}, "
                f"получено {occ}, ожидалось {expected}"
            )
            assert comparisons >= 0
    print("self_check: OK")


# ---------------------------------------------------------------------------
# 3. Данные по варианту и бенчмарк (методика — docs/reproducibility.md;
#    полные наборы по варианту генерирует scripts/generate_data.py)
# ---------------------------------------------------------------------------

TEXT_SIZE = 100_000
PATTERN_LENGTHS = [4, 16, 64]
REPEATS = 5

# небольшой лексикон для естественно-подобного текста (частоты символов
# и длины слов ближе к обычному тексту, чем равномерный случайный шум)
LEXICON = [
    "data", "search", "pattern", "index", "hash", "log", "event", "system",
    "error", "server", "signal", "buffer", "stream", "packet", "record",
]


def make_small_alphabet_text(rng: random.Random, length: int) -> str:
    """Текст над малым алфавитом {a, b} — худший режим для наивного поиска."""
    return "".join(rng.choice("ab") for _ in range(length))


def make_natural_text(rng: random.Random, length: int) -> str:
    """Естественно-подобный текст: случайные слова лексикона через пробел."""
    words = []
    total = 0
    while total < length:
        word = rng.choice(LEXICON)
        words.append(word)
        total += len(word) + 1
    return " ".join(words)[:length]


def plant_pattern(rng: random.Random, text: str, pattern: str, count: int) -> str:
    """Вставить count гарантированных вхождений шаблона в копию текста."""
    chars = list(text)
    for _ in range(count):
        pos = rng.randrange(0, len(chars) - len(pattern) + 1)
        chars[pos:pos + len(pattern)] = pattern
    return "".join(chars)


def bench(search, text: str, pattern: str) -> float:
    """Медиана времени выполнения search(text, pattern) по REPEATS запускам."""
    search(text, pattern)  # прогрев — не учитывается
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        search(text, pattern)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def run_benchmarks(seed: int) -> None:
    rng = random.Random(seed)
    texts = {
        "малый алфавит (ab)": make_small_alphabet_text(rng, TEXT_SIZE),
        "естественно-подобный": make_natural_text(rng, TEXT_SIZE),
    }
    algorithms = [
        ("наивный", naive_search),
        ("КМП", kmp_search),
        ("Рабин–Карп", rabin_karp_search),
        ("Бойер–Мур", boyer_moore_search),
    ]
    benchmark_rows = []
    for text_name, text in texts.items():
        for m in PATTERN_LENGTHS:
            # шаблон берём из самого текста (вхождение гарантировано)
            # и дополнительно вставляем ещё несколько копий
            start = rng.randrange(0, len(text) - m + 1)
            pattern = text[start:start + m]
            sample = plant_pattern(rng, text, pattern, 5)
            print(f"\nТекст: {text_name}, |T| = {len(sample)}, |P| = {m}")
            for name, search in algorithms:
                occurrences, comparisons = search(sample, pattern)
                t = bench(search, sample, pattern)
                print(f"  {name:<12} вхождений = {len(occurrences):>5}  "
                      f"сравнений = {comparisons:>10}  t = {t:.6f} c")
                benchmark_rows.append({
                    "text_type": text_name,
                    "pattern_length": m,
                    "algorithm": name,
                    "occurrences": len(occurrences),
                    "comparisons": comparisons,
                    "median_seconds": t,
                })

    # Сохраняем измерения в CSV для дальнейшего анализа и отчёта.
    with open("lab07_benchmark_results.csv", "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=benchmark_rows[0].keys())
        writer.writeheader()
        writer.writerows(benchmark_rows)

    # Строим графики сравнений и времени, если matplotlib доступен.
    try:
        import matplotlib.pyplot as plt

        for metric, ylabel, filename in (
            ("comparisons", "Число сравнений символов", "lab07_comparisons.png"),
            ("median_seconds", "Медианное время, с", "lab07_time.png"),
        ):
            fig, axes = plt.subplots(1, 2, figsize=(13, 5))
            for axis, (text_name, _) in zip(axes, texts.items()):
                for name, _search in algorithms:
                    points = [
                        row for row in benchmark_rows
                        if row["text_type"] == text_name and row["algorithm"] == name
                    ]
                    axis.plot(
                        [row["pattern_length"] for row in points],
                        [row[metric] for row in points],
                        marker="o",
                        label=name,
                    )
                axis.set_title(text_name)
                axis.set_xlabel("Длина шаблона")
                axis.set_ylabel(ylabel)
                axis.grid(True)
                axis.legend()
            fig.tight_layout()
            fig.savefig(filename, dpi=150)
            plt.close(fig)
        print("\\nФайлы результатов: lab07_benchmark_results.csv, "
              "lab07_comparisons.png, lab07_time.png")
    except ImportError:
        print("\\nmatplotlib не установлен: CSV сохранён, графики не построены. "
              "Установите matplotlib командой: python -m pip install matplotlib")

    print("\\nКраткая интерпретация:")
    print("- На малом алфавите часто возникают длинные частичные совпадения, "
          "поэтому наивный поиск может выполнять много сравнений.")
    print("- КМП сохраняет линейную сложность O(n + m), не перепроверяя "
          "уже сопоставленные символы.")
    print("- Рабин–Карп обычно близок к линейному времени; посимвольная "
          "проверка при совпадении хешей защищает от ложных результатов.")
    print("- Бойер–Мур использует сравнение с конца и две эвристики; "
          "на длинных шаблонах и больших алфавитах он часто пропускает "
          "несколько позиций за один шаг.")
    print("- Теоретические оценки нужно сопоставлять с фактическими "
          "сравнениями и медианным временем для каждого типа текста.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", type=int, required=True, help="номер варианта")
    args = ap.parse_args()
    seed = 30 + args.variant
    random.seed(seed)
    self_check()
    run_benchmarks(seed)


if __name__ == "__main__":
    main()
