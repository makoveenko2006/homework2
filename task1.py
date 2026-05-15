import random
import time
import csv
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import List, Tuple
import multiprocessing as mp

@dataclass
class ExperimentResult:
    """Клас для зберігання результатів експерименту"""
    N: int
    M: int
    time_seconds: float
    pi_approximation: float

def monte_carlo_pi_batch(batch_size: int) -> int:
    """
    Обчислює кількість точок, що потрапили в коло, для заданого батчу.
    
    Args:
        batch_size: кількість точок для генерації
        
    Returns:
        кількість точок всередині кола
    """
    inside_circle = 0
    
    for _ in range(batch_size):
        x = random.random()
        y = random.random()
        
        # Перевіряємо чи точка знаходиться всередині одиничного кола
        if x * x + y * y <= 1.0:
            inside_circle += 1
            
    return inside_circle

def parallel_monte_carlo_pi(N: int, M: int) -> Tuple[float, float]:
    """
    Паралельне обчислення π методом Монте-Карло.
    
    Args:
        N: загальна кількість точок
        M: кількість паралельних потоків
        
    Returns:
        Tuple[float, float]: (наближення π, час виконання в секундах)
    """
    # Обчислюємо розмір батчу для кожного потоку
    batch_size = N // M
    remaining = N % M  # Залишкові точки, якщо N не ділиться на M
    
    batch_sizes = [batch_size] * M
    if remaining > 0:
        # Додаємо залишкові точки до першого батчу
        batch_sizes[0] += remaining
    
    start_time = time.time()
    
    total_inside = 0
    
    # Використовуємо ThreadPoolExecutor для паралельного виконання
    with ThreadPoolExecutor(max_workers=M) as executor:
        # Створюємо futures для кожного батчу
        futures = [executor.submit(monte_carlo_pi_batch, size) 
                  for size in batch_sizes]
        
        # Збираємо результати
        for future in as_completed(futures):
            total_inside += future.result()
    
    # Обчислюємо π
    pi_approximation = 4.0 * total_inside / N
    
    end_time = time.time()
    execution_time = end_time - start_time
    
    return pi_approximation, execution_time

def format_number(n: int) -> str:
    """Форматує число для кращого відображення"""
    if n >= 1_000_000_000:
        return f"{n/1_000_000_000:.1f}B"
    elif n >= 1_000_000:
        return f"{n/1_000_000:.1f}M"
    else:
        return str(n)

def run_experiments(N_values: List[int], M_values: List[int], 
                   output_file: str = "results/pi_monte_carlo_parallel_results.csv") -> List[ExperimentResult]:
    """
    Запускає всі експерименти та зберігає результати.
    
    Args:
        N_values: список кількості точок для тестування
        M_values: список кількості потоків для тестування
        output_file: шлях до файлу з результатами
    
    Returns:
        список результатів експериментів
    """
    results = []
    
    # Створюємо директорію для результатів, якщо вона не існує
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    print(f"Починаємо експерименти...")
    print(f"Загальна кількість комбінацій: {len(N_values) * len(M_values)}")
    print("-" * 80)
    
    for N in N_values:
        for M in M_values:
            print(f"Запуск: N={format_number(N)}, M={M}...", end=" ")
            
            pi_approx, exec_time = parallel_monte_carlo_pi(N, M)
            
            result = ExperimentResult(
                N=N,
                M=M,
                time_seconds=exec_time,
                pi_approximation=pi_approx
            )
            results.append(result)
            
            print(f"π ≈ {pi_approx:.8f}, час: {exec_time:.4f}с")
    
    # Зберігаємо результати в CSV
    save_results_to_csv(results, output_file)
    
    return results

def save_results_to_csv(results: List[ExperimentResult], output_file: str):
    """
    Зберігає результати у форматі CSV з транспонованою таблицею.
    
    Args:
        results: список результатів експериментів
        output_file: шлях до файлу CSV
    """
    # Отримуємо унікальні значення N та M
    N_values = sorted(set(r.N for r in results), reverse=True)
    M_values = sorted(set(r.M for r in results))
    
    # Створюємо матрицю для швидкого доступу
    time_matrix = {}
    for r in results:
        time_matrix[(r.N, r.M)] = r.time_seconds
    
    with open(output_file, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        
        # Записуємо заголовки
        header = ['N/M'] + [str(M) for M in M_values]
        writer.writerow(header)
        
        # Заповнюємо дані (N по вертикалі, M по горизонталі)
        for N in N_values:
            row = [str(N)]
            for M in M_values:
                time_val = time_matrix.get((N, M), 0)
                row.append(f"{time_val:.4f}")
            writer.writerow(row)
    
    print(f"\nРезультати збережено у файл: {output_file}")

def print_results_summary(results: List[ExperimentResult]):
    """Виводить зведену таблицю результатів у консоль"""
    # Отримуємо унікальні значення
    N_values = sorted(set(r.N for r in results), reverse=True)
    M_values = sorted(set(r.M for r in results))
    
    # Створюємо матрицю
    time_matrix = {}
    pi_matrix = {}
    for r in results:
        time_matrix[(r.N, r.M)] = r.time_seconds
        pi_matrix[(r.N, r.M)] = r.pi_approximation
    
    print("\n" + "="*80)
    print("РЕЗУЛЬТАТИ ЕКСПЕРИМЕНТІВ (Час виконання в секундах)")
    print("="*80)
    
    # Виводимо заголовки
    header = f"{'N':>12} |"
    for M in M_values:
        header += f" M={M:<4} |"
    print(header)
    print("-" * len(header))
    
    # Виводимо дані
    for N in N_values:
        row = f"{format_number(N):>12} |"
        for M in M_values:
            time_val = time_matrix.get((N, M), 0)
            row += f" {time_val:>7.4f} |"
        print(row)
    
    print("\n" + "="*80)
    print("ТОЧНІСТЬ ОБЧИСЛЕННЯ π")
    print("="*80)
    for N in N_values:
        # Для точності використовуємо максимальну кількість потоків
        pi_val = pi_matrix.get((N, M_values[-1]), 0)
        error = abs(pi_val - 3.141592653589793)
        print(f"N={format_number(N):>12}: π ≈ {pi_val:.10f}, похибка = {error:.10f}")

def main():
    """Головна функція"""
    # Визначаємо параметри експериментів
    N_values = [
        1_000_000,      # 1M
        10_000_000,     # 10M
        100_000_000,    # 100M
        1_000_000_000,  # 1B
        # Коментуємо дуже великі значення для швидшого тестування
        # Розкоментуйте для повного експерименту
        # 10_000_000_000,  # 10B
        # 100_000_000_000, # 100B
    ]
    
    M_values = [1, 2, 4, 8, 16, 32, 64, 128]
    
    # Перевіряємо кількість доступних ядер
    available_cores = mp.cpu_count()
    print(f"Доступно ядер процесора: {available_cores}")
    print(f"Максимальна кількість потоків для тесту: {max(M_values)}")
    
    # Запускаємо експерименти
    results = run_experiments(
        N_values=N_values,
        M_values=M_values,
        output_file="results/pi_monte_carlo_parallel_results.csv"
    )
    
    # Виводимо результати
    print_results_summary(results)
    
    print("\nЕксперименти завершено!")

if __name__ == "__main__":
    main()