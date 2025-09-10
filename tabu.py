import numpy as np
import time
from collections import deque

def tabu_search(obj_func, bounds, max_iter, tenure, n_size, init_sol=None, verbose=False):
    n_dim = bounds.shape[0]
    
    curr_sol = np.random.uniform(bounds[:, 0], bounds[:, 1], n_dim) if init_sol is None else np.array(init_sol)
    best_sol, best_fit = curr_sol, obj_func(curr_sol)
    
    tabu = deque(maxlen=tenure)
    history = [best_fit]
    
    if verbose:
        print(f"Initial Solution: {np.round(curr_sol, 4)}")
        print(f"Initial Fitness: {best_fit:.4f}\n" + "-" * 30)

    for i in range(max_iter):
        step = (bounds[:, 1] - bounds[:, 0]) * 0.1 / (i + 1)
        
        hood = [np.clip(curr_sol + np.random.uniform(-step, step, n_dim), bounds[:, 0], bounds[:, 1]) for _ in range(n_size)]
        
        best_cand, best_cand_fit = None, float('inf')

        for cand in hood:
            cand_fit = obj_func(cand)
            if cand_fit < best_cand_fit and (cand_fit < best_fit or tuple(cand) not in tabu):
                best_cand, best_cand_fit = cand, cand_fit

        if best_cand is not None:
            curr_sol = best_cand
            tabu.append(tuple(curr_sol))
            if best_cand_fit < best_fit:
                best_sol, best_fit = curr_sol, best_cand_fit
        
        history.append(best_fit)
        
        if verbose and (i + 1) % 100 == 0:
            print(f"Iter {i + 1}/{max_iter} | Best Fitness: {best_fit:.4f}")

    if verbose:
        print("-" * 30 + "\nSearch complete.")
    return best_sol, best_fit, history


if __name__ == '__main__':
    import sys
    import time
    import numpy as np

    # Read the code from stdin and execute it
    input_code = sys.stdin.read()
    
    # A dictionary to hold the loaded functions
    loaded_namespace = {}
    exec(input_code, loaded_namespace)
    
    # Get the functions dictionary
    functions = loaded_namespace['functions']

    DIMS = 5
    MAX_ITER = 1000
    TENURE = 20
    N_SIZE = 50

    with open('output.txt', 'w') as f:
        f.write("Tabu Search Benchmark Results\n")
        f.write("="*30 + "\n\n")

        for name, data in functions.items():
            print(f"Running Tabu Search for {name} function...")
            
            func = data['func']
            bounds = np.array([data['bounds']] * DIMS)

            start = time.time()
            
            best_sol, best_fit, history = tabu_search(
                obj_func=func,
                bounds=bounds,
                max_iter=MAX_ITER,
                tenure=TENURE,
                n_size=N_SIZE,
                verbose=False
            )
            
            end = time.time()

            f.write(f"--- {name} ---\n")
            f.write(f"Elapsed Time: {end - start:.4f} seconds\n")
            f.write(f"Best Solution Found: {np.round(best_sol, 4)}\n")
            f.write(f"Best Fitness Found: {best_fit:.6f}\n\n")
            
            print(f"Finished {name}. Results written to output.txt")