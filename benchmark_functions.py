import numpy as np

def sphere(x):
    return np.sum(x**2)

def ackley(x, a=20, b=0.2, c=2*np.pi):
    d = len(x)
    sum1 = np.sum(x**2)
    sum2 = np.sum(np.cos(c*x))
    term1 = -a * np.exp(-b * np.sqrt(sum1/d))
    term2 = -np.exp(sum2/d)
    return term1 + term2 + a + np.exp(1)

def rastrigin(x):
    return np.sum(x**2 - 10 * np.cos(2 * np.pi * x) + 10)

def rosenbrock(x):
    return np.sum(100.0*(x[1:]-x[:-1]**2.0)**2.0 + (1-x[:-1])**2.0)

def griewank(x):
    sum_sq = np.sum(x**2)
    prod_cos = np.prod(np.cos(x / np.sqrt(np.arange(1, len(x) + 1))))
    return sum_sq / 4000 - prod_cos + 1

def schwefel(x):
    return 418.9829 * len(x) - np.sum(x * np.sin(np.sqrt(np.abs(x))))

def levy(x):
    w = 1 + (x - 1) / 4
    term1 = (np.sin(np.pi * w[0]))**2
    term3 = (w[-1] - 1)**2 * (1 + (np.sin(2 * np.pi * w[-1]))**2)
    wi = w[:-1]
    term2 = np.sum((wi - 1)**2 * (1 + 10 * (np.sin(np.pi * wi + 1))**2))
    return term1 + term2 + term3

def michalewicz(x, m=10):
    i = np.arange(1, len(x) + 1)
    return -np.sum(np.sin(x) * (np.sin(i * x**2 / np.pi))**(2 * m))

def zakharov(x):
    sum1 = np.sum(x**2)
    sum2 = np.sum(0.5 * np.arange(1, len(x) + 1) * x)
    return sum1 + sum2**2 + sum2**4

def dixon_price(x):
    term1 = (x[0] - 1)**2
    i = np.arange(2, len(x) + 1)
    term2 = np.sum(i * (2 * x[1:]**2 - x[:-1])**2)
    return term1 + term2

# Define a dictionary of functions and their typical bounds
functions = {
    'sphere': {'func': sphere, 'bounds': [-10, 10]},
    'ackley': {'func': ackley, 'bounds': [-32.768, 32.768]},
    'rastrigin': {'func': rastrigin, 'bounds': [-5.12, 5.12]},
    'rosenbrock': {'func': rosenbrock, 'bounds': [-5, 10]},
    'griewank': {'func': griewank, 'bounds': [-600, 600]},
    'schwefel': {'func': schwefel, 'bounds': [-500, 500]},
    'levy': {'func': levy, 'bounds': [-10, 10]},
    'michalewicz': {'func': michalewicz, 'bounds': [0, np.pi]},
    'zakharov': {'func': zakharov, 'bounds': [-5, 10]},
    'dixon_price': {'func': dixon_price, 'bounds': [-10, 10]}
}
