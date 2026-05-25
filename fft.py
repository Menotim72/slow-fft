import numpy as np
from math import tau


def power_of_two_below(n):
    if not isinstance(n, int):
        raise TypeError
    k = 1
    while k <= n:
        k *= 2
    return k // 2


def zero_pad(v):
    p = power_of_two_below(len(v))
    if p != len(v):
        return np.concatenate([v, np.zeros(2*p-len(v))])
    return v


def fft(v):
    if len(v) == 1:
        return v
    v = zero_pad(v)
    v0 = v[::2]
    v1 = v[1::2]
    f_v0 = fft(v0)
    f_v1 = fft(v1)
    g = np.array([np.exp(-1j*tau*n/len(v))*f_v1[n] for n in range(len(f_v1))])
    f_v = np.concatenate((f_v0+g, f_v0 - g))
    return f_v


x = np.random.randn(1000000)
# x = np.array([1, 2, 3, 4, 5,])
# x = np.cos(np.arange(0, tau, tau/512))
# x = np.array([4, 2, 1, 7, 7, 7, 7, 3, 4, 2, 1, 9, 9, 99, 0, 0])
# x = np.array([0, 1, 0, 0, 0, 0, 0, 0])

a = fft(x)
b = np.fft.fft(zero_pad(x))
print(np.linalg.norm(b - a))

# print(np.round(fft(x), 3))
