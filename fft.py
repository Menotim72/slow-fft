import numpy as np
from math import tau


def power_of_two_below(n):
    if not isinstance(n, int):
        raise TypeError
    k = 1
    while k < n:
        k *= 2
    return k


def bit_reverse(v):
    if len(v.shape) != 1:
        raise ValueError
    if not power_of_two_below(len(v)) == len(v):
        raise ValueError

    temp1 = v[:]
    temp2 = np.zeros(len(v), dtype=v.dtype)

    def proc(fro, to, st, end):
        if (end - st) == 1:
            to[st] = fro[st]
            return to
        for i in range((end - st)//2):
            to[st + i] = fro[st + 2*i]
            to[st + (end - st)//2 + i] = fro[st + 2*i + 1]
        mean = (st + end) // 2
        proc(to, fro, st, mean)
        return proc(to, fro, mean, end)

    return proc(temp1, temp2, 0, len(v))


def fft(v):

    def fft_step(fro, to, st, end):
        # does a step in fft on a v that has been bit reversed,
        # on indices st to end
        if end - st == 1:
            to[st] = fro[st]
            return to
        mean = (st + end) // 2
        g = fro[st:mean]
        h = cur_omega*fro[mean:end]
        to[st:mean] = g + h
        to[mean:end] = g - h
        return to

    l = len(v)
    p = power_of_two_below(l)
    if p != l:
        v = np.concatenate([v, np.zeros(2*p-l)])
    omega = np.exp((-1j*tau/len(v))*np.arange(len(v)//2))
    v = v.astype(complex)
    temp1 = bit_reverse(v)
    temp2 = np.zeros(len(v), dtype=temp1.dtype)
    order = 2
    while order <= len(v):
        cur_omega = omega[::2*len(omega)//order]
        for st in range(0, len(v), order):
            fft_step(temp1, temp2, st, st+order)
        temp1, temp2 = temp2, temp1
        order *= 2
    return temp1


x = np.random.randn(100000)
# x = np.cos(np.arange(0, tau, tau/512))
# x = np.array([4, 2, 1, 7, 7, 7, 7, 3, 4, 2, 1, 9, 9, 99, 0, 0])
a = fft(x)
r = len(x)
p = power_of_two_below(r)
if p != r:
    r = 2*p
b = np.fft.fft(x, r)
print(np.linalg.norm(b - a))

# print(np.round(fft(x), 3))
