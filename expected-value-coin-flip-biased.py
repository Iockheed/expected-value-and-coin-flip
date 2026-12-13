import numpy as snoopy


def expectedvalue():
    rng = snoopy.random.default_rng(7)
    p = 3 / 32
    ev = p * 1 + (1 - p) * (-1)

    def simulate_pnl(rng, p):
        spins = rng.random((1000, 1000))
        return snoopy.where(spins < p, 1, -1)

    def get_paths(pnl):
        return pnl.cumsum(axis=1)

    def get_casino_pnl(pnl):
        return -pnl.sum()

    pnl = simulate_pnl(rng, p)
    paths = get_paths(pnl)
    casino = get_casino_pnl(pnl)

    print("-----------------------------------")
    print(f"Probability of winning: {p:.2%}")
    print(f"Probability of losing: {1 - p:.2%}")
    print(f"Expected player return per spin: {ev:.4f} units")
    print(f"Total simulated spins: {pnl.size:,}")
    print(f"Total casino profit: {casino:,} units")


expectedvalue()


def coinflips():
    rng = snoopy.random.default_rng(52)
    heads = rng.random(1000) < 0.5

    step = snoopy.where(heads, 1, -1)
    price = 100 + step.cumsum()

    p = 19 / 37
    drift = p * 1 + (1 - p) * (-1)

    up = rng.random((1000, 4000)) < p
    walks = snoopy.where(up, 1, -1).cumsum(axis=1)

    below = (walks < 0).mean(axis=0)

    print("\n-----------------------------------")
    print(f"Starting price: 100")
    print(f"Number of steps: {len(step):,}")
    print(f"Highest observed price: {price.max()}")
    print(f"Lowest observed price: {price.min()}")
    print(f"Final price: {price[-1]}")

    print("\n-----------------------------------")
    print(f"Probability of moving up: {p:.2%}")
    print(f"Probability of moving down: {1 - p:.2%}")
    print(f"Expected price change per step: {drift:+.4f}")
    print(f"Number of simulated paths: {walks.shape[0]:,}")
    print(f"Steps per path: {walks.shape[1]:,}")

    print("\nPercentage of paths below their starting value:")
    print(f"After 25 steps: {below[24]:.2%}")
    print(f"After 1,000 steps: {below[999]:.2%}")
    print(f"After 4,000 steps: {below[3999]:.2%}")


coinflips()