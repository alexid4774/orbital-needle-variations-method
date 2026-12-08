"""Сравнение трёх манёвров скругления орбиты методом игольчатых вариаций."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

OUTPUT = Path(__file__).resolve().parent
MU = 3.986004418e14
ACCELERATION = 2e-4  # м/с²
DAY = 86400
TAU = 2 * np.pi
SMOOTH_WIDTH = 0.002
FINE = 5e-13
CELLS_PER_REV = 20
SAMPLES_PER_CELL = 48
MAX_UPDATES = 16
MIN_GAIN = 1e-8


def make_case(label, a0, e0, goal, alpha=None):
    omega = np.sqrt(MU / a0**3)
    factor = 1.5 if alpha is None else 6 * np.sin(np.pi * alpha) / np.pi
    target = 0 if goal == 1e-5 else goal
    rp = 1 - e0
    return dict(label=label, a0=a0, e0=e0, goal=goal, alpha=alpha, omega=omega,
                acceleration=ACCELERATION / (a0 * omega**2),
                reference_time=(e0 - target) * omega * a0 / (factor * ACCELERATION),
                initial_state=np.array([rp, 0., 0., np.sqrt(2 / rp - 1)]))

CASES = (make_case("ГСО: непрерывная тяга", 42164000, 0.45, 1e-5), make_case("ГСО: окно 35% витка", 42164000, 0.45, 1e-5, 0.35),
    make_case("НОО: окно 30% витка", 6771000, 0.01, 0.001, 0.30))


def elements(z):
    x, y, vx, vy = z
    radius = np.hypot(x, y)
    speed_sq = vx * vx + vy * vy
    radial = x * vx + y * vy
    factor = speed_sq - 1 / radius
    eccentricity = np.hypot(factor * x - radial * vx, factor * y - radial * vy)
    return eccentricity, 1 / (2 / radius - speed_sq)


def switching_signal(z):
    x, y, vx, vy = z
    # Знак сигнала противоположен знаку суммы эксцентриситета и косинуса истинной аномалии.
    return 1 / np.hypot(x, y) - (vx * vx + vy * vy)


def clock_segments(case, start, end):
    """Отсчитываем окна по начальному периоду на всём протяжении манёвра."""
    left = start
    for orbit in range(int(start / TAU), int(end / TAU) + 1):
        turn_on = (orbit + (1 - case['alpha']) / 2) * TAU
        turn_off = (orbit + (1 + case['alpha']) / 2) * TAU
        if turn_off <= left:
            continue
        if turn_on >= end:
            break
        if turn_on > left:
            yield left, turn_on, 0
        left = min(turn_off, end)
        yield max(start, turn_on), left, 1
    if left < end:
        yield left, end, 0


def control_grid(case):
    # Делим каждый опорный виток на 20 интервалов.
    horizon = case['reference_time'] * case['omega']
    width = TAU / CELLS_PER_REV
    edges = np.r_[np.arange(0.0, horizon, width), horizon]
    groups = [np.arange(i, min(i + CELLS_PER_REV, len(edges) - 1))
              for i in range(0, len(edges) - 1, CELLS_PER_REV)]
    return edges, groups


def integrate(case, edges, commands):
    intervals = np.linspace(edges[:-1], edges[1:], SAMPLES_PER_CELL + 1).T
    grid = np.r_[intervals[:, :-1].ravel(), edges[-1]]
    state = case['initial_state']
    trajectory = [state[:, None]]
    # Объединяем соседние интервалы с одинаковой тягой для интегрирования.
    changes = np.r_[0, np.flatnonzero(np.diff(commands)) + 1, len(commands)]
    for left, right in zip(changes[:-1], changes[1:]):
        strength = case['acceleration'] * commands[left]

        def rhs(_, z):
            x, y, vx, vy = z
            gravity = -1 / np.hypot(x, y)**3
            tangent = strength / np.hypot(vx, vy)
            return [vx, vy, gravity * x + tangent * vx, gravity * y + tangent * vy]

        begin, end = left * SAMPLES_PER_CELL, right * SAMPLES_PER_CELL
        solution = solve_ivp(
            rhs, (grid[begin], grid[end]), state, method="DOP853",
            t_eval=grid[begin + 1:end + 1], rtol=2e-11, atol=2e-12, max_step=TAU / 45)
        if not solution.success:
            raise RuntimeError(solution.message)
        state = solution.y[:, -1]
        trajectory.append(solution.y)
    return grid, np.concatenate(trajectory, axis=1)


def sensitivity(case, grid, trajectory, commands):
    r, v = trajectory[:2].T, trajectory[2:].T
    radius = np.linalg.norm(r, axis=1)
    speed = np.linalg.norm(v, axis=1)
    v_hat = v / speed[:, None]
    identity = np.eye(2)[None, :, :]
    gravity_jac = (3 * r[:, :, None] * r[:, None, :] / radius[:, None, None]**5
                   - identity / radius[:, None, None]**3)
    thrust_jac = ((identity - v_hat[:, :, None] * v_hat[:, None, :])
                  / speed[:, None, None])
    matrices = np.zeros((len(grid), 4, 4))
    matrices[:, :2, 2:] = identity
    matrices[:, 2:, :2] = gravity_jac
    matrices = matrices.transpose(0, 2, 1)
    variations = np.zeros(len(commands))

    # Начальное условие для обратного расчёта это градиент конечного эксцентриситета.
    final_state = trajectory[:, -1]
    eps = 1e-7
    delta = eps * np.eye(4)
    p = (elements(final_state[:, None] + delta)[0]
         - elements(final_state[:, None] - delta)[0]) / (2 * eps)

    def adjoint_rate(i, vector, strength):
        rate = matrices[i] @ vector
        rate[2:] += strength * thrust_jac[i] @ vector[2:]
        return rate

    # Идём по траектории назад и накапливаем чувствительность к команде каждого интервала.
    for right in range(len(grid) - 1, 0, -2):
        middle, left = right - 1, right - 2
        step = grid[right] - grid[left]
        cell = left // SAMPLES_PER_CELL
        strength = case['acceleration'] * commands[cell]
        k1 = adjoint_rate(right, p, strength)
        p2 = p + step / 2 * k1
        k2 = adjoint_rate(middle, p2, strength)
        p3 = p + step / 2 * k2
        k3 = adjoint_rate(middle, p3, strength)
        p4 = p + step * k3
        k4 = adjoint_rate(left, p4, strength)
        gain = (v_hat[right] @ p[2:] + 2 * v_hat[middle] @ (p2[2:] + p3[2:])
                + v_hat[left] @ p4[2:])
        variations[cell] += step / 6 * case['acceleration'] * gain
        p += step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return variations


def cell_budget(case, edges, group):
    if case['alpha'] is None:
        return len(group)
    duration = edges[group[-1] + 1] - edges[group[0]]
    return int(np.floor(case['alpha'] * duration / (TAU / CELLS_PER_REV) + 1e-10))


def propose(case, edges, gradient, commands, groups):
    proposal = np.zeros_like(commands)
    worthwhile = []
    for group in groups:
        cap = cell_budget(case, edges, group)
        # Выбираем интервалы с наибольшим модулем чувствительности в пределах ограничений на виток.
        order = np.argsort(-np.abs(gradient[group]), kind="stable")[:cap]
        selected = group[order]
        proposal[selected] = -np.sign(gradient[selected])
        gain = gradient[group] @ (commands[group] - proposal[group])
        if gain > 0:
            worthwhile.append((gain, group))
    worthwhile.sort(key=lambda item: item[0], reverse=True)
    return proposal, [group for _, group in worthwhile]


def variants(case, edges, commands, proposal, ranked, gradient):
    if not ranked:
        return
    if case['alpha'] is None:
        for fraction in (1, .5, .25, .125, .0625, .03125, .015625, .0078125):
            yield commands + fraction * (proposal - commands)

    size = len(ranked)
    while size:
        selected = np.concatenate(ranked[:size])
        candidate = commands.copy()
        candidate[selected] = proposal[selected]
        yield candidate
        size //= 2

    changes = []
    for group in ranked:
        cap = cell_budget(case, edges, group)
        occupied = group[commands[group] != 0]
        for i in group:
            new = proposal[i]
            if new == commands[i]:
                continue
            gain = gradient[i] * (commands[i] - new)
            drop = None
            if new and not commands[i] and len(occupied) >= cap:
                drop = occupied[np.argmin(commands[occupied] * -gradient[occupied])]
                gain += gradient[drop] * commands[drop]
            if gain > 0:
                changes.append((float(gain), i, drop))

    for _, i, drop in sorted(changes, key=lambda item: item[0], reverse=True)[:12]:
        candidate = commands.copy()
        candidate[i] = proposal[i]
        if drop is not None:
            candidate[drop] = 0
        yield candidate


def optimize(case):
    edges, groups = control_grid(case)
    # Начинаем с выключенного двигателя. Начальная скорость аппарата задана орбитой.
    commands = np.zeros(len(edges) - 1)
    grid, states = integrate(case, edges, commands)
    initial = float(elements(states[:, -1])[0])
    history = [initial]
    for _ in range(MAX_UPDATES):
        gradient = sensitivity(case, grid, states, commands)
        proposal, ranked = propose(case, edges, gradient, commands, groups)
        for candidate in variants(case, edges, commands, proposal, ranked, gradient):
            new_grid, new_states = integrate(case, edges, candidate)
            score = float(elements(new_states[:, -1])[0])
            # Принимаем изменение только после прямого пересчёта траектории.
            if score < history[-1] - MIN_GAIN:
                commands, grid, states = candidate, new_grid, new_states
                history.append(score)
                print(f"{case['label']}: шаг {len(history)-1}: e(T)={score:.9f}", flush=True)
                break
        else:
            break

    if case['alpha'] is not None:
        assert all(np.count_nonzero(commands[group]) <= cell_budget(case, edges, group)
                   for group in groups)
    assert np.all(np.diff(history) < 0)
    return edges, commands, grid, states, history


def compare(case):
    edges, commands, grid, states, history = optimize(case)
    end = edges[-1]
    intervals = [(0., end, 0)] if case['alpha'] is None else list(clock_segments(case, 0., end))
    state = case['initial_state']
    times, states_ref = [], []
    for left, right, command in intervals:
        def rhs(t, z):
            r, v = z[:2], z[2:]
            u = np.tanh(switching_signal(z) / SMOOTH_WIDTH) if case['alpha'] is None else command
            return np.r_[v, -r / np.linalg.norm(r)**3 + case['acceleration'] * u * v / np.linalg.norm(v)]
        sample = np.linspace(left, right, max(2, int((right-left)*42)+2))
        sol = solve_ivp(rhs, (left,right), state, t_eval=sample, method="DOP853",
                        rtol=FINE, atol=FINE/10, max_step=TAU/30)
        if not sol.success:
            raise RuntimeError(sol.message)
        times.append(sol.t)
        states_ref.append(sol.y)
        state = sol.y[:, -1]
    base_t = np.concatenate(times)
    baseline_states = np.concatenate(states_ref, axis=1)
    base_e, _ = elements(baseline_states)
    if case['alpha'] is None:
        baseline_profile = base_t, np.tanh(switching_signal(baseline_states) / SMOOTH_WIDTH)
    else:
        baseline_profile = ([left for left, _, _ in intervals] + [end],
                            [command for _, _, command in intervals])
        baseline_profile = tuple(np.asarray(values) for values in baseline_profile)
    e, a = elements(states)
    radius = np.hypot(states[0], states[1]) * case['a0']
    if radius.min() <= 6371000:
        raise RuntimeError(f"Trajectory reached Earth: {case['label']}")
    elapsed = np.diff(edges)[commands != 0].sum() / edges[-1]
    print(f"{case['label']}  шагов={len(history)-1}  e с нуля={history[0]:.9f} "
          f" e плана={base_e[-1]:.9f}  e поиска={e[-1]:.9f} "
          f" тяга активна {elapsed:.3%}  a(T)={a[-1]*case['a0']/1000:.3f} км "
          f" e_min={e.min():.9f}", flush=True)
    return edges, commands, grid, e, base_t, base_e, history, baseline_profile


def plot_thrust_profiles(comparisons):
    figure, axes = plt.subplots(3, 1, figsize=(13.5, 9.2), layout="constrained")
    figure.suptitle("Тангенциальная тяга на всём интервале манёвра",
                    fontsize=17, fontweight="bold")
    acceleration_mm_s2 = 1000 * ACCELERATION

    for row, (axis, case, data) in enumerate(zip(axes, CASES, comparisons)):
        edges, commands, *_, baseline_profile = data
        baseline_times, baseline_commands = baseline_profile
        unit = 3600 if row == 2 else DAY
        time_label = "ч" if row == 2 else "сут"
        time_scale = case['omega'] * unit
        end = edges[-1] / time_scale

        axis.axhline(0, color="#a8afb5", lw=0.8, zorder=1)
        baseline_style = dict(color="#315b9b", lw=1.35, label="Из лекции" if case['alpha'] is None else "По параметру длительности")
        if case['alpha'] is None:
            axis.plot(baseline_times / time_scale, acceleration_mm_s2 * baseline_commands,
                      **baseline_style)
        else:
            axis.stairs(acceleration_mm_s2 * baseline_commands,
                        baseline_times / time_scale, baseline=None, **baseline_style)

        axis.stairs(acceleration_mm_s2 * commands, edges / time_scale, baseline=None,
                    color="#ff0800", lw=1.2, ls=(0, (3, 1.8)), label="Игольчатые вариации", zorder=4)
        axis.set(xlim=(0, end),
                 ylim=(-1.25 * acceleration_mm_s2, 1.25 * acceleration_mm_s2),
                 yticks=[-acceleration_mm_s2, 0, acceleration_mm_s2],
                 ylabel="Ускорение, мм/с^2", xlabel=f"Время от начала, {time_label}")
        axis.set_title(case['label'], loc="left", fontweight="bold")
        horizon_label = f"{end:.2f}".replace(".", ",")
        axis.set_title(f"0–{horizon_label} {time_label}", loc="right", color="#595f67", fontsize=10)

    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.16), ncol=2,
                   frameon=False, fontsize=10)
    figure.savefig(OUTPUT / "orbit_thrust_profiles.png", dpi=180)


def main():
    comparisons = [compare(case) for case in CASES]
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .22})
    figure, axes = plt.subplots(3, 1, figsize=(9.5, 9.5), layout="constrained")
    figure.suptitle("Эксцентриситет при поиске тяги с нуля",
                    fontsize=18, fontweight="bold")
    with (OUTPUT / "orbit_schedule_from_zero.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["maneuver", "start_s", "end_s", "acceleration_m_s2"])
        for row, (case, data) in enumerate(zip(CASES, comparisons)):
            edges, commands, times, e, base_t, base_e, _, _ = data
            unit = 3600 if row == 2 else DAY
            time_label = "ч" if row == 2 else "сут"
            factor = case['omega'] * unit
            target = 0 if row < 2 else case['goal']
            axis = axes[row]
            ref_label = "Непрерывная тяга" if row == 0 else "По параметру длительности"
            axis.plot(base_t/factor, base_e, color="#4563a2", lw=1.6, label=ref_label)
            axis.plot(times/factor, e, color="#FF0000", lw=2, label="Игольчатые вариации")
            axis.set(title=case['label'], xlabel=f"Время от начала, {time_label}", ylabel="Эксцентриситет")
            axis.legend(fontsize=8, loc="best")

            changes = np.r_[0, np.flatnonzero(np.diff(commands)) + 1, len(commands)]
            for left, end in zip(changes[:-1], changes[1:]):
                writer.writerow([case['label'], f"{edges[left]/case['omega']:.6f}",
                                 f"{edges[end]/case['omega']:.6f}",
                                 f"{commands[left]*ACCELERATION:.6g}"])

    figure.savefig(OUTPUT / "orbit_schedule_from_zero.png", dpi=170)
    plot_thrust_profiles(comparisons)
    plt.show()


if __name__ == "__main__":
    main()
