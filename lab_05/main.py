from task1 import run_task1
from task2 import run_task2


TASK2_ALPHA = 1.0
TASK2_BETA = 4.0
TASK2_A_LIM = 0.0
TASK2_B_LIM = 2.0


def main():
    run_task1()
    run_task2(
        alpha=TASK2_ALPHA,
        beta=TASK2_BETA,
        a_lim=TASK2_A_LIM,
        b_lim=TASK2_B_LIM,
    )


if __name__ == "__main__":
    main()