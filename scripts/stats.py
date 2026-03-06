from matplotlib import pyplot as plt

from ddiffpg.utils.stats import visualize


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--log-file", type=str, required=True)
    args = parser.parse_args()

    visualize(args.log_file)
    plt.show()
