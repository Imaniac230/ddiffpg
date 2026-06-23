import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle, Circle
from scipy.cluster.hierarchy import dendrogram
from umap import UMAP

sns.set_theme()


colors = ['#808080', '#3cb44b', '#ffe119', '#4363d8', '#f58231', '#911eb4', 
            '#46f0f0', '#f032e6', '#bcf60c', '#fabebe', '#008080', '#e6beff', 
            '#9a6324', '#fffac8', '#800000', '#aaffc3', '#808000', '#ffd8b1', 
            '#000075', '#ffffff', '#000000']

def plot_cluster(kwargs, traj, clusters):
    maze_map = kwargs['maze_map']
    maze_size = kwargs['maze_size_scaling']

    start = None
    goals = []
    blocks = []
    # find start and goal positions
    for i in range(len(maze_map)):
        for j in range(len(maze_map[0])):
            if maze_map[i][j] == 'r':
                start = (i, j)
            elif maze_map[i][j] == 'g':
                goals.append((i, j))
            elif maze_map[i][j] == 1:
                blocks.append((i, j))

    fig, ax = plt.subplots()

    # compute limit
    x_lim = (-(start[1] + 0.5) * maze_size, (len(maze_map[0]) - 0.5 - start[1]) * maze_size)
    y_lim = (-(len(maze_map[0]) - 0.5 - start[0]) * maze_size, (start[0] + 0.5) * maze_size)
    ax.set_xlim(x_lim)
    ax.set_ylim(y_lim)

    # draw blocks
    for block in blocks:
        x, y = x_lim[0] + maze_size * block[1], maze_size * block[0] - y_lim[1]
        ax.add_patch(Rectangle((x, y), maze_size, maze_size, linewidth=0, rasterized=True, color='#C0C0C0'))
    
    # draw clusters
    for i in range(len(clusters)):
        points = []
        for j in range(len(clusters[i])):
            points.append(traj[clusters[i][j]])
        if len(points) != 0:
            points = np.concatenate(points)
            ax.scatter(points[:, 0], points[:, 1], s=0.01, color=colors[i])

    # draw start and goal positions
    ax.plot(0, 0, 'ro')
    ax.annotate('start', (0, 0.25))
    for goal in goals:
        x = (goal[1] - start[1]) * maze_size
        y = (goal[0] - start[0]) * maze_size
        ax.plot(x, y, 'bo')
        ax.annotate('goal', (x, y + 0.25))
    # plt.show()
    # plt.savefig(f'dist_density/{name}.png')

    fig.canvas.draw()  # Draw the canvas, cache the renderer
    # image_flat = np.frombuffer(fig.canvas.tostring_rgb(), dtype='uint8')  # (H * W * 3,)
    image_flat = np.asarray(fig.canvas.renderer.buffer_rgba())[:,:,:3]  # (H * W * 3,)
    # reversed converts (W, H) from get_width_height to (H, W)
    image = image_flat.reshape(*reversed(fig.canvas.get_width_height()), 3)
    plt.close()
    return image


def plot_hierarchy(Z):
    fig, ax = plt.subplots()
    dn = dendrogram(Z)
    fig.canvas.draw()  # Draw the canvas, cache the renderer
    # image_flat = np.frombuffer(fig.canvas.tostring_rgb(), dtype='uint8')  # (H * W * 3,)
    image_flat = np.asarray(fig.canvas.renderer.buffer_rgba())[:,:,:3]  # (H * W * 3,)
    # reversed converts (W, H) from get_width_height to (H, W)
    image = image_flat.reshape(*reversed(fig.canvas.get_width_height()), 3)
    plt.close()
    return image


def plot_traj(kwargs, points):
    maze_map = kwargs['maze_map']
    maze_size = kwargs['maze_size_scaling']

    start = None
    goals = []
    blocks = []
    # find start and goal positions
    for i in range(len(maze_map)):
        for j in range(len(maze_map[0])):
            if maze_map[i][j] == 'r':
                start = (i, j)
            elif maze_map[i][j] == 'g':
                goals.append((i, j))
            elif maze_map[i][j] == 1:
                blocks.append((i, j))

    fig, ax = plt.subplots()

    # compute limit
    x_lim = (-(start[1] + 0.5) * maze_size, (len(maze_map[0]) - 0.5 - start[1]) * maze_size)
    y_lim = (-(len(maze_map[0]) - 0.5 - start[0]) * maze_size, (start[0] + 0.5) * maze_size)
    ax.set_xlim(x_lim)
    ax.set_ylim(y_lim)

    # draw blocks
    for block in blocks:
        x, y = x_lim[0] + maze_size * block[1], maze_size * block[0] - y_lim[1]
        ax.add_patch(Rectangle((x, y), maze_size, maze_size, linewidth=0, rasterized=True, color='#C0C0C0'))

    # draw points
    ax.scatter(points[:, 0], points[:, 1], s=0.01, color=colors[0])

    # draw start and goal positions
    ax.plot(0, 0, 'ro')
    ax.annotate('start', (0, 0.25))
    for goal in goals:
        x = (goal[1] - start[1]) * maze_size
        y = (goal[0] - start[0]) * maze_size
        ax.plot(x, y, 'bo')
        ax.annotate('goal', (x, y + 0.25))
    # plt.show()
    # plt.savefig(f'dist_density/{name}.png')

    fig.canvas.draw()  # Draw the canvas, cache the renderer
    # image_flat = np.frombuffer(fig.canvas.tostring_rgb(), dtype='uint8')  # (H * W * 3,)
    image_flat = np.asarray(fig.canvas.renderer.buffer_rgba())[:,:,:3]  # (H * W * 3,)
    # reversed converts (W, H) from get_width_height to (H, W)
    image = image_flat.reshape(*reversed(fig.canvas.get_width_height()), 3)
    plt.close()
    return image


def plot_goals(desired, achieved, x_lim=None, y_lim=None, norm=None):
    fig, ax = plt.subplots()
    # compute limits
    if x_lim is not None:
        x_lim = (min(x_lim[0], min(achieved[:, 0])), max(x_lim[1], max(achieved[:, 0])))
        ax.set_xlim(x_lim)
    if y_lim is not None:
        y_lim = (min(y_lim[0], min(achieved[:, 1])), max(y_lim[1], max(achieved[:, 1])))
        ax.set_ylim(y_lim)
    if x_lim is not None and y_lim is not None:
        ax.set_aspect((ax.get_xlim()[1] - ax.get_xlim()[0]) / (ax.get_ylim()[1] - ax.get_ylim()[0]), 'box')
    # draw points
    ax.scatter(achieved[:, 0], achieved[:, 1], s=0.1, color=colors[0])
    # draw start and goal positions
    if norm is not None:
        ax.add_patch(Circle((0, 0), norm, fill=False, ec='r', label='start'))
        for d in desired[:-1]:
            ax.add_patch(Circle((d[0], d[1]), norm, fill=False, ec='b'))
        ax.add_patch(Circle((desired[-1, 0], desired[-1, 1]), norm, fill=False, ec='b', label='goal'))
    else:
        ax.plot(0, 0, 'ro', label='start')
        ax.plot(desired[:, 0], desired[:, 1], 'bo', label='goal')
    # annotate axes
    ax.set_xlabel(r"$v_{X}$ [$\frac{\mathrm{m}}{\mathrm{s}}$]")
    ax.set_ylabel(r"$\omega_{Z}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]")
    ax.legend()
    fig.tight_layout()
    fig.canvas.draw()  # Draw the canvas, cache the renderer
    # image_flat = np.frombuffer(fig.canvas.tostring_rgb(), dtype='uint8')  # (H * W * 3,)
    image_flat = np.asarray(fig.canvas.renderer.buffer_rgba())[:,:,:3]  # (H * W * 3,)
    # reversed converts (W, H) from get_width_height to (H, W)
    image = image_flat.reshape(*reversed(fig.canvas.get_width_height()), 3)
    plt.close()
    return image


def plot_wheel_cluster(traj, clusters, approximate=False):
    fig = plt.figure(figsize=[sz * 2 for sz in plt.rcParams['figure.figsize']])
    ax_grid_shape = (6, 6)
    ax_left = plt.subplot2grid(ax_grid_shape, (0, 2), rowspan=2, colspan=2)
    ax_right = plt.subplot2grid(ax_grid_shape, (0, 4), rowspan=2, colspan=2)
    ax_front = plt.subplot2grid(ax_grid_shape, (0, 0), rowspan=2, colspan=2)
    ax_rear = plt.subplot2grid(ax_grid_shape, (2, 0), rowspan=2, colspan=2)
    if approximate:
        ax_umap = plt.subplot2grid(ax_grid_shape, (2, 2), rowspan=3, colspan=3)
    
    # draw current training clusters
    for i in range(len(clusters)):
        points = []
        for j in range(len(clusters[i])):
            points.append(traj[clusters[i][j]])
        if len(points) != 0:
            points = np.concatenate(points)
            ax_left.scatter(points[:, 2], points[:, 0], s=0.1, color=colors[i])
            ax_right.scatter(points[:, 3], points[:, 1], s=0.1, color=colors[i])
            ax_front.scatter(points[:, 1], points[:, 0], s=0.1, color=colors[i])
            ax_rear.scatter(points[:, 3], points[:, 2], s=0.1, color=colors[i])

    # draw independent UMAP clusters
    if approximate and (len(traj) != 0):
        features = np.concatenate(traj)
        embedding = UMAP(n_neighbors=30, random_state=None).fit_transform(features)
        ax_umap.scatter(embedding[:, 0], embedding[:, 1], s=0.1)
    
    # annotate axes
    ax_left.set_title("Left Side")
    ax_left.set_xlabel(r"$\omega_{rear}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]")
    ax_left.set_ylabel(r"$\omega_{front}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]")
    ax_left.set_aspect('equal', 'box')
    ax_right.set_title("Right Side")
    ax_right.set_xlabel(r"$\omega_{rear}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]")
    ax_right.set_aspect('equal', 'box')
    ax_front.set_title("Front Axle")
    ax_front.set_ylabel(r"$\omega_{left}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]")
    ax_front.set_aspect('equal', 'box')
    ax_rear.set_title("Rear Axle")
    ax_rear.set_xlabel(r"$\omega_{right}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]")
    ax_rear.set_ylabel(r"$\omega_{left}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]")
    ax_rear.set_aspect('equal', 'box')
    if approximate:
        ax_umap.set_title("UMAP clusters")
        ax_umap.set_aspect('equal', 'box')
    fig.tight_layout(pad=0)

    fig.canvas.draw()  # Draw the canvas, cache the renderer
    # image_flat = np.frombuffer(fig.canvas.tostring_rgb(), dtype='uint8')  # (H * W * 3,)
    image_flat = np.asarray(fig.canvas.renderer.buffer_rgba())[:,:,:3]  # (H * W * 3,)
    # reversed converts (W, H) from get_width_height to (H, W)
    image = image_flat.reshape(*reversed(fig.canvas.get_width_height()), 3)
    plt.close()
    return image
