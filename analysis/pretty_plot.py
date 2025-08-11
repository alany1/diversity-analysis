import matplotlib.colors as mcolors
import numpy as np
import torch
from PIL import Image
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from ml_logger import logger
from params_proto import Proto, ParamsProto
from torchvision import transforms
from tqdm import tqdm

from analysis.pca import PCA


class Args(ParamsProto):
    data_server = Proto(env="$WEAVER_DATA_SERVER")
    datasets = [
        "/lucidsim/lucidsim/lucidsim/analysis/diversity_analysis/hurdle_cone_v1/extensions_hurdle_cone_grassy_courtyard_diverse_prompts_v1",
        "/lucidsim/lucidsim/lucidsim/analysis/diversity_analysis/hurdle_cone_v1/extensions_hurdle_cone_blue_carpet_lab_space_prompts_v1-filtered",
        "/lucidsim/lucidsim/lucidsim/analysis/diversity_analysis/hurdle_cone_v1/extensions_hurdle_cone_cobblestone_prompts_v1",
    ]

    device = "cuda"


def get_clip_feats(model, preprocess, images):
    transform_to_pil = transforms.ToPILImage()

    images = [preprocess(transform_to_pil(tensor)) for tensor in images]
    images = torch.stack(images).to(Args.device)

    # Calculate features
    with torch.no_grad():
        image_features = model.encode_image(images)

    return image_features


def load_images(logger, data_prefix):
    with logger.Prefix(data_prefix):
        images = logger.glob("generated/*.jpeg")
        all_data = []
        for f in tqdm(images, desc=f"loading {len(images)} images"):
            buff = logger.load_file(f)
            img = np.array(Image.open(buff))
            all_data.append(img)

    return all_data


def get_pts():
    logger.configure(root=Args.data_server)
    from clip import clip

    model, preprocess = clip.load('ViT-B/32', Args.device)
    model.eval()

    all_feats = []
    for dataset in Args.datasets:
        data = load_images(logger, dataset)
        feats = get_clip_feats(model, preprocess, data)
        feats = feats.to(dtype=torch.float32)
        all_feats.append(feats)

    pca = PCA(5)
    pca = pca.fit(torch.cat(all_feats, dim=0))

    for f, dataset_name in zip(all_feats, Args.datasets):
        proj = pca(f)

        # if "cobble" in dataset_name:
        #     # only pick the ones under the line y = -.5x - 1
        #     proj = proj[proj[:, 1] < -.5 * proj[:, 0] - 1]

        plt.scatter(*proj[:, :2].T.cpu(), label=dataset_name.split('/')[-1], alpha=0.75, )


def main():
    import numpy as np
    import pickle

    # Assumed data points for three classes
    # class_1 = np.array([[2, 3], [3, 4], [4, 5], [5, 6]])
    # class_2 = np.array([[7, 8], [8, 9], [9, 10], [10, 11]])
    # class_3 = np.array([[12, 13], [13, 14], [14, 15], [15, 16]])

    with open("projections.pkl", "rb") as f:
        projections = pickle.load(f)

    keys = [
        '/lucidsim/lucidsim/lucidsim/analysis/diversity_analysis/hurdle_cone_v1/extensions_hurdle_cone_grassy_courtyard_diverse_prompts_v1',
        '/lucidsim/lucidsim/lucidsim/analysis/diversity_analysis/hurdle_cone_v1/extensions_hurdle_cone_blue_carpet_lab_space_prompts_v1-filtered',
        '/lucidsim/lucidsim/lucidsim/analysis/diversity_analysis/hurdle_cone_v1/extensions_hurdle_cone_cobblestone_prompts_v1',
    ]

    # class_1 = np.load("projections_0.npy")[3:5]
    # print(class_1.shape)
    # exit()
    # class_2 = np.load("projections_1.npy")[3:5]
    # class_3 = np.load("projections_2.npy")[3:5]

    class_1 = projections[keys[0]][:, :2]
    class_2 = projections[keys[1]][:, :2]
    class_3 = projections[keys[2]][:, :2]

    # class_1 = projections[keys[0]][:, 3:5]
    # class_2 = projections[keys[1]][:, 3:5]
    # class_3 = projections[keys[2]][:, 3:5]

    # negate the Y
    # class_1[:, 1] = -class_1[:, 1]
    # class_2[:, 1] = -class_2[:, 1]
    # class_3[:, 1] = -class_3[:, 1]

    print(class_1.shape, class_2.shape, class_3.shape)

    # Defining colors for each class
    color_class_1 = np.array([0, 0, 1])
    color_class_2 = np.array([1, 0, 0])
    color_class_3 = np.array([0, 1, 0])

    # color_class_1 = np.array([1, 1, 0])
    # color_class_2 = np.array([0, 1, 1])
    # color_class_3 = np.array([1, 0, 1])

    legend_elements = [
        Patch(facecolor=1 - color_class_1, edgecolor=1 - color_class_1, label="Grassy Courtyard"),
        Patch(facecolor=1 - color_class_2, edgecolor=1 - color_class_2, label="Blue Carpet"),
        Patch(facecolor=1 - color_class_3, edgecolor=1 - color_class_3, label="Cobblestone"),
    ]

    # Combine all data points
    all_data = np.vstack((class_1, class_2, class_3))

    # Define a meshgrid
    granularity = 400  # Set the granularity of the grid
    x_min, x_max = np.min(all_data[:, 0]) - 1, np.max(all_data[:, 0]) + 1
    y_min, y_max = np.min(all_data[:, 1]) - 1, np.max(all_data[:, 1]) + 1
    x, y = np.linspace(x_min, x_max, granularity), np.linspace(y_min, y_max, granularity)
    X, Y = np.meshgrid(x, y)

    # Variance for the Gaussian
    variance = 0.1  # Increased variance for smoother transitions
    gaussian_weight = lambda px, py, cx, cy: np.exp(-((px - cx) ** 2 + (py - cy) ** 2) / (2 * variance))

    # Initialize RGB channels for the heatmap
    heatmap_R = np.zeros_like(X)
    heatmap_G = np.zeros_like(X)
    heatmap_B = np.zeros_like(X)

    # Compute contributions for each class and blend them smoothly
    for point, color in zip(class_1, [color_class_1] * len(class_1)):
        contribution = gaussian_weight(X, Y, point[0], point[1])
        heatmap_R += contribution * color[0]
        heatmap_G += contribution * color[1]
        heatmap_B += contribution * color[2]

    for point, color in zip(class_2, [color_class_2] * len(class_2)):
        contribution = gaussian_weight(X, Y, point[0], point[1])
        heatmap_R += contribution * color[0]
        heatmap_G += contribution * color[1]
        heatmap_B += contribution * color[2]

    for point, color in zip(class_3, [color_class_3] * len(class_3)):
        contribution = gaussian_weight(X, Y, point[0], point[1])
        heatmap_R += contribution * color[0]
        heatmap_G += contribution * color[1]
        heatmap_B += contribution * color[2]

    # Normalize the heatmap based on the sum of contributions
    heatmap_sum = heatmap_R + heatmap_G + heatmap_B
    # heatmap_R = np.divide(heatmap_R, heatmap_sum, out=np.zeros_like(heatmap_R), where=heatmap_sum != 0)
    # heatmap_G = np.divide(heatmap_G, heatmap_sum, out=np.zeros_like(heatmap_G), where=heatmap_sum != 0)
    # heatmap_B = np.divide(heatmap_B, heatmap_sum, out=np.zeros_like(heatmap_B), where=heatmap_sum != 0)

    heatmap_R /= max(heatmap_R.max(), 1)
    heatmap_G /= max(heatmap_G.max(), 1)
    heatmap_B /= max(heatmap_B.max(), 1)

    white_cmap = mcolors.ListedColormap(['white', 'red', 'green', 'blue'])
    viridis = plt.cm.viridis
    viridis_colors = viridis(np.linspace(0, 1, 256))
    viridis_colors[0] = np.array([1, 1, 1, 1])  # Set the first color (lowest value) to white
    custom_cmap = mcolors.ListedColormap(viridis_colors)

    # Combine RGB channels to form the final heatmap
    heatmap = np.stack([heatmap_R, heatmap_G, heatmap_B], axis=2)

    # Plot the smooth heatmap with increased variance
    plt.figure(figsize=(8, 8))
    plt.imshow(1 - heatmap, extent=(x_min, x_max, y_min, y_max), origin='lower', cmap=custom_cmap)
    plt.title("Data Diversity")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.grid(False)
    # plt.legend(handles=legend_elements, loc='upper left')

    # save as pdf
    plt.savefig("data_diversity.pdf", bbox_inches='tight')

    plt.show()


# def main():
#     logger.configure(root=Args.data_server)
# 
#     model, preprocess = clip.load('ViT-B/32', Args.device)
#     model.eval()
# 
#     all_feats = []
#     for dataset in Args.datasets:
#         data = load_images(logger, dataset)
#         feats = get_clip_feats(model, preprocess, data)
#         feats = feats.to(dtype=torch.float32)
#         all_feats.append(feats)
# 
#     pca = PCA(5)
#     pca = pca.fit(torch.cat(all_feats, dim=0))
# 
#     for f, dataset_name in zip(all_feats, Args.datasets):
#         proj = pca(f)
# 
#         # if "cobble" in dataset_name:
#         #     # only pick the ones under the line y = -.5x - 1
#         #     proj = proj[proj[:, 1] < -.5 * proj[:, 0] - 1]
# 
#         plt.scatter(*proj[:, :2].T.cpu(), label=dataset_name.split('/')[-1], alpha=0.75, )
# 
#     plt.xlim(-5, 5)
#     plt.ylim(-5, 5)
#     plt.legend()
#     plt.show()
# 
#     # exit()
# 
#     for f, dataset_name in zip(all_feats, Args.datasets):
#         proj = pca(f)
# 
#         if "cobble" in dataset_name:
#             # only pick the ones under the line y = -.5x - 1
#             proj = proj[proj[:, 1] < -.5 * proj[:, 0] - 1]
# 
#         plt.scatter(*proj[:, 3:].T.cpu(), label=dataset_name.split('/')[-1], alpha=0.75, )
# 
#     plt.xlim(-5, 5)
#     plt.ylim(-5, 5)
#     plt.legend()
#     plt.show()
# 

if __name__ == '__main__':
    main()
