import numpy as np
import torch
from PIL import Image
from clip import clip
from matplotlib import pyplot as plt
from ml_logger import logger
from params_proto import Proto, ParamsProto
from torchvision import transforms
from tqdm import tqdm

from analysis.pca import PCA
import pickle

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


def main():
    logger.configure(root=Args.data_server)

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

    projections = {}

    for f, dataset_name in zip(all_feats, Args.datasets):
        proj = pca(f)

        # if "cobble" in dataset_name:
        #     # only pick the ones under the line y = -.5x - 1
        #     proj = proj[proj[:, 1] < -.5 * proj[:, 0] - 1]

        plt.scatter(*proj[:, :2].T.cpu(), label=dataset_name.split('/')[-1], alpha=0.75, )
        projections[dataset_name] = proj.cpu().numpy()

    plt.xlim(-5, 5)
    plt.ylim(-5, 5)
    plt.legend()
    plt.show()

    # save the projections
    # for i, proj in enumerate(projections):
    #     np.save(f"projections_{i}.npy", proj.cpu().numpy())
    with open("projections.pkl", "wb") as f:
        pickle.dump(projections, f)

    exit()

    for f, dataset_name in zip(all_feats, Args.datasets):
        proj = pca(f)

        if "cobble" in dataset_name:
            # only pick the ones under the line y = -.5x - 1
            proj = proj[proj[:, 1] < -.5 * proj[:, 0] - 1]

        plt.scatter(*proj[:, 3:].T.cpu(), label=dataset_name.split('/')[-1], alpha=0.75, )

    plt.xlim(-5, 5)
    plt.ylim(-5, 5)
    plt.legend()
    plt.show()


if __name__ == '__main__':
    main()
