from torch import nn
from torchvision.models import vgg

# from models import resnet18 , resnet50
# from models.resnet import resnet20 , resnet32
from models.resnet_cifar import *
from models.resnet_imagenet import *
from models.vgg_cifar import *
from models.mobilenetv2 import *
from models.googlenet import *

model={
    "vgg16":vgg16,
    "resnet20":resnet20,
    "resnet56":resnet56,
    "resnet44": resnet44,
    "resnet110": resnet110,
    "resnet50":resnet50,
    "resnet50_X":resnet50_X,
    "resnet18": resnet18,
    "resnet18_X": resnet18_X,
    "vgg16_X":vgg16_X,
    "vgg19": vgg19,
    "vgg19_X": vgg19_X,
    "resnet20_X":resnet20_X,
    "resnet56_X":resnet56_X,
    "resnet44_X": resnet44_X,
    "resnet110_X": resnet110_X,
    "mobilenetv2": mobilenetv2,
    "mobilenetv2_X": mobilenetv2_X,
    "googlenet": googlenet,
    "googlenet_X": googlenet_X,
}

def model_factory(config: str, dataset: str, disable_auto_patch: bool) -> nn.Module:

    dataset = dataset.lower()
    if dataset == "cifar10":
        num_classes = 10
    elif dataset == "cifar100":
        num_classes = 100
    elif dataset == "tiny_imagenet":
        num_classes = 200
    elif dataset == "imagenet":
        num_classes = 1000
    else:
        raise ValueError

    if disable_auto_patch or (dataset == "imagenet"):
        patch_for_smaller_input = False
    else:
        patch_for_smaller_input = True

    if config == "resnet18":
        model = resnet18(num_classes=num_classes)
        # model = resnet18(
        #     num_classes=num_classes, patch_for_smaller_input=patch_for_smaller_input
        # )
    elif config == "resnet20":
        model = resnet20(num_classes)
    elif config == 'resnet44':
        model = resnet44(num_classes)
    elif config == 'resnet56':
        model = resnet56(num_classes)
    elif config == 'resnet110':
        model = resnet110(num_classes)
    elif config == 'mobilenetv2':
        model = mobilenetv2(num_classes)
    elif config == 'googlenet':
        model = googlenet(num_classes = num_classes)
    elif config == "resnet50":
        # model = resnet50(
        #     num_classes=num_classes, patch_for_smaller_input=patch_for_smaller_input
        # )
        model = resnet50(
            num_classes=num_classes
        )
    elif config in ["vgg16", "vgg19"]:

        # Adapted from:
        # https://github.com/alecwangcq/GraSP/blob/master/models/base/vgg.py

        # fmt: off
        # vgg_cfg = {
        #     "vgg16": [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512],
        #     "vgg19": [64, 64, "M", 128, 128, "M", 256, 256, 256, 256, "M", 512, 512, 512, 512, "M", 512, 512, 512, 512],
        # }
        # # fmt: on

        # model = vgg.VGG(
        #     vgg.make_layers(vgg_cfg[config], batch_norm=True),
        #     num_classes=num_classes,
        # )
        if config == 'vgg16':
            model = vgg16(num_classes=num_classes)
        elif config == 'vgg19':
            model = vgg19(num_classes=num_classes)
        # if patch_for_smaller_input:
        #     print('small input!')
        #     model.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        #     model.classifier = nn.Linear(512, num_classes)
    else:
        raise TypeError

    return model


def model_factory_cfg(config: str, dataset: str, disable_auto_patch: bool, cfg) -> nn.Module:

    dataset = dataset.lower()
    if dataset == "cifar10":
        num_classes = 10
    elif dataset == "cifar100":
        num_classes = 100
    elif dataset == "tiny_imagenet":
        num_classes = 200
    elif dataset == "imagenet":
        num_classes = 1000
    else:
        raise ValueError

    if disable_auto_patch or (dataset == "imagenet"):
        patch_for_smaller_input = False
    else:
        patch_for_smaller_input = True

    if config == "resnet18":
        model = resnet18(num_classes=num_classes)
        # model = resnet18(
        #     num_classes=num_classes, patch_for_smaller_input=patch_for_smaller_input
        # )
    elif config == "resnet20":
        model = resnet20(num_classes)
    elif config == 'resnet44':
        model = resnet44(num_classes)
    elif config == 'resnet56':
        model = resnet56(num_classes)
    elif config == 'resnet110':
        model = resnet110(num_classes)
    elif config == 'googlenet':
        model = googlenet_X(cfg = cfg, num_classes = num_classes)
    elif config == "resnet50":
        # model = resnet50(
        #     num_classes=num_classes, patch_for_smaller_input=patch_for_smaller_input
        # )
        model = resnet50_X(cfg = cfg,
            num_classes=num_classes
        )
    elif config == 'mobilenetv2':
        model = mobilenetv2_X(cfg = cfg, num_classes = num_classes)
    elif config in ["vgg16", "vgg19"]:

        # Adapted from:
        # https://github.com/alecwangcq/GraSP/blob/master/models/base/vgg.py

        # fmt: off
        # vgg_cfg = {
        #     "vgg16": [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512],
        #     "vgg19": [64, 64, "M", 128, 128, "M", 256, 256, 256, 256, "M", 512, 512, 512, 512, "M", 512, 512, 512, 512],
        # }
        # # fmt: on

        # model = vgg.VGG(
        #     vgg.make_layers(vgg_cfg[config], batch_norm=True),
        #     num_classes=num_classes,
        # )
        if config == 'vgg16':
            model = vgg16(num_classes=num_classes)
        elif config == 'vgg19':
            model = vgg19(num_classes=num_classes)
        # if patch_for_smaller_input:
        #     print('small input!')
        #     model.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        #     model.classifier = nn.Linear(512, num_classes)
    else:
        raise TypeError

    return model
