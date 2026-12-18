from .unet import UNet, UNet_2d, UNetBNN_2d
from .unet.UnetBNNStu import UNetBNN_2d as UNetBNN_Stu
from .unet.UnetBNN_ALL import UNetBNN_ALL_2d

def load_model(net_name, in_chns, num_classes, ema=False):
    model = None

    if net_name == 'unet':
        model = UNet(in_chns=in_chns, class_num=num_classes)
    elif net_name == 'unetBNN':
        model = UNetBNN_2d(in_chns=in_chns, class_num=num_classes)
    elif net_name == 'unetBNN_stu':
        model = UNetBNN_Stu(in_chns=in_chns, class_num=num_classes)
    elif net_name == 'unetBNN_all':
        model = UNetBNN_ALL_2d(in_chns=in_chns, class_num=num_classes)
    else:
        print('unet or umamba')
        return None
    if ema:
        for param in model.parameters():
            param.detach_()
    return model


def BCP_net(in_chns=1, class_num=2, ema=False):
    net = UNet_2d(in_chns=in_chns, class_num=class_num).cuda()
    # net = UNet(in_chns=in_chns, class_num=class_num)
    if ema:
        for param in net.parameters():
            param.detach_()
    return net
