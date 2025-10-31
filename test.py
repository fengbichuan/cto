import sys
sys.path.append('../')
from inference import NetworkInference
from options import NetworkIOptions


def main():
    opt = NetworkIOptions(isTrain=True)
    opt.parse()
    opt.save_options()

    inferencer = NetworkInference(opt)
    inferencer.set_GPU_device()
    inferencer.set_network()
    inferencer.set_dataloader()
    inferencer.set_save_dir()
    inferencer.run()

if __name__ == "__main__":
    main()